import unittest

from vln_or.graph_sim import (
    DisasterGraphSimulator,
    GraphAction,
    GraphLagrangianMPCPolicy,
    GraphLocalPolicy,
    GraphNode,
    GraphScenario,
    GraphVDSCPolicy,
    estimate_cloud_cognition_value,
    estimate_assignment_vdsc,
    estimate_vdsc,
    generate_graph_scenario,
    solve_frontier_assignment,
)
from vln_or.models import Robot


class GraphSimulationTests(unittest.TestCase):
    def test_graph_local_policy_runs(self):
        scenario = generate_graph_scenario(seed=10, robots=2, rooms=8, horizon=40)
        simulator = DisasterGraphSimulator(scenario, seed=11)
        metrics = simulator.run(GraphLocalPolicy())
        self.assertGreaterEqual(metrics.rescue_objective, 0)
        self.assertLessEqual(simulator.time, scenario.horizon)

    def test_vdsc_policy_runs_and_uses_valid_actions(self):
        scenario = generate_graph_scenario(seed=12, robots=2, rooms=8, horizon=40)
        simulator = DisasterGraphSimulator(scenario, seed=13)
        observation = simulator.observation()
        policy = GraphVDSCPolicy(samples=4, seed=14)
        actions = policy.decide(observation, scenario)
        self.assertEqual(set(actions), set(observation.idle_robots()))
        for action in actions.values():
            if action.target_id is not None:
                self.assertIn(action.target_id, observation.frontiers)

    def test_lagrangian_mpc_policy_runs_and_uses_valid_actions(self):
        scenario = generate_graph_scenario(seed=120, robots=2, rooms=8, horizon=40)
        simulator = DisasterGraphSimulator(scenario, seed=121)
        observation = simulator.observation()
        policy = GraphLagrangianMPCPolicy(iterations=2, samples=4, seed=122)
        actions = policy.decide(observation, scenario)
        self.assertEqual(set(actions), set(observation.idle_robots()))
        for action in actions.values():
            if action.target_id is not None:
                self.assertIn(action.target_id, observation.frontiers)
            if action.query_cloud:
                self.assertIsNotNone(action.target_id)

        debug = policy.last_debug
        self.assertEqual(debug["policy"], policy.name)
        self.assertEqual(debug["iterations"], 2)
        self.assertEqual(set(debug["actions"]), set(actions))
        self.assertEqual(len(debug["iteration_trace"]), 2)
        self.assertTrue(set(debug["selected_queries"]).issubset(set(observation.frontiers)))
        for frontier_id, values in debug["frontiers"].items():
            self.assertIn(frontier_id, observation.frontiers)
            self.assertIn("price", values)
            self.assertIn("cloud_value", values)
            self.assertIn("net_cloud_value", values)

    def test_vdsc_estimator_is_finite(self):
        scenario = generate_graph_scenario(seed=15, robots=1, rooms=6, horizon=30)
        simulator = DisasterGraphSimulator(scenario, seed=16)
        observation = simulator.observation()
        value, switch_prob = estimate_vdsc(
            observation,
            scenario,
            "r0",
            samples=5,
            rng=__import__("random").Random(17),
        )
        self.assertTrue(value == value)
        self.assertGreaterEqual(switch_prob, 0)
        self.assertLessEqual(switch_prob, 1)

    def test_cloud_cognition_value_is_finite(self):
        scenario = generate_graph_scenario(seed=150, robots=1, rooms=6, horizon=30)
        simulator = DisasterGraphSimulator(scenario, seed=151)
        observation = simulator.observation()
        value, change_prob = estimate_cloud_cognition_value(
            observation,
            scenario,
            observation.frontiers[0],
            samples=5,
            rng=__import__("random").Random(152),
        )
        self.assertTrue(value == value)
        self.assertGreaterEqual(change_prob, 0)
        self.assertLessEqual(change_prob, 1)

    def test_cloud_request_targets_only_assigned_frontier(self):
        scenario = generate_graph_scenario(seed=18, robots=1, rooms=8, horizon=30)
        simulator = DisasterGraphSimulator(scenario, seed=19)
        observation = simulator.observation()
        target = observation.frontiers[0]
        action = GraphAction(
            robot_id="r0",
            target_id=target,
            query_cloud=True,
            wait_for_cloud=True,
            considered_frontiers=observation.frontiers,
        )

        simulator.step({"r0": action})

        self.assertEqual(simulator.pending_cloud[0].frontier_ids, (target,))

    def test_assignment_vdsc_ignores_unselected_frontiers(self):
        scenario = GraphScenario(
            horizon=20,
            robots=(Robot(id="r0", start="base"),),
            nodes={
                "base": GraphNode("base", "entrance", 0.0, 0.0),
                "a": GraphNode("a", "office", 0.9, 0.05),
                "b": GraphNode("b", "storage", 0.1, 0.05),
                "c": GraphNode("c", "corridor", 0.1, 0.05),
            },
            edges={
                "base": ("a", "b", "c"),
                "a": ("base",),
                "b": ("base",),
                "c": ("base",),
            },
            target_node="a",
        )
        simulator = DisasterGraphSimulator(scenario, seed=21)
        simulator.beliefs.update({"a": 0.9, "b": 0.1, "c": 0.1})
        simulator.hazards.update({"a": 0.05, "b": 0.05, "c": 0.05})
        simulator.frontier_values.update({"a": 0.8, "b": 0.0, "c": 0.0})
        observation = simulator.observation()

        assignment, _ = solve_frontier_assignment(observation, scenario)
        self.assertEqual(assignment["r0"], "a")
        value, switch_prob = estimate_assignment_vdsc(
            observation,
            scenario,
            "b",
            samples=8,
            rng=__import__("random").Random(22),
        )

        self.assertEqual(value, 0.0)
        self.assertEqual(switch_prob, 0.0)

    def test_assignment_respects_region_capacity(self):
        scenario = GraphScenario(
            horizon=20,
            robots=(
                Robot(id="r0", start="base"),
                Robot(id="r1", start="base"),
            ),
            nodes={
                "base": GraphNode("base", "entrance", 0.0, 0.0),
                "a": GraphNode("a", "lab", 0.9, 0.05),
                "b": GraphNode("b", "lab", 0.9, 0.05),
                "c": GraphNode("c", "office", 0.5, 0.05),
            },
            edges={
                "base": ("a", "b", "c"),
                "a": ("base",),
                "b": ("base",),
                "c": ("base",),
            },
            target_node="a",
            frontier_regions={"a": "lab", "b": "lab", "c": "office"},
            region_capacities={"lab": 1, "office": 1},
        )
        simulator = DisasterGraphSimulator(scenario, seed=31)
        simulator.beliefs.update({"a": 0.9, "b": 0.88, "c": 0.55})
        simulator.hazards.update({"a": 0.05, "b": 0.05, "c": 0.05})
        simulator.frontier_values.update({"a": 0.8, "b": 0.8, "c": 0.5})
        observation = simulator.observation()

        assignment, _ = solve_frontier_assignment(observation, scenario)
        selected = [frontier for frontier in assignment.values() if frontier is not None]
        selected_regions = [scenario.frontier_region(frontier) for frontier in selected]

        self.assertLessEqual(selected_regions.count("lab"), 1)
        self.assertIn("office", selected_regions)


if __name__ == "__main__":
    unittest.main()
