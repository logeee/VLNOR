import unittest

from vln_or.optimizer import ColumnGenerator, ColumnOracle
from vln_or.policies import LocalOnlyPolicy, RecedingHorizonPolicy
from vln_or.scenarios import generate_random_scenario
from vln_or.simulator import EmergencyVLNSimulator


class SimulationSmokeTests(unittest.TestCase):
    def test_local_policy_runs_to_completion(self):
        scenario = generate_random_scenario(seed=1, robots=2, frontiers=5, horizon=30)
        simulator = EmergencyVLNSimulator(scenario, seed=2)
        metrics = simulator.run(LocalOnlyPolicy())
        self.assertGreaterEqual(metrics.travelled_slots, 0)
        self.assertLessEqual(simulator.time, scenario.horizon)
        self.assertGreaterEqual(metrics.rescue_objective, 0)

    def test_receding_horizon_policy_returns_valid_actions(self):
        scenario = generate_random_scenario(seed=3, robots=2, frontiers=5, horizon=30)
        simulator = EmergencyVLNSimulator(scenario, seed=4)
        observation = simulator.observation()
        policy = RecedingHorizonPolicy(ColumnGenerator(depth=2, candidate_limit=3))
        actions = policy.decide(observation, scenario)
        self.assertEqual(set(actions), set(observation.idle_robots()))
        for action in actions.values():
            if action.frontier_id is not None:
                self.assertIn(action.frontier_id, observation.frontier_probs)
                self.assertIn(action.model_name, scenario.models)

    def test_column_oracle_selects_at_most_one_column_per_robot(self):
        scenario = generate_random_scenario(seed=5, robots=2, frontiers=4, horizon=20)
        simulator = EmergencyVLNSimulator(scenario, seed=6)
        oracle = ColumnOracle(ColumnGenerator(depth=2, candidate_limit=3))
        selection = oracle.solve(simulator.observation(), scenario)
        self.assertLessEqual(len(selection), len(scenario.robots))
        self.assertEqual(set(selection), {robot.id for robot in scenario.robots})


if __name__ == "__main__":
    unittest.main()
