import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from resource_score import grade


def hardware(cells, ram=0):
    return {'utilization': {'ICESTORM_LC': {'used': cells, 'available': 1280},
                            'ICESTORM_RAM': {'used': ram, 'available': 16}}}


class GradingTest(unittest.TestCase):
    def test_passed_designs_rank_by_routed_cost(self):
        ref = hardware(100)
        report = dict(kind='scored', reward=.95, per_seed_difference={'a': -.01, 'b': .01})
        self.assertEqual(grade(report, ref, ref)['reward'], .5)
        self.assertGreater(grade(report, hardware(90), ref)['reward'], .5)
        self.assertLess(grade(report, hardware(90, 1), ref)['reward'], .5)

    def test_one_poor_seed_blocks_savings(self):
        report = dict(kind='scored', reward=.95, per_seed_difference={'a': -.02, 'b': .03})
        result = grade(report, hardware(10), hardware(100))
        self.assertEqual(result['candidate_fidelity'], .95)
        self.assertEqual(result['reward'], 0)

    def test_failed_numerics_cannot_earn_area_reward(self):
        result = grade(dict(kind='candidate_gate_failure', reward=0), hardware(10), hardware(100))
        self.assertFalse(result['quality_passed'])
        self.assertEqual(result['reward'], 0)


if __name__ == '__main__':
    unittest.main()
