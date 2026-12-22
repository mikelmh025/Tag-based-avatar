"""Synthetic test cases only. No server, gallery or portraits are required."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec('PIL'), 'requires Pillow')
class JudgeTests(unittest.TestCase):
    def test_order_and_ties(self):
        from experiments.judges.local_judge import preference
        for votes, winner in [('AB', 'tag'), ('BA', 'direct'), ('TT', 'tie'),
                              ('AA', 'inconsistent'), ('BB', 'inconsistent'),
                              ('TA', 'inconsistent'), ('BT', 'inconsistent')]:
            self.assertEqual(preference(*votes), winner)

    def test_shared_distractors(self):
        from experiments.judges.local_judge import trial
        assets = {key: key for key in 'abcde'}
        args = SimpleNamespace(port=1, model='mock')
        row = dict(image='reference', tag='a', direct='b')
        with patch('experiments.judges.local_judge.picture', side_effect=lambda path: path), \
                patch('experiments.judges.local_judge.ask', side_effect='ABCA') as ask:
            result = trial(2, row, assets, args)
            first, second, third, fourth = [call.args[-1] for call in ask.call_args_list]
            self.assertEqual(first, second[::-1])
            self.assertEqual(result['preference'], 'tag')
            self.assertEqual(result['target'], 'C')
            self.assertEqual(third[2], 'a')
            self.assertEqual(fourth[2], 'b')
            self.assertEqual(third[:2]+third[3:], fourth[:2]+fourth[3:])
            self.assertEqual(set(third)-{'a'}, set('cde'))

    def test_identical(self):
        from experiments.judges.local_judge import aggregate, trial
        assets = {key: key for key in 'abcde'}
        row = dict(image='reference', tag='a', direct='a')
        with patch('experiments.judges.local_judge.picture', side_effect=lambda path: path), \
                patch('experiments.judges.local_judge.ask', return_value='D') as ask:
            result = trial(3, row, assets, SimpleNamespace(port=1, model='mock'))
            ask.assert_called_once()
            data = aggregate([result])
            self.assertEqual(data['preference'], {'identical': 1})
            self.assertEqual(data['paired_matching'], {'both': 1})


@unittest.skipUnless(find_spec('torch') and find_spec('torchvision'), 'requires PyTorch')
class DirectTests(unittest.TestCase):
    def test_equal_cost_targets(self):
        import torch
        from experiments.compare import summarize
        from experiments.finetune import direct_targets
        query = torch.zeros(1, 9)
        assets = torch.zeros(5, 9)
        assets[0, 5] = 1
        self.assertEqual(direct_targets(query, assets).item(), 1)
        costs = torch.tensor([[5., 0., 0., 0., 0.]])
        self.assertEqual(summarize(costs, torch.tensor([[2, 3, 0, 4, 1]])),
                         dict(hit1=1, hit5=1, mean_cost1=0, mean_cost5=1))


@unittest.skipUnless(find_spec('PIL'), 'requires Pillow')
class AgreementTests(unittest.TestCase):
    def test_only_common_decisions(self):
        from experiments.judges.judge_agreement import agreement
        def rows(*winners):
            return [dict(index=i, preference=winner, target='ABCD'[i % 4])
                    for i, winner in enumerate(winners)]
        a = rows('tag', 'direct', 'tie', 'inconsistent', 'identical')
        b = rows('tag', 'tag', 'direct', 'direct', 'identical')
        self.assertEqual(agreement(a, b), dict(both_decisive=2, same_winner=1,
                                             opposite_winner=1, both_tag=1, both_direct=0))
        with self.assertRaises(ValueError):
            agreement(a, b[:-1])
        with self.assertRaises(ValueError):
            agreement(a, b[::-1])
