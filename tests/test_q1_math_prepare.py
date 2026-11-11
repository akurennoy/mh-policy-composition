import random
import unittest

from scripts.q1_math.prepare import gold_answer, normalize_question, select_cohorts

SIZES = {'screen': 5, 'replication': 4, 'feasibility': 2}


def row(i, question=None, solution=None):
    return dict(prompt_id=f'p{i:03d}', question=question or f'Question {i}?',
                answer=solution or f'So the answer is $\\boxed{{{i}}}$.', level='Level 3', type='Algebra')


class CohortTest(unittest.TestCase):
    def setUp(self):
        self.rows = [row(i) for i in range(40)]

    def test_disjoint_cohorts_of_requested_size(self):
        cohorts, report = select_cohorts(self.rows, set(), 7, SIZES)
        self.assertEqual({k: len(v) for k, v in cohorts.items()}, SIZES)
        ids = [r['prompt_id'] for v in cohorts.values() for r in v]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(report['eligible'], 40)
        first = cohorts['screen'][0]
        self.assertEqual(first['gold'], str(int(first['prompt_id'][1:])))

    def test_deterministic_under_row_order(self):
        shuffled = self.rows[:]
        random.Random(3).shuffle(shuffled)
        self.assertEqual(select_cohorts(self.rows, set(), 7, SIZES)[0], select_cohorts(shuffled, set(), 7, SIZES)[0])

    def test_seed_changes_order(self):
        a = [r['prompt_id'] for r in select_cohorts(self.rows, set(), 7, SIZES)[0]['screen']]
        b = [r['prompt_id'] for r in select_cohorts(self.rows, set(), 8, SIZES)[0]['screen']]
        self.assertNotEqual(a, b)

    def test_exclusions(self):
        rows = self.rows + [row(100, question='Shared  question?'), row(101, question='Dup?'),
                            row(102, question=' Dup? '), row(103, solution=r'$\boxed{1}$ or $\boxed{2}$'),
                            row(104, solution='no box')]
        cohorts, report = select_cohorts(rows, {normalize_question('Shared question?')}, 7,
                                         {'screen': 40, 'replication': 0, 'feasibility': 0})
        ids = {r['prompt_id'] for r in cohorts['screen']}
        self.assertEqual(ids, {f'p{i:03d}' for i in range(40)})
        self.assertEqual(report['excluded'], {'gold_not_single_box': 2, 'external_overlap': 1,
                                              'duplicate_question': 2})

    def test_too_few_rows_is_an_error(self):
        with self.assertRaises(ValueError):
            select_cohorts(self.rows[:5], set(), 7, SIZES)

    def test_gold_answer(self):
        self.assertEqual(gold_answer(r'Hence $\boxed{\frac{1}{2}}$.'), r'\frac{1}{2}')
        self.assertIsNone(gold_answer(r'$\boxed{1}$ and $\fbox{2}$'))
        self.assertIsNone(gold_answer(r'$\boxed{}$'))


if __name__ == '__main__':
    unittest.main()
