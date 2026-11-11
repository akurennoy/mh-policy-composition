import unittest

from harness.math_grader import extract_answer, grade, is_equiv, last_boxed


class EquivalenceTest(unittest.TestCase):
    def test_equivalent_forms(self):
        pairs = [(r'\frac12', r'\frac{1}{2}'), (r'\frac{1}{2}', '0.5'), ('1/2', r'\frac{1}{2}'),
                 (r'\dfrac{3}{4}', r'\frac34'), (r'10\%', '10'), (r'\$5', '5'), ('x=3', '3'),
                 (r'\text{(B)}', '(B)'), (r'90^\circ', '90'), ('(1,2)', '(1, 2)'),
                 (r'\sqrt2', r'\sqrt{2}'), (r'-\frac{2}{4}', '-0.5'), (r'5\text{ cm}', '5'),
                 (r'\left( 3, 4 \right)', '(3,4)'), (r'1,\!000', '1000'), ('.5', '0.5'),
                 ('1,000', '1000'), (r'12\text{ square units}', '12')]
        for pred, gold in pairs:
            with self.subTest(pred=pred, gold=gold):
                self.assertTrue(is_equiv(pred, gold))
                self.assertTrue(is_equiv(gold, pred))

    def test_distinct_forms(self):
        pairs = [('2', '3'), (r'\frac{1}{3}', '0.33'), ('(1,2)', '[1,2]'), ('x^2', 'x^3'),
                 (r'\sqrt{2}', r'\sqrt{3}'), ('1000', '100'), ('2x=6', '6'), ('ab=5', '5'),
                 ('1, 234', '1234'), (r'2\text{ or more}', '2')]
        for pred, gold in pairs:
            with self.subTest(pred=pred, gold=gold):
                self.assertFalse(is_equiv(pred, gold))

    def test_missing_answer_is_never_equivalent(self):
        self.assertFalse(is_equiv(None, '1'))
        self.assertFalse(is_equiv('', '1'))


class ExtractionTest(unittest.TestCase):
    def test_last_boxed_balances_nested_braces(self):
        self.assertEqual(last_boxed(r'so \boxed{\frac{1}{2}} done'), r'\frac{1}{2}')
        self.assertEqual(last_boxed(r'\boxed{1} then \boxed{2}'), '2')
        self.assertEqual(last_boxed(r'\fbox{7}'), '7')
        self.assertEqual(last_boxed(r'\boxed 5$'), '5')
        self.assertIsNone(last_boxed(r'\boxed{unbalanced'))
        self.assertIsNone(last_boxed('no box'))

    def test_extract_answer_prefers_boxed_then_hash_line(self):
        self.assertEqual(extract_answer('work\n#### 7'), ('7', 'hash'))
        self.assertEqual(extract_answer(r'\boxed{3}' + '\n#### 7'), ('3', 'boxed'))
        self.assertEqual(extract_answer('#### 7\nmore text'), (None, None))
        self.assertEqual(extract_answer('nothing here'), (None, None))
        self.assertEqual(extract_answer(r'\boxed{}'), (None, None))


class GradeTest(unittest.TestCase):
    def test_correct_invalid_and_cap(self):
        ok = grade(r'Thus \boxed{\frac{1}{2}}.', '0.5', [1, 2, 3], 8, 'eos')
        self.assertEqual((ok['correct'], ok['invalid'], ok['marker']), (1, False, 'boxed'))
        bad = grade('I give up', '0.5', [1], 8, 'eos')
        self.assertEqual((bad['correct'], bad['invalid'], bad['empty']), (0, True, False))
        capped = grade(r'\boxed{2}', '2', list(range(8)), 8, 'cap')
        self.assertEqual((capped['correct'], capped['cap_terminated'], capped['length']), (1, True, 8))
        self.assertTrue(grade('  ', '1', [1], 8, 'eos')['empty'])

    def test_rejects_inconsistent_termination(self):
        with self.assertRaises(ValueError):
            grade('x', '1', [1, 2], 8, 'cap')
        with self.assertRaises(ValueError):
            grade('x', '1', [1], 8, 'stop')
        with self.assertRaises(ValueError):
            grade('x', None, [1], 8, 'eos')


if __name__ == '__main__':
    unittest.main()
