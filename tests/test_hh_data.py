import unittest
from scripts.hh_rlhf.prepare import extract,canonical
class HHDataTests(unittest.TestCase):
    def test_roles_and_last_answer(self):
        p,m=extract('\n\nHuman: Hi\n\nAssistant: Hello\n\nHuman: Can you help?\n\nAssistant: Yes')
        self.assertEqual([r['role'] for r in m],['user','assistant','user'])
        self.assertTrue(p.endswith('\n\nAssistant:'))
        self.assertEqual(m[-1]['content'],'Can you help?')
    def test_normalized_dedup(self):
        self.assertEqual(canonical([{'role':'user','content':'Hello   world'}]),canonical([{'role':'user','content':'Hello world'}]))
    def test_bad_roles_rejected(self):
        with self.assertRaises(ValueError):extract('\n\nHuman: Hi\n\nHuman: Hi\n\nAssistant: Yes')
if __name__=='__main__':unittest.main()
