from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.output_evaluation import hh_presentation


class HHAppendixTests(unittest.TestCase):
    BEGIN = "% BEGIN GENERATED HH-RLHF APPENDIX\n"
    END = "% END GENERATED HH-RLHF APPENDIX\n"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manuscript = self.root / "paper-decoding/main.tex"
        self.manuscript.parent.mkdir()
        root = patch.object(hh_presentation, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)

    def test_updates_only_the_marked_appendix(self):
        prefix = "Manuscript before the appendix.\n\n" + self.BEGIN
        suffix = self.END + "\nFollowing appendix.\n\\end{document}\n"
        self.manuscript.write_text(prefix + "Old appendix.\n" + suffix)

        hh_presentation.update_appendix("New appendix.\n")

        expected = prefix + "New appendix.\n" + suffix
        self.assertEqual(self.manuscript.read_text(), expected)
        hh_presentation.update_appendix("New appendix.\n")
        self.assertEqual(self.manuscript.read_text(), expected)

    def test_rejects_invalid_markers_without_writing(self):
        cases = [
            "No markers.\n",
            self.BEGIN + "Missing end.\n",
            "Missing beginning.\n" + self.END,
            self.BEGIN + self.BEGIN + self.END,
            self.BEGIN + self.END + self.END,
            self.END + self.BEGIN,
        ]
        for text in cases:
            with self.subTest(text=text):
                self.manuscript.write_text(text)
                with self.assertRaises(ValueError):
                    hh_presentation.update_appendix("Replacement.\n")
                self.assertEqual(self.manuscript.read_text(), text)


if __name__ == "__main__":
    unittest.main()
