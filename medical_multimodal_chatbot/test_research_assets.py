"""Documentation and configuration guard tests (stdlib only)."""
import json
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parent

class ResearchAssetsTests(unittest.TestCase):
    def test_speech_template_is_valid(self):
        data=json.loads((ROOT/"speech_pairs.template.json").read_text(encoding="utf-8"))
        self.assertTrue(data["pairs"])
        for pair in data["pairs"]:
            self.assertTrue(pair["id"])
            self.assertTrue(pair["typed_question"])
            self.assertTrue(pair["audio_file"])

    def test_research_protocol_exists(self):
        text=(ROOT/"RESEARCH_EXPERIMENT_PROTOCOL.md").read_text(encoding="utf-8")
        self.assertIn("WER",text)
        self.assertIn("Limitations",text)

if __name__=="__main__": unittest.main()
