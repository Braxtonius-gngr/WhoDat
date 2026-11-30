"""Tests for score.py. Run: py -m unittest"""

import unittest

from score import parse_scripts, score

SAMPLE = """# Practice
## Script A: sample
**Nurse:** Is she taking the furosemide, twenty milligrams?
**Caregiver:** Yes, every morning.

## Script B: other
**Doctor:** Start empagliflozin.

## Word list
- furosemide
- empagliflozin (Jardiance)
"""


class ScoreTest(unittest.TestCase):
  def setUp(self):
    self.scripts, self.terms = parse_scripts(SAMPLE)

  def test_parse(self):
    self.assertEqual(sorted(self.scripts), ["A", "B"])
    self.assertEqual(self.scripts["A"][0][0], "Nurse")
    self.assertEqual(self.terms, ["furosemide", "empagliflozin", "Jardiance"])

  def test_perfect(self):
    segs = [
      {"speaker": "SPEAKER_01", "text": "Is she taking the furosemide, twenty milligrams?"},
      {"speaker": "SPEAKER_00", "text": "Yes, every morning."},
    ]
    r = score(self.scripts["A"], segs, self.terms)
    self.assertEqual(r["words"], 1.0)
    self.assertEqual(r["medicines"], 1.0)
    self.assertEqual(r["speakers"], 1.0)
    self.assertEqual(r["speaker_map"], {"SPEAKER_01": "Nurse", "SPEAKER_00": "Caregiver"})

  def test_misheard_medicine_and_digits(self):
    segs = [{"speaker": "S1", "text": "Is she taking the fur a semide, 20 milligrams? Yes, every morning."}]
    r = score(self.scripts["A"], segs, self.terms)
    self.assertEqual(r["medicines"], 0.0)
    self.assertEqual(r["medicines_missed"], ["furosemide"])
    self.assertLess(r["words"], r["words_no_numbers"] + 1e-9)
    self.assertLess(r["speakers"], 1.0)

  def test_no_terms_in_script(self):
    r = score([("Nurse", "Hello there.")], [{"speaker": "S", "text": "Hello there."}], self.terms)
    self.assertIsNone(r["medicines"])


if __name__ == "__main__":
  unittest.main()
