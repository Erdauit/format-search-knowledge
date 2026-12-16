import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from synthetic import make_slots, twists_for  # noqa: E402

from fsk.schema import ALLOWED  # noqa: E402


class SlotsTest(unittest.TestCase):
    def test_deterministic_and_balanced(self):
        slots = make_slots(300, seed=1)
        self.assertEqual(slots, make_slots(300, seed=1))
        self.assertEqual(Counter(s["language"] for s in slots), {"kk": 100, "ru": 100, "mixed": 100})
        self.assertEqual(len({s["id"] for s in slots}), 300)

    def test_labels_are_valid_and_twists_fit(self):
        for s in make_slots(500, seed=2):
            for field in ("product", "problem_type", "customer_request", "language"):
                self.assertIn(s[field], ALLOWED[field])
            self.assertEqual(bool(s["main_language"]), s["language"] == "mixed")
            if s["customer_request"] == "cancel_order":
                self.assertEqual(s["problem_type"], "late")
            if s["twist"]:
                self.assertIn(s["twist"], twists_for(s))
            if s["twist"] == "packaging_only":
                self.assertNotEqual(s["problem_type"], "damaged")


if __name__ == "__main__":
    unittest.main()
