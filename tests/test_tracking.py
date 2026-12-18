import unittest

from fsk.tracking import Tracker, numbers_only
from fsk.train import language_group


class TrackingTest(unittest.TestCase):
    def test_only_numbers_leave(self):
        metrics = {"loss": 0.5, "text": "Заказ келмеді", "ok": True,
                   "decoders": {"mbr": {"mean_score": 0.9, "field_accuracy": {"product": 0.8}, "note": "x"}}}
        self.assertEqual(numbers_only(metrics),
                         {"loss": 0.5, "decoders/mbr/mean_score": 0.9, "decoders/mbr/field_accuracy/product": 0.8})

    def test_off_does_nothing(self):
        t = Tracker("off", "x", "g", "train", {"a": 1}, ".")
        t.log({"loss": 1.0}, step=1)
        t.summary({"seconds": 2})
        t.finish()
        self.assertIsNone(t.run)

    def test_language_group(self):
        self.assertEqual(language_group({"language": "kk", "main_language": ""}), "kk")
        self.assertEqual(language_group({"language": "mixed", "main_language": "kk"}), "kk")
        self.assertEqual(language_group({"language": "mixed", "main_language": "ru"}), "ru")
        self.assertEqual(language_group({"language": "ru", "main_language": ""}), "ru")


if __name__ == "__main__":
    unittest.main()
