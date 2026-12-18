"""Synthetic unit tests only. No experimental scores."""
import unittest

from scorecard import CELLS, COUNTS, FIELDS, LOWER, UNPAIRED, evaluate, targets


class TestScorecard(unittest.TestCase):
    def setUp(self):
        self.roster = list("ABCDEF")
        self.rows = []
        for d, metric in CELLS:
            for i, method in enumerate(self.roster):
                v = i / 10 if metric in LOWER else 1 - i / 10
                source = "UIEB" if d in UNPAIRED else d
                self.rows.append(dict(zip(FIELDS, [
                    method, "v1", method + "-" + source, "p1", "test", d,
                    metric, str(COUNTS[d]), str(v)])))

    def score(self, rows):
        return evaluate(rows, "A", self.roster)

    def test_direction_and_ties(self):
        self.assertTrue(self.score(self.rows)["targets"]["ideal"]["both"])
        self.rows[1]["value"] = self.rows[0]["value"]
        result = self.score(self.rows)
        self.assertEqual(result["paired_wins"], 14)
        self.assertEqual(result["paired_worst"], 2)
        self.assertFalse(result["targets"]["ideal"]["both"])

    def test_missing_duplicate_or_bad_data(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1], self.rows[6:]):
            with self.assertRaises(ValueError):
                self.score(rows)
        for key, value in (("n", "1"), ("version", "v2"), ("protocol", "p2"),
                           ("checkpoint", "other"), ("split", "val"), ("value", "nan")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.score(self.rows[:-1] + [dict(self.rows[-1], **{key: value})])

    def test_boundaries(self):
        for level, wins, top, first, worst in (
                ("stage", 13, 9, 5, 5), ("expected", 14, 11, 6, 4), ("ideal", 15, 12, 9, 3)):
            fr = [1]*wins + [2]*(15-wins)
            nr = [1]*first + [3]*(top-first) + [worst]*(12-top)
            self.assertTrue(targets(fr, nr)["targets"][level]["both"])
            for idx, value in ((0, 2), (top-1, 4), (-1, worst+1)):
                bad = nr.copy()
                bad[idx] = value
                self.assertFalse(targets(fr, bad)["targets"][level]["both"])
            fr[0] = 2
            self.assertFalse(targets(fr, nr)["targets"][level]["both"])


if __name__ == "__main__":
    unittest.main()
