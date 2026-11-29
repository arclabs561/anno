"""The two published WNUT label mappings must preserve mention boundaries."""

import unittest

from transfer import DOMAIN_LABELS, SOCIAL_LABELS, parse_bio, rows_for


class TransferProjection(unittest.TestCase):
    def test_adjacent_group_and_corporation_keep_separate_boundaries(self):
        tagged = parse_bio(
            "🦊\tO\nThe\tB-group\nBand\tI-group\nInc\tB-corporation\nX\tB-product\n\n"
            "empty\tO\n"
        )
        narrow = list(rows_for(tagged, DOMAIN_LABELS, set()))
        broader = list(rows_for(tagged, SOCIAL_LABELS, set()))
        self.assertEqual(narrow[0]["gold"], [[11, 14, "ORG"]])
        self.assertEqual(broader[0]["gold"], [[2, 10, "ORG"], [11, 14, "ORG"]])
        self.assertEqual(narrow[0]["sha"], broader[0]["sha"])
        self.assertEqual(narrow[1]["gold"], [])
        self.assertEqual(
            [row["id"] for row in rows_for(tagged, SOCIAL_LABELS, {0})], ["wnut/test/1"]
        )


if __name__ == "__main__":
    unittest.main()
