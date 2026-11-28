import unittest

from norwegian_routing_paired import paired


def study():
    splits = {}
    for source, split in (("massive", "test"), ("clinical", "external")):
        queues = {
            "nuner": {
                "suggestions": 4,
                "correct": 2,
                "per_suggestions": 3,
                "correct_typed_people": 2,
            },
            "conditional": {
                "suggestions": 5,
                "correct": 2,
                "per_suggestions": 1,
                "correct_typed_people": 1,
            },
        }
        group = {
            "rows": 10,
            "marked_places": 3,
            "marked_people": 2,
            "calls": {"always_nuner": 10, "conditional_nuner": 7, "skipped_nuner": 3},
            "queues": queues,
            "paired": {
                "place_retained": 1,
                "place_gained": 1,
                "place_lost": 1,
                "person_retained": 1,
                "person_gained": 0,
                "person_lost": 1,
            },
        }
        splits[f"{source}-{split}"] = {
            "routing": {
                "schema": "anno.lowercase-place-routing/v1",
                "source": source,
                "split": split,
                "groups": {"full": group},
            }
        }
    return {"schema": "anno.norwegian-lowercase-neural/v1", "splits": splits}


class PairedRoutingTest(unittest.TestCase):
    def test_equal_net_count_preserves_each_identity_swap_and_reviewer_cost(self):
        place, person, *_ = paired(study())["rows"]
        self.assertEqual((place["gained"], place["lost"]), (1, 1))
        self.assertEqual(place["baseline"]["correct"], place["candidate"]["correct"])
        self.assertEqual(place["candidate"], {"calls": 7, "correct": 2, "unmatched": 3})
        self.assertEqual((person["gained"], person["lost"]), (0, 1))

    def test_mismatched_review_queue_is_rejected(self):
        data = study()
        data["splits"]["massive-test"]["routing"]["groups"]["full"]["paired"][
            "person_lost"
        ] = 0
        with self.assertRaisesRegex(ValueError, "hits disagree"):
            paired(data)
