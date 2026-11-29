"""Mutually exclusive error attribution and source binding for the after-lock diagnostic."""

import json
import unittest
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import confidence_replay
import nordic_place_misses as misses
import nordic_place_review as study
from english_ner_source_replay import canonical
from nordic_place_streams import _annotation
from place_review_mix import RankedQueues, Span, evaluate_split, fit_training
from test_norwegian_place_review_budget import record
from test_place_review_mix import row


def scope(rows):
    def ordered(lines):
        return sha256(b"".join(canonical(line) + b"\n" for line in lines)).hexdigest()

    return {
        "archive_sha256": "a" * 64,
        "member_sha256": "b" * 64,
        "rows": len(rows),
        "ordered_publisher_ids_sha256": ordered(r.identity for r in rows),
        "ordered_fields_sha256": ordered(
            [r.identity, r.text, _annotation(r)] for r in rows
        ),
    }


class PairedPrompts(unittest.TestCase):
    def arm_fixture(self, unfamiliar):
        ids = ("familiar-prompt", "common-prompt", "swedish-prompt")
        first, second, third, fourth, extra = (Span(0, i, i + 1) for i in range(5))
        familiar = (first, second, third, fourth)
        ranked = RankedQueues(
            neural=(*familiar, *unfamiliar),
            dictionary=(extra,),
            familiar=(second, extra, third, fourth, first),
            unseen=unfamiliar,
        )
        gold = {first, extra, *unfamiliar}

        def ordered(candidates):
            return sha256(
                b"".join(
                    canonical([ids[s.row], s.start, s.end]) + b"\n" for s in candidates
                )
            ).hexdigest()

        pure = {
            "reviews": 4,
            "reviews_seen": 4,
            "reviews_unseen": 0,
            "correct": 1,
            "correct_seen": 1,
            "correct_unseen": 0,
            "ordered_selection_sha256": ordered(familiar),
        }
        mixed = {
            "reviews": 4,
            "reviews_seen": 2,
            "reviews_unseen": 2,
            "correct": 3,
            "correct_seen": 1,
            "correct_unseen": 2,
            "ordered_selection_sha256": ordered((*unfamiliar, second, extra)),
            "paired": {"gained_unseen": 2, "lost_unseen": 0},
        }
        rows = [
            row(identity, text)
            for identity, text in zip(
                ids, ("abcde", "abcdefghijklmn", "abcde"), strict=True
            )
        ]
        panel = {
            "budget": 4,
            "baseline": pure,
            "selected": mixed,
            "reference": {"marked_places_unseen": len(unfamiliar)},
        }
        return ranked, ids, gold, panel, rows, {"a", "e"}

    def test_multiple_gained_slots_count_once_per_prompt_across_translations(self):
        danish = self.arm_fixture((Span(1, 1, 3), Span(1, 4, 7)))
        swedish = self.arm_fixture((Span(1, 7, 12), Span(2, 1, 3)))
        report, da_gains = misses.compare_ranked_arms(*danish, 2)
        other, sv_gains = misses.compare_ranked_arms(*swedish, 2)
        self.assertEqual(
            (report["gained_unfamiliar_slots"], other["gained_unfamiliar_slots"]),
            (2, 2),
        )
        self.assertEqual(da_gains, {"common-prompt"})
        self.assertEqual(sv_gains, {"common-prompt", "swedish-prompt"})
        self.assertEqual(
            misses.paired_prompt_counts(da_gains, sv_gains),
            {
                "prompts_gaining_in_both": 1,
                "prompts_gaining_in_either": 2,
                "prompts_gaining_only_in_danish": 0,
                "prompts_gaining_only_in_swedish": 1,
            },
        )
        self.assertEqual(
            report["familiar_hits_in_mix_vs_lane_matched_neural"],
            {"gained": 1, "lost": 1, "retained": 0},
        )
        arms = report["arms"]
        self.assertEqual([arms[n]["reviews"] for n in arms], [4, 4, 4])
        self.assertEqual(arms["neural_at_locked_lane_sizes"]["reviews_seen"], 2)
        self.assertEqual(arms["neural_at_locked_lane_sizes"]["reviews_unseen"], 2)
        self.assertEqual(arms["neural_at_locked_lane_sizes"]["correct"], 3)
        self.assertNotEqual(
            arms["neural_at_locked_lane_sizes"]["ordered_selection_sha256"],
            arms["locked_mix"]["ordered_selection_sha256"],
        )
        self.assertNotIn("common-prompt", json.dumps(report))

    def test_rejects_changed_paid_identities_unfillable_lanes_and_mismatched_prompt_sets(
        self,
    ):
        ranked, ids, gold, panel, rows, seen = self.arm_fixture(
            (Span(1, 1, 3), Span(1, 4, 7))
        )
        forged = deepcopy(panel)
        forged["selected"]["ordered_selection_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "Private selected identities"):
            misses.compare_ranked_arms(ranked, ids, gold, forged, rows, seen, 2)
        with self.assertRaisesRegex(ValueError, "frozen unfamiliar-place totals"):
            misses.compare_ranked_arms(ranked, ids, gold, panel, rows, set(), 2)
        # The union has enough distinct candidates. Neural can supply only one familiar seat.
        extra_unfamiliar = (*ranked.unseen, Span(2, 4, 6))
        scarce = replace(
            ranked,
            neural=(ranked.neural[0], *extra_unfamiliar),
            unseen=extra_unfamiliar,
        )
        with self.assertRaisesRegex(ValueError, "candidate supply"):
            misses.compare_ranked_arms(scarce, ids, gold, panel, rows, seen, 2)
        panels = {
            f"{locale}-test": {
                "rows": 3,
                "source": {"ordered_publisher_ids_sha256": digest},
            }
            for locale, digest in [("da-DK", "a" * 64), ("sv-SE", "b" * 64)]
        }
        with self.assertRaisesRegex(
            ValueError, "same complete ordered publisher prompt IDs"
        ):
            misses.pair_prompts(None, None, None, panels, {"selected_quota": 2})

    def test_distinct_spellings_deduplicate_exact_hits_within_and_across_prompts(self):
        rows = [row("one", "İA Ø Ø isle"), row("two", "ø Q q R Z")]
        familiar = Span(0, 1, 2)
        old_first, old_again, old_isle = Span(0, 3, 4), Span(0, 5, 6), Span(0, 7, 11)
        same_form, new_first, new_again, old_r, new_z = (
            Span(1, start, start + 1) for start in (0, 2, 4, 6, 8)
        )
        gold = {
            familiar,
            old_first,
            old_again,
            old_isle,
            same_form,
            new_first,
            new_again,
            old_r,
            new_z,
        }
        partial = Span(0, 7, 9)
        baseline = [familiar, old_first, old_again, old_isle, old_r, partial]
        selected = [familiar, same_form, new_first, new_again, new_z, partial]
        result = misses.unfamiliar_spelling_yield(rows, {"a"}, gold, baseline, selected)
        self.assertEqual(
            result,
            {
                "marked_occurrences": 8,
                "distinct_marked_spellings": 5,
                "pure_neural": {
                    "correct_occurrences": 4,
                    "distinct_spellings": 3,
                    "spellings_matched_more_than_once": 1,
                },
                "locked_mix": {
                    "correct_occurrences": 4,
                    "distinct_spellings": 3,
                    "spellings_matched_more_than_once": 1,
                },
                "spellings_gained": 2,
                "spellings_lost": 2,
                "spellings_retained": 1,
                "gained_occurrences_with_baseline_spelling": 1,
            },
        )


class EmissionDiagnosis(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.directory = Path(self.work.name)
        self.train = [
            replace(
                row("7", "ø", [(0, 1, "place_name")], "train"), cohort="MASSIVE da-DK"
            )
        ]
        self.fitted = fit_training(self.train)
        self.text = "Ø aa bb cc dd ee ff"
        places = [
            (0, 1, "place_name"),
            *((i, i + 2, "place_name") for i in range(2, 18, 3)),
        ]
        self.rows = [
            replace(row("2", self.text, places, "test"), cohort="MASSIVE da-DK"),
            replace(row("1", "p", [(0, 1, "person")], "test"), cohort="MASSIVE da-DK"),
        ]
        guesses = [
            (0, 1, "LOC", 0.99),
            (2, 4, "LOC", 0.95),
            (2, 4, "PER", 0.94),
            (2, 4, "LOC", 0.9),
            (5, 7, "ORG", 0.9),
            (4, 6, "LOC", 0.85),
            (8, 9, "PER", 0.84),
            (8, 9, "LOC", 0.83),
            (12, 14, "ORG", 0.82),
            (17, 19, "LOC", 0.81),
        ]
        self.records = [record(self.rows[0], guesses), record(self.rows[1], [])]
        self.stream = self.directory / "nuner-da-DK-test.jsonl"
        self.stream.write_bytes(b"".join(canonical(r) + b"\n" for r in self.records))
        self.source = scope(self.rows)
        self.meta = patch.object(
            misses.source, "source_metadata", wraps=misses.source.source_metadata
        )
        original_metadata = misses.source.source_metadata
        metadata = self.meta.start()
        self.addCleanup(self.meta.stop)
        metadata.side_effect = lambda loc, split: (
            scope(self.train)
            if loc == "da-DK" and split == "train"
            else self.source
            if loc == "da-DK" and split == "test"
            else original_metadata(loc, split)
        )
        self.panel = self.panel_with_budget(1, (1,), 1)

    def panel_with_budget(self, budget, quotas, selected):
        raw = evaluate_split(
            self.rows, self.records, [[], []], self.fitted, budget=budget, quotas=quotas
        )
        return {
            **raw,
            "source": self.source,
            "locale": "da-DK",
            "split": "test",
            "role": "transfer-test",
            "training": study.training_receipt("da-DK", self.train, self.fitted),
            "selected": raw["quotas"][str(selected)],
            "selection_sha256": "4" * 64,
            "producer": {
                "ordered_nonconfidence_payload_sha256": confidence_replay.read_stream(
                    self.stream
                ).hashes["ordered_nonconfidence_payload_sha256"],
            },
        }

    def diagnose(self, rows=None, records=None, panel=None):
        return misses.diagnose(
            self.rows if rows is None else rows,
            self.records if records is None else records,
            self.fitted,
            self.panel if panel is None else panel,
        )

    def test_categories_exclude_familiar_gold_and_recover_both_sides_of_the_cutoff(
        self,
    ):
        result = self.diagnose()
        self.assertEqual(result["marked_unfamiliar_places"], 6)
        self.assertEqual(
            result["outcomes"],
            {
                "exact_loc": 2,
                "exact_per_or_org": 1,
                "partial_loc": 1,
                "partial_per_or_org": 1,
                "no_overlap": 1,
            },
        )
        self.assertEqual(
            result["locked_queue"],
            {
                "unfamiliar_reviews": 1,
                "exact_loc_selected": 1,
                "exact_loc_outside_queue": 1,
            },
        )
        self.assertEqual(
            result["recall"],
            {
                "selected_of_marked": 0.166667,
                "emitted_outside_queue_of_marked": 0.166667,
                "emitted_at_any_rank_of_marked": 0.333333,
            },
        )
        self.assertNotIn(self.text, json.dumps(result, ensure_ascii=False))

    def test_crossing_span_can_explain_two_places_but_each_place_has_one_reason(self):
        gold = row(
            "1",
            "😀a bc de",
            [(0, 2, "place_name"), (3, 5, "place_name"), (6, 8, "place_name")],
        )
        spans = [
            (1, 4, "LOC"),
            (1, 4, "LOC"),
            (3, 5, "PER"),
            (3, 5, "ORG"),
            (5, 6, "LOC"),
        ]
        self.assertEqual(
            misses.row_outcomes(gold, set(), spans),
            {"partial_loc": 1, "exact_per_or_org": 1, "no_overlap": 1},
        )
        self.assertEqual(
            misses.row_outcomes(gold, set(), [(1, 4, "LOC")]),
            {"partial_loc": 2, "no_overlap": 1},
        )
        with self.assertRaisesRegex(ValueError, "pinned NuNER prompts"):
            misses.row_outcomes(gold, set(), [(0, 2, "MISC")])

    def test_same_slot_counts_on_translated_or_reordered_rows_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "cohort"):
            self.diagnose(rows=[replace(r, cohort="MASSIVE sv-SE") for r in self.rows])
        translated = replace(self.rows[0], text=self.text.replace("aa", "åå"))
        records = deepcopy(self.records)
        records[0] = record(
            translated,
            [
                (e["start"], e["end"], e["type"], e["confidence"])
                for e in records[0]["entities"]
            ],
        )
        with self.assertRaisesRegex(ValueError, "locale-specific fields differ"):
            self.diagnose(rows=[translated, self.rows[1]], records=records)
        with self.assertRaisesRegex(ValueError, "publisher identities"):
            self.diagnose(rows=self.rows[::-1], records=self.records[::-1])
        with self.assertRaisesRegex(
            ValueError, "publisher split or training familiarity"
        ):
            self.diagnose(
                panel={
                    **self.panel,
                    "training": {
                        **self.panel["training"],
                        "ordered_familiar_spellings_sha256": "9" * 64,
                    },
                }
            )

    def test_matching_native_counts_do_not_hide_refreshes_of_types_positions_scores_or_payload(
        self,
    ):
        for field, value, message in (
            ("type", "ORG", "ordered_neural_sha256"),
            ("confidence", 0.941, "ordered_confidence_sha256"),
            ("negated", True, "nonconfidence payload"),
        ):
            changed = deepcopy(self.records)
            changed[0]["entities"][2][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.diagnose(records=changed)
        changed = deepcopy(self.records)
        changed[0]["entities"][2].update(start=3, text="a")
        with self.assertRaisesRegex(ValueError, "ordered_neural_sha256"):
            self.diagnose(records=changed)
        for changed in (self.records[:1], [*self.records, self.records[-1]]):
            with self.assertRaises(ValueError):
                self.diagnose(records=changed)

    def test_official_pool_and_paid_prefix_are_verified_independently(self):
        bad_pool = deepcopy(self.panel)
        bad_pool["candidates"]["union_exact_unseen"] -= 1
        bad_selection = deepcopy(self.panel)
        bad_selection["selected"]["correct_unseen"] = 0
        for bad in (bad_pool, bad_selection):
            with self.assertRaisesRegex(ValueError, "locked queue"):
                self.diagnose(panel=bad)
        bad_rank = deepcopy(self.panel)
        bad_rank["candidate_rank_hashes"]["unseen"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "Complete unseen ranks"):
            self.diagnose(panel=bad_rank)
        self.assertEqual(
            misses._rates(dict.fromkeys(misses.REASONS, 0), 0),
            {
                "selected_of_marked": None,
                "emitted_outside_queue_of_marked": None,
                "emitted_at_any_rank_of_marked": None,
            },
        )

    def test_pure_neural_and_every_mixed_workload_use_the_same_unfamiliar_prefix(self):
        for budget in range(8):
            panel = self.panel_with_budget(budget, range(budget + 1), 0)
            for queue in (panel["baseline"], *panel["quotas"].values()):
                result = self.diagnose(panel={**panel, "selected": queue})
                self.assertEqual(
                    result["locked_queue"]["exact_loc_selected"],
                    queue["correct_unseen"],
                )
                self.assertEqual(result["outcomes"]["exact_loc"], 2)

    def test_score_command_validates_the_study_panel_and_replays_the_private_file(self):
        lock = study.read(misses.LOCK)
        panel = self.panel_with_budget(
            study.BUDGET, study.QUOTAS, lock["selected_quota"]
        )
        panel.update(schema=study.PANEL_SCHEMA, method_commit=study.METHOD)
        producer = misses.streams._backend("e" * 64, "anno fixture")
        del producer["input"]
        panel["producer"].update(producer, lexicon_executable_sha256="f" * 64)
        panel = study.apply_lock(panel, lock)
        panel_path, output = (
            self.directory / "panel.json",
            self.directory / "diagnostic.json",
        )
        study.write(panel_path, panel)
        args = [
            "score",
            "--locale",
            "da-DK",
            "--split",
            "test",
            "--cache",
            str(self.directory),
            "--streams",
            str(self.directory),
            "--panel",
            str(panel_path),
            "--output",
            str(output),
        ]
        with patch.object(
            misses.source, "load_split", side_effect=[self.train, self.rows]
        ):
            misses.main(args)
        result = study.read(output)
        self.assertEqual(result["outcomes"], self.diagnose()["outcomes"])
        self.assertEqual(result["locked_queue"]["exact_loc_selected"], 2)
        self.assertEqual(result["locked_queue"]["exact_loc_outside_queue"], 0)
        panel["selected"] = {**panel["selected"], "reviews_unseen": 0}
        study.write(panel_path, panel)
        with self.assertRaisesRegex(ValueError, "locked rule"):
            misses.main(args)
        self.assertEqual(result, study.read(output))

    def test_assembly_rejects_same_counts_from_swapped_locales_or_changed_reasons(self):
        item = self.diagnose()
        lock = study.read(misses.LOCK)
        panels = self.directory / "panels"
        for locale, split in misses.SPLITS:
            part = {
                **item,
                "locale": locale,
                "split": split,
                "role": study.role(locale, split),
                "source": misses.source.source_metadata(locale, split),
                "selection_sha256": lock["selection_sha256"],
                "panel_decision_sha256": (
                    lock["validation"]["decision_evidence_sha256"]
                    if locale == "nb-NO"
                    else study.digest(locale)
                ),
            }
            study.write(panels / f"{locale}-{split}.json", part)
        expected, output = (
            self.directory / "expected.json",
            self.directory / "actual.json",
        )
        args = ["assemble", "--panels", str(panels), "--output"]
        misses.main([*args, str(expected)])
        misses.main([*args, str(output), "--expected", str(expected)])
        self.assertEqual(output.read_bytes(), expected.read_bytes())
        danish, swedish = (panels / f"{loc}-test.json" for loc in ("da-DK", "sv-SE"))
        original = study.read(danish)
        study.write(danish, study.read(swedish))
        with self.assertRaisesRegex(ValueError, "Unexpected locale"):
            misses.main([*args, str(output)])
        original["outcomes"]["partial_per_or_org"] -= 1
        original["outcomes"]["partial_loc"] += 1
        study.write(danish, original)
        with self.assertRaisesRegex(ValueError, "differ from the expected"):
            misses.main([*args, str(output), "--expected", str(expected)])
