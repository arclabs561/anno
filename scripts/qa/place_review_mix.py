"""Rank distinct location reviews from a native model and a training dictionary."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from types import MappingProxyType
from typing import NamedTuple

from english_ner_source_replay import canonical, sha
from lowercase_place_metrics import _bounds, _occurrences, _reference
from norwegian_nuner_places import read_predictions
from norwegian_place_review_budget import _confidence_bits, _update
from norwegian_review_transfer import SourceRow

BUDGET = 200
QUOTAS = tuple(range(0, BUDGET + 1, 25))
RRF_K = 60


@dataclass(frozen=True)
class TrainingPlaces:
    cohort: str
    seen: frozenset[str]
    majority: Mapping[str, tuple[int, int]]
    rows: int
    ordered_source_sha256: str
    ordered_gold_sha256: str


def _literal_occurrences(text, entries, by_first, max_width):
    if text == text.lower():
        yield from _occurrences(text, by_first)
        return
    # Lowercasing can expand a character. Count original offsets and normalize
    # individual source slices, as the native lexicon does before lookup.
    for start in range(len(text)):
        if start and text[start - 1].isalnum():
            continue
        for end in range(start + 1, min(len(text), start + max_width) + 1):
            if end < len(text) and text[end].isalnum():
                continue
            key = text[start:end].lower()
            if key in entries:
                yield key, (start, end)


def fit_training(train_rows: Iterable[SourceRow]) -> TrainingPlaces:
    """Fit each locale separately, retaining votes and eligible occurrence counts."""
    source_hash, gold_hash = sha256(), sha256()
    places, people, ids = set(), set(), set()
    training = []
    cohort = None
    for row in train_rows:
        if cohort is None:
            cohort = row.cohort
        if row.split != "train" or row.cohort != cohort or row.identity in ids:
            raise ValueError("Fit requires unique rows from one training cohort")
        ids.add(row.identity)
        marked = set()
        for (start, end), kind in _reference(row).items():
            if kind == "place_name":
                places.add(row.text[start:end].lower())
                marked.add((start, end))
            elif kind == "person":
                people.add(row.text[start:end].lower())
        training.append((row.text, marked))
        _update(source_hash, row.identity, sha(row.text.encode()))
        _update(gold_hash, row.identity, row.spans)
    if cohort is None:
        raise ValueError("Cannot fit an empty training cohort")

    eligible = places - people
    by_first = defaultdict(list)
    for entry in eligible:
        by_first[entry[0]].append(entry)
    max_width = max(map(len, eligible), default=0)
    votes, occurrences = Counter(), Counter()
    for text, marked in training:
        for entry, span in _literal_occurrences(text, eligible, by_first, max_width):
            occurrences[entry] += 1
            votes[entry] += span in marked
    majority = {
        entry: (votes[entry], occurrences[entry])
        for entry in sorted(eligible)
        if 2 * votes[entry] > occurrences[entry]
    }
    return TrainingPlaces(
        cohort,
        frozenset(places),
        MappingProxyType(majority),
        len(ids),
        source_hash.hexdigest(),
        gold_hash.hexdigest(),
    )


class Span(NamedTuple):
    """A paid review is a source row and a half-open Unicode character interval."""

    row: int
    start: int
    end: int


def _ordered_spans_sha256(spans, identities):
    digest = sha256()
    for span in spans:
        digest.update(canonical([identities[span.row], span.start, span.end]) + b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class RankedQueues:
    neural: tuple[Span, ...]
    dictionary: tuple[Span, ...]
    familiar: tuple[Span, ...]
    unseen: tuple[Span, ...]

    def select(self, budget: int, quota: int | None) -> tuple[Span, ...]:
        """Take an unseen prefix and a familiar prefix, backfilling unused seats."""
        if type(budget) is not int or budget < 0:
            raise ValueError("Review budget must be a nonnegative integer")
        if quota is None:
            return self.neural[:budget]
        if type(quota) is not int or not 0 <= quota <= budget:
            raise ValueError("Unseen quota must be an integer within the review budget")
        size = min(budget, len(self.unseen) + len(self.familiar))
        unseen = min(len(self.unseen), quota)
        unseen = max(unseen, size - len(self.familiar))
        return self.unseen[:unseen] + self.familiar[: size - unseen]


def _rank(neural, dictionary, familiar):
    """Rank using the complete source streams. All inputs are independent of test gold."""
    # The stored occurrence is the highest native binary32 confidence for the
    # interval. At that score, publisher row and native entity order break ties.
    neural_ranked = tuple(
        sorted(neural, key=lambda s: (-neural[s][0], s.row, neural[s][1]))
    )

    def dictionary_key(span):
        exact, total = dictionary[span]
        return -Fraction(exact, total), -exact, span

    dictionary_ranked = tuple(sorted(dictionary, key=dictionary_key))
    scores = defaultdict(Fraction)
    for ranked in (neural_ranked, dictionary_ranked):
        for rank, span in enumerate(ranked, 1):
            if span in familiar:
                scores[span] += Fraction(1, RRF_K + rank)
    return RankedQueues(
        neural_ranked,
        dictionary_ranked,
        tuple(sorted(familiar, key=lambda s: (-scores[s], s))),
        tuple(s for s in neural_ranked if s not in familiar),
    )


@dataclass
class _Reference:
    ids: list[str]
    places: set[Span]
    seen_places: set[Span]
    people: list[list[Span]]
    rows_with_places: set[int]

    def add(self, row, training):
        row_index = len(self.ids)
        self.ids.append(row.identity)
        self.people.append([])
        for (start, end), kind in _reference(row).items():
            span = Span(row_index, start, end)
            if kind == "place_name":
                self.places.add(span)
                self.rows_with_places.add(row_index)
                if row.text[start:end].lower() in training.seen:
                    self.seen_places.add(span)
            elif kind == "person":
                self.people[row_index].append(span)

    def summary(self):
        return {
            "marked_places": len(self.places),
            "marked_places_seen": len(self.seen_places),
            "marked_places_unseen": len(self.places) - len(self.seen_places),
            "marked_people": sum(map(len, self.people)),
            "rows_without_marked_place": len(self.ids) - len(self.rows_with_places),
        }

    def pool_exact(self, name, candidates):
        hits = self.places.intersection(candidates)
        return {
            f"{name}_exact": len(hits),
            f"{name}_exact_seen": len(hits & self.seen_places),
            f"{name}_exact_unseen": len(hits - self.seen_places),
        }

    def queue(self, selected, baseline_hits, familiar):
        hits = self.places.intersection(selected)
        touched_people = set()
        touching, unseen, no_place = 0, 0, 0
        for span in selected:
            overlaps = [
                person
                for person in self.people[span.row]
                if person.start < span.end and span.start < person.end
            ]
            touched_people.update(overlaps)
            touching += bool(overlaps)
            unseen += span not in familiar
            no_place += span.row not in self.rows_with_places
        paired = {}
        for action, slots in (
            ("retained", baseline_hits & hits),
            ("gained", hits - baseline_hits),
            ("lost", baseline_hits - hits),
        ):
            paired[f"{action}_seen"] = len(slots & self.seen_places)
            paired[f"{action}_unseen"] = len(slots - self.seen_places)
        return {
            "reviews": len(selected),
            "reviews_seen": len(selected) - unseen,
            "reviews_unseen": unseen,
            "correct": len(hits),
            "correct_seen": len(hits & self.seen_places),
            "correct_unseen": len(hits - self.seen_places),
            "loc_suggestions_touching_person": touching,
            "people_touched": len(touched_people),
            "reviews_on_rows_without_place": no_place,
            "ordered_selection_sha256": _ordered_spans_sha256(selected, self.ids),
            "paired": paired,
        }


def evaluate_split(
    rows: Iterable[SourceRow],
    neural_records: Iterable[dict],
    dictionary_spans: Iterable[Iterable[tuple[int, int, str]]],
    training: TrainingPlaces,
    *,
    budget: int = BUDGET,
    quotas: Iterable[int] = QUOTAS,
    inspect_ranked: Callable[[RankedQueues, tuple[str, ...], frozenset[Span]], None]
    | None = None,
):
    """Return aggregate scores. A local observer may compare queues using the original spans."""
    if type(budget) is not int or budget < 0:
        raise ValueError("Review budget must be a nonnegative integer")
    quotas = tuple(quotas)
    if any(type(q) is not int or not 0 <= q <= budget for q in quotas) or len(
        set(quotas)
    ) != len(quotas):
        raise ValueError("Each unseen quota must be distinct and within the budget")
    reference = _Reference([], set(), set(), [], set())
    ids, familiar = set(), set()
    neural, dictionary = {}, {}
    neural_locs, dictionary_locs, native_scores = 0, 0, 0
    digests = {
        name: sha256()
        for name in ("source", "gold", "neural", "dictionary", "confidence")
    }
    split = None
    for index, (row, record, words) in enumerate(
        zip(rows, neural_records, dictionary_spans, strict=True)
    ):
        if split is None:
            split = row.split
        if row.cohort != training.cohort or row.split != split or row.identity in ids:
            raise ValueError(
                "Review requires unique aligned rows from one split of the fitted cohort"
            )
        ids.add(row.identity)
        spans = read_predictions(row, record)
        scores = [_confidence_bits(entity) for entity in record["entities"]]
        native_scores += len(scores)
        for position, ((start, end, kind), bits) in enumerate(
            zip(spans, scores, strict=True)
        ):
            if kind != "LOC":
                continue
            neural_locs += 1
            span = Span(index, start, end)
            if span not in neural or bits > neural[span][0]:
                neural[span] = bits, position
            if row.text[start:end].lower() in training.seen:
                familiar.add(span)
        words = tuple(words)
        for start, end, kind in words:
            _bounds(row, start, end)
            key = row.text[start:end].lower()
            if kind != "LOC" or key not in training.majority:
                raise ValueError("Dictionary output is not a fitted majority location")
            span = Span(index, start, end)
            dictionary_locs += 1
            dictionary[span] = training.majority[key]
            familiar.add(span)
        reference.add(row, training)
        for name, value in (
            ("source", sha(row.text.encode())),
            ("gold", row.spans),
            ("neural", spans),
            ("dictionary", words),
            ("confidence", scores),
        ):
            _update(digests[name], row.identity, value)
    if not ids:
        raise ValueError("Cannot review an empty split")
    ranked = _rank(neural, dictionary, familiar)
    if inspect_ranked is not None:
        inspect_ranked(ranked, tuple(reference.ids), frozenset(reference.places))
    baseline = ranked.select(budget, None)
    baseline_hits = reference.places.intersection(baseline)
    union = neural.keys() | dictionary.keys()
    both = neural.keys() & dictionary.keys()
    return {
        "cohort": training.cohort,
        "split": split,
        "rows": len(ids),
        "budget": budget,
        "reference": reference.summary(),
        "candidates": {
            "native_scores": native_scores,
            "neural": len(neural),
            "dictionary": len(dictionary),
            "both": len(both),
            "union": len(union),
            "union_seen": len(familiar),
            "union_unseen": len(ranked.unseen),
            **reference.pool_exact("neural", neural),
            **reference.pool_exact("dictionary", dictionary),
            **reference.pool_exact("both", both),
            **reference.pool_exact("union", union),
            "oracle_correct_at_budget": min(budget, len(reference.places & union)),
            "neural_duplicate_locations": neural_locs - len(neural),
            "dictionary_duplicate_locations": dictionary_locs - len(dictionary),
        },
        "baseline": reference.queue(baseline, baseline_hits, familiar),
        "candidate_rank_hashes": {
            source: _ordered_spans_sha256(spans, reference.ids)
            for source, spans in (
                ("neural", ranked.neural),
                ("dictionary", ranked.dictionary),
                ("unseen", ranked.unseen),
                ("familiar_fused", ranked.familiar),
            )
        },
        "quotas": {
            str(quota): reference.queue(
                ranked.select(budget, quota), baseline_hits, familiar
            )
            for quota in sorted(quotas)
        },
        **{
            f"ordered_{name}_sha256": digest.hexdigest()
            for name, digest in digests.items()
        },
    }


def choose_quota(validation_receipt) -> int | None:
    """Maximize unseen then all exact hits on validation while preserving baseline total."""
    if validation_receipt["split"] != "validation":
        raise ValueError("Quota selection requires a validation split")
    baseline = validation_receipt["baseline"]
    best = (baseline["correct_unseen"], baseline["correct"])
    choice = None
    # An exact tie with pure neural retains it. Ascending quotas resolve ties
    # among improving alternatives independently of mapping insertion order.
    for q, queue in sorted(
        validation_receipt["quotas"].items(), key=lambda item: int(item[0])
    ):
        score = (queue["correct_unseen"], queue["correct"])
        if queue["correct"] >= baseline["correct"] and score > best:
            choice, best = int(q), score
    return choice
