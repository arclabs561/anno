"""Fit literal training-place lists and score their effects against typed references."""

import json
from collections import Counter, defaultdict
from hashlib import sha256

from norwegian_review_transfer import normalized_key

LOC_OUTCOMES = ("exact_place", "exact_person", "exact_other", "partial", "unmarked")


def _bounds(row, start, end):
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(row.text)
    ):
        raise ValueError(f"Invalid Unicode span bounds on {row.identity}")


def _reference(row):
    labels = {}
    for start, end, label in row.spans:
        _bounds(row, start, end)
        if not label or (start, end) in labels:
            raise ValueError(
                f"Missing label or repeated reference boundary on {row.identity}"
            )
        labels[start, end] = label
    return labels


def template_key(row):
    """Normalize literal text and replace each author-supplied slot with its type."""
    key = []
    end = 0
    for (start, stop), label in sorted(_reference(row).items()):
        if start < end:
            raise ValueError(
                f"Overlapping slots cannot define a template on {row.identity}"
            )
        key.extend(("literal", token) for token in normalized_key(row.text[end:start]))
        key.append(("slot", label))
        end = stop
    key.extend(("literal", token) for token in normalized_key(row.text[end:]))
    return tuple(key)


def _occurrences(text, by_first_character):
    """Count nested and overlapping text matches before the native decoder selects spans."""
    for start, char in enumerate(text):
        if start and text[start - 1].isalnum():
            continue
        for entry in by_first_character.get(char, ()):
            end = start + len(entry)
            if text.startswith(entry, start) and (
                end == len(text) or not text[end].isalnum()
            ):
                yield entry, (start, end)


def inventories(train_rows):
    """Return raw/majority sets, all training place surfaces, and aggregate fit counts."""
    place_surfaces, person_surfaces = set(), set()
    train = []
    ids = set()
    for row in train_rows:
        if (
            row.cohort != "MASSIVE nb-NO"
            or row.split != "train"
            or row.text != row.text.lower()
        ):
            raise ValueError(
                "Fit the place inventories only on original lowercase MASSIVE nb-NO training rows"
            )
        if row.identity in ids:
            raise ValueError(f"Repeated training row identity {row.identity}")
        ids.add(row.identity)
        labels = _reference(row)
        marked = {span for span, label in labels.items() if label == "place_name"}
        train.append((row.text, marked))
        place_surfaces.update(row.text[a:b] for a, b in marked)
        person_surfaces.update(
            row.text[a:b] for (a, b), label in labels.items() if label == "person"
        )

    raw = place_surfaces - person_surfaces
    by_first = defaultdict(list)
    for entry in raw:
        by_first[entry[0]].append(entry)
    total, exact = Counter(), Counter()
    for text, marked in train:
        for entry, bounds in _occurrences(text, by_first):
            total[entry] += 1
            exact[entry] += bounds in marked
    majority = {entry for entry in raw if 2 * exact[entry] > total[entry]}
    policies = {"raw": raw, "majority": majority}
    metadata = {
        "training_rows": len(train),
        "training_marked_places": sum(len(marked) for _, marked in train),
        "training_place_surfaces": len(place_surfaces),
        "training_person_surfaces": len(person_surfaces),
        "person_vetoed_entries": len(place_surfaces & person_surfaces),
        "tied_entries_with_occurrences": sum(
            2 * exact[e] == total[e] and total[e] > 0 for e in raw
        ),
        "entries_without_boundary_valid_occurrences": sum(total[e] == 0 for e in raw),
    }
    for policy, entries in policies.items():
        metadata[f"{policy}_entries"] = len(entries)
        metadata[f"{policy}_training_occurrences"] = sum(total[e] for e in entries)
        metadata[f"{policy}_exact_training_occurrences"] = sum(
            exact[e] for e in entries
        )
        serialized = json.dumps(
            sorted(entries), ensure_ascii=False, separators=(",", ":")
        )
        metadata[f"{policy}_entries_sha256"] = sha256(serialized.encode()).hexdigest()
    return policies, place_surfaces, metadata


def _touches(span, others):
    return any(a < span[1] and span[0] < b for a, b in others)


def _queue(queue, labels, places, persons):
    outcomes = Counter(dict.fromkeys(LOC_OUTCOMES, 0))
    for span, count in queue.items():
        if span in places:
            outcome = "exact_place"
        elif span in persons:
            outcome = "exact_person"
        elif span in labels:
            outcome = "exact_other"
        elif _touches(span, labels):
            outcome = "partial"
        else:
            outcome = "unmarked"
        outcomes[outcome] += count
    return outcomes


def score_row(row, baseline, trial, places, persons, inventory):
    """Return additive counts. Queues count suggestions; hits and conflicts count gold identities."""
    if places & persons:
        raise ValueError("Place and person reference label sets must be disjoint")
    labels = _reference(row)
    gold_places = {s for s, label in labels.items() if label in places}
    gold_people = {s for s, label in labels.items() if label in persons}
    seen = {s for s in gold_places if row.text[s[0] : s[1]].lower() in inventory}
    strata = {"seen": seen, "unseen": gold_places - seen}
    counts = Counter(
        rows=1, marked_places=len(gold_places), marked_people=len(gold_people)
    )
    for name, gold in strata.items():
        counts[f"marked_places_{name}"] = len(gold)

    queues, place_hits, person_hits, people_touched = {}, {}, {}, {}
    for arm, predictions in (("base", baseline), ("trial", trial)):
        queue, per_bounds, types = Counter(), set(), Counter()
        for start, end, kind in predictions:
            _bounds(row, start, end)
            if not isinstance(kind, str) or not kind:
                raise ValueError(f"Missing prediction label on {row.identity}")
            types[kind] += 1
            if kind == "LOC":
                queue[start, end] += 1
            elif kind == "PER":
                per_bounds.add((start, end))
        queues[arm] = queue
        place_hits[arm] = gold_places.intersection(queue)
        person_hits[arm] = gold_people & per_bounds
        people_touched[arm] = {s for s in gold_people if _touches(s, queue)}
        counts[f"{arm}_outputs"] = types.total()
        counts[f"{arm}_loc"] = types["LOC"]
        counts[f"{arm}_per"] = types["PER"]
        counts[f"{arm}_other"] = types.total() - types["LOC"] - types["PER"]
        for kind, n in _queue(queue, labels, gold_places, gold_people).items():
            counts[f"{arm}_loc_{kind}"] = n
        counts[f"{arm}_place_exact"] = len(place_hits[arm])
        counts[f"{arm}_place_missed"] = len(gold_places - place_hits[arm])
        counts[f"{arm}_person_exact"] = len(person_hits[arm])
        counts[f"{arm}_people_touched_by_loc"] = len(people_touched[arm])
        counts[f"{arm}_people_exact_loc"] = len(gold_people.intersection(queue))
        for name, gold in strata.items():
            counts[f"{arm}_place_exact_{name}"] = len(place_hits[arm] & gold)

    for name, hits in (("place", place_hits), ("person", person_hits)):
        gained, lost = hits["trial"] - hits["base"], hits["base"] - hits["trial"]
        counts[f"{name}_gained"] = len(gained)
        counts[f"{name}_lost"] = len(lost)
        counts[f"{name}_retained"] = len(hits["base"] & hits["trial"])
        if name == "place":
            for stratum, gold in strata.items():
                counts[f"place_gained_{stratum}"] = len(gained & gold)
                counts[f"place_lost_{stratum}"] = len(lost & gold)

    added = queues["trial"] - queues["base"]
    counts["added_loc"] = added.total()
    counts["removed_loc"] = (queues["base"] - queues["trial"]).total()
    for kind, n in _queue(added, labels, gold_places, gold_people).items():
        counts[f"added_loc_{kind}"] = n
    counts["added_loc_touching_person"] = sum(
        n for s, n in added.items() if _touches(s, gold_people)
    )
    counts["added_loc_touching_base_correct_person"] = sum(
        n for s, n in added.items() if _touches(s, person_hits["base"])
    )
    newly_touched = people_touched["trial"] - people_touched["base"]
    new_exact = gold_people.intersection(queues["trial"]) - queues["base"].keys()
    counts["new_loc_on_person"] = len(newly_touched)
    counts["new_exact_loc_on_person"] = len(new_exact)
    counts["new_partial_only_loc_on_person"] = len(
        newly_touched - queues["trial"].keys()
    )
    counts["new_loc_on_base_correct_person"] = len(newly_touched & person_hits["base"])
    counts["new_loc_on_retained_correct_person"] = len(
        newly_touched & person_hits["base"] & person_hits["trial"]
    )
    return counts
