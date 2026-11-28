"""Generate anchored confidence fingerprints or verify one private NuNER replay."""

import argparse
import json
import re
import struct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from english_ner_source_replay import canonical
from norwegian_nuner_places import write_atomic
from norwegian_place_review_budget import _confidence_bits, _update

SPLITS = ("massive-train", "massive-validation", "massive-test", "clinical-external")
SCHEMA = "anno.norwegian-confidence-reference/v1"
BLOCK, PHASES, WIDTH, UNIT = 8, 16, 256, 1 << 24
METHOD = {
    "score": "native IEEE 754 binary32 in [0,1], negative zero normalized",
    "bin_width": "2^-16",
    "phase_spacing": "2^-20",
    "block_scores": BLOCK,
    "phases": PHASES,
    "phase_encoding": "one lowercase hexadecimal digit per block in publisher row and entity order",
    "phase_selection": "maximize the minimum whole 2^-24 units to a bin edge on reference scores, then choose the lowest phase",
    "bin_digest": "SHA-256 of canonical JSON [phase_codes, ordered_bins], where bin = floor((score - phase * 2^-20) / 2^-16)",
}
HASH = re.compile(r"[0-9a-f]{64}")
ROW_FIELDS = {
    "id",
    "model",
    "runtime_model",
    "source_sha256",
    "text_length",
    "entity_count",
    "entities",
}
ENTITY_REQUIRED = {"start", "end", "type", "text", "confidence"}
BUDGET_HASHES = (
    "ordered_source_sha256",
    "ordered_gold_sha256",
    "ordered_output_sha256",
    "ordered_confidence_sha256",
)


def _stable(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _digest(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


@dataclass
class Stream:
    """Observed native outputs with confidences scaled exactly by 2^24 for binning."""

    rows: int
    scores: list[float]
    hashes: dict[str, str]


def read_stream(path):
    """Reconstruct source, typed outputs and raw float32 hashes with the stock scorer's encoding."""
    scores, identities = [], set()
    source, outputs, raw, payload = (sha256() for _ in range(4))
    with path.open("rb") as data:
        for line in data:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != ROW_FIELDS:
                raise ValueError("Unknown native prediction record")
            identity, entities, length = row["id"], row["entities"], row["text_length"]
            if (
                not isinstance(identity, str)
                or not identity
                or identity in identities
                or row["model"] != "nuner"
                or row["runtime_model"] != "nuner"
                or not _digest(row["source_sha256"])
                or type(length) is not int
                or length < 0
                or not isinstance(entities, list)
                or type(row["entity_count"]) is not int
                or row["entity_count"] != len(entities)
            ):
                raise ValueError("Invalid or repeated native record or entity count")
            identities.add(identity)
            spans, bits, without_scores = [], [], []
            for entity in entities:
                if not isinstance(
                    entity, dict
                ) or not ENTITY_REQUIRED <= entity.keys() <= ENTITY_REQUIRED | {
                    "negated",
                    "quantifier",
                }:
                    raise ValueError("Unknown native entity shape")
                a, b, kind, surface = (
                    entity[k] for k in ("start", "end", "type", "text")
                )
                if (
                    type(a) is not int
                    or type(b) is not int
                    or not 0 <= a < b <= length
                    or not isinstance(kind, str)
                    or not kind
                    or not isinstance(surface, str)
                    or len(surface) != b - a
                ):
                    raise ValueError("Invalid native entity bounds or type")
                value = _confidence_bits(entity)
                bits.append(value)
                scores.append(struct.unpack(">f", value.to_bytes(4, "big"))[0] * UNIT)
                spans.append((a, b, kind))
                without_scores.append(
                    {k: v for k, v in entity.items() if k != "confidence"}
                )
            _update(source, identity, row["source_sha256"])
            _update(outputs, identity, spans)
            _update(raw, identity, bits)
            payload.update(_stable({**row, "entities": without_scores}) + b"\n")
    if not identities:
        raise ValueError("Empty prediction file")
    return Stream(
        len(identities),
        scores,
        {
            "ordered_source_sha256": source.hexdigest(),
            "ordered_output_sha256": outputs.hexdigest(),
            "ordered_confidence_sha256": raw.hexdigest(),
            "ordered_nonconfidence_payload_sha256": payload.hexdigest(),
        },
    )


def _bin(score, phase):
    # Input is score * 2^24. An integer origin and width give exact bins even below 0.5.
    return (int(score) - phase * (WIDTH // PHASES)) // WIDTH


def _margin(score, phase):
    tick = int(score)
    offset = (tick - phase * (WIDTH // PHASES)) % WIDTH
    # A sub-tick fraction reduces the whole-unit distance to the next edge by one.
    return min(offset, WIDTH - offset - (score != tick))


def reference_phases(scores):
    codes, margins = [], []
    for start in range(0, len(scores), BLOCK):
        block = scores[start : start + BLOCK]
        margin, negative_phase = max(
            (min(_margin(x, phase) for x in block), -phase) for phase in range(PHASES)
        )
        codes.append(format(-negative_phase, "x"))
        margins.append(margin)
    return "".join(codes), min(margins, default=None)


def binned_hash(scores, codes):
    if (
        not isinstance(codes, str)
        or len(codes) != (len(scores) + BLOCK - 1) // BLOCK
        or re.fullmatch("[0-9a-f]*", codes) is None
    ):
        raise ValueError("Invalid reference phase count or encoding")
    bins = [_bin(x, int(codes[i // BLOCK], 16)) for i, x in enumerate(scores)]
    return sha256(canonical([codes, bins])).hexdigest()


def _budget_link(stream, budget, key):
    source, split = key.split("-", 1)
    if (
        budget["schema"] != "anno.norwegian-place-review-budget/v1"
        or (budget["source"], budget["split"]) != (source, split)
        or type(budget["rows"]) is not int
        or budget["rows"] != stream.rows
        or any(not _digest(budget[field]) for field in BUDGET_HASHES)
        or any(
            stream.hashes[field] != budget[field]
            for field in BUDGET_HASHES
            if field != "ordered_gold_sha256"
        )
    ):
        raise ValueError(
            "Private predictions disagree with their own budget, source or typed output fingerprints"
        )
    queue = budget["queues"]["nuner"]
    sizes = [queue[k] for k in ("suggestions", "per_suggestions", "other_suggestions")]
    if any(type(size) is not int or size < 0 for size in sizes) or sum(sizes) != len(
        stream.scores
    ):
        raise ValueError("Private entity count disagrees with the budget")
    return {
        "rows": stream.rows,
        "scores": len(stream.scores),
        "ordered_source_sha256": stream.hashes["ordered_source_sha256"],
        "ordered_gold_sha256": budget["ordered_gold_sha256"],
        "ordered_output_sha256": stream.hashes["ordered_output_sha256"],
        "ordered_nonconfidence_payload_sha256": stream.hashes[
            "ordered_nonconfidence_payload_sha256"
        ],
        "budget_except_confidence_sha256": sha256(
            _stable(
                {k: v for k, v in budget.items() if k != "ordered_confidence_sha256"}
            )
        ).hexdigest(),
    }


def profile(stream, budget, key):
    linked = _budget_link(stream, budget, key)
    codes, margin = reference_phases(stream.scores)
    return {
        **linked,
        "ordered_confidence_sha256": stream.hashes["ordered_confidence_sha256"],
        "canonical_budget_sha256": sha256(_stable(budget)).hexdigest(),
        "phase_codes": codes,
        "minimum_margin_units_2^-24": margin,
        "ordered_bins_sha256": binned_hash(stream.scores, codes),
    }


def verify(stream, budget, key, expected, *, strict=False):
    linked = _budget_link(stream, budget, key)
    extra = {
        "ordered_confidence_sha256",
        "canonical_budget_sha256",
        "phase_codes",
        "minimum_margin_units_2^-24",
        "ordered_bins_sha256",
    }
    if not isinstance(expected, dict) or set(expected) != linked.keys() | extra:
        raise ValueError("Unknown confidence reference split shape")
    if any(
        type(expected[k]) is not type(v) or expected[k] != v for k, v in linked.items()
    ):
        raise ValueError(
            "Source, non-confidence outputs or review decisions differ from the reference"
        )
    if not all(
        _digest(expected[k])
        for k in ("ordered_bins_sha256", "ordered_confidence_sha256")
    ):
        raise ValueError("Invalid reference confidence fingerprint")
    anchored_budget = {
        **budget,
        "ordered_confidence_sha256": expected["ordered_confidence_sha256"],
    }
    if (
        sha256(_stable(anchored_budget)).hexdigest()
        != expected["canonical_budget_sha256"]
    ):
        raise ValueError(
            "The canonical confidence digest disagrees with its anchored budget"
        )
    margin = expected["minimum_margin_units_2^-24"]
    if (
        stream.scores and (type(margin) is not int or not 0 <= margin <= WIDTH // 2)
    ) or (not stream.scores and margin is not None):
        raise ValueError("Invalid reference margin")
    quantized = binned_hash(stream.scores, expected["phase_codes"])
    if quantized != expected["ordered_bins_sha256"]:
        raise ValueError(
            "At least one score changed reference bin; a pointwise bound cannot be certified"
        )
    measured, reference = (
        stream.hashes["ordered_confidence_sha256"],
        expected["ordered_confidence_sha256"],
    )
    exact = measured == reference
    if strict and not exact:
        raise ValueError(
            "The bounded replay does not match the bit-exact confidence fingerprint"
        )
    return {
        "status": "exact" if exact else "bounded",
        "split": key,
        "scores": len(stream.scores),
        "measured_confidence_sha256": measured,
        "reference_confidence_sha256": reference,
        "ordered_bins_sha256": quantized,
        "absolute_difference_strictly_below": 1 / 65536,
    }


def generate(directory, receipt):
    import assemble_norwegian_place_receipts as receipts

    if receipt["schema"] != receipts.SCHEMA or set(receipt["splits"]) != set(SPLITS):
        raise ValueError("Expected the published four-split neural receipt")
    profiles = {}
    for key in SPLITS:
        source, split = key.split("-", 1)
        pair = receipt["splits"][key]
        stock, routing, budget = (pair[k] for k in ("stock", "routing", "budget"))
        receipts.check_pair(source, split, stock, routing)
        receipts.check_budget(source, split, stock, routing, budget)
        stream = read_stream(directory / f"nuner-{key}.jsonl")
        profiles[key] = profile(stream, budget, key)
    return {"schema": SCHEMA, "method": METHOD, "splits": profiles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    create = subcommands.add_parser(
        "generate", help="Anchor all four canonical private prediction streams"
    )
    create.add_argument("--directory", type=Path, required=True)
    create.add_argument(
        "--receipt",
        type=Path,
        required=True,
        help="Published combined neural study JSON",
    )
    create.add_argument("--output", type=Path, required=True)
    check = subcommands.add_parser(
        "verify",
        help="Compare an observed private stream and its own budget to the published anchor",
    )
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--source", choices=("clinical", "massive"), required=True)
    check.add_argument(
        "--split", choices=("external", "train", "validation", "test"), required=True
    )
    check.add_argument("--predictions", type=Path, required=True)
    check.add_argument("--budget", type=Path, required=True)
    check.add_argument(
        "--strict",
        action="store_true",
        help="Require the canonical raw binary32 fingerprint as well",
    )
    args = parser.parse_args()
    try:
        if args.command == "generate":
            reference = generate(args.directory, json.loads(args.receipt.read_bytes()))
            write_atomic(
                args.output,
                [(json.dumps(reference, indent=2, sort_keys=True) + "\n").encode()],
            )
            return
        reference = json.loads(args.reference.read_bytes())
        key = f"{args.source}-{args.split}"
        if (
            set(reference) != {"schema", "method", "splits"}
            or reference["schema"] != SCHEMA
            or reference["method"] != METHOD
            or set(reference["splits"]) != set(SPLITS)
            or key not in SPLITS
        ):
            raise ValueError("Unknown confidence reference method or split scope")
        result = verify(
            read_stream(args.predictions),
            json.loads(args.budget.read_bytes()),
            key,
            reference["splits"][key],
            strict=args.strict,
        )
        print(json.dumps(result, sort_keys=True))
    except (KeyError, ValueError, TypeError) as error:
        parser.exit(1, f"Confidence replay failed: {error}\n")
    except OSError:
        parser.exit(1, "Confidence replay failed to read or write the requested file\n")


if __name__ == "__main__":
    main()
