"""Anchor every Nordic NuNER confidence and certify an observed replay using the original bins."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import confidence_replay as numeric
from nordic_place_sources import LOCALES, SPLITS, source_metadata
from norwegian_nuner_places import write_atomic

SCHEMA = "anno.nordic-place-confidence/v1"
CAPTURE_SCHEMA = "anno.nordic-place-confidence-capture/v1"
PROOF_SCHEMA = "anno.nordic-place-confidence-proof/v1"
SHARDS = {
    f"{locale}-{split}": (locale, split) for locale in LOCALES for split in SPLITS
}
RAW = "ordered_confidence_sha256"
SOURCE = "ordered_source_sha256"
TYPED = "ordered_output_sha256"
PAYLOAD = "ordered_nonconfidence_payload_sha256"
BINS = "ordered_bins_sha256"
DECISIONS = "decision_evidence_sha256"


def _digest(value):
    return sha256(numeric._stable(value)).hexdigest()


def decision_digest(panel):
    """Fingerprint measured ranks and all ten review queues before applying the selection lock."""
    derived = {"producer", RAW, "selected", "diagnostic", "selection_sha256"}
    return _digest({key: value for key, value in panel.items() if key not in derived})


def _check_anchor(anchor):
    hashes = {SOURCE, TYPED, RAW, PAYLOAD, BINS, DECISIONS}
    if not isinstance(anchor, dict) or set(anchor) != hashes | {
        "rows",
        "scores",
        "phase_codes",
    }:
        raise ValueError("Unknown Nordic confidence anchor fields")
    if not all(numeric._digest(anchor[key]) for key in hashes):
        raise ValueError("Invalid fingerprint in the Nordic confidence anchor")
    scores, codes = anchor["scores"], anchor["phase_codes"]
    if (
        type(anchor["rows"]) is not int
        or anchor["rows"] < 1
        or type(scores) is not int
        or scores < 0
        or not isinstance(codes, str)
        or re.fullmatch("[0-9a-f]*", codes) is None
        or len(codes) != (scores + numeric.BLOCK - 1) // numeric.BLOCK
    ):
        raise ValueError("Invalid Nordic confidence anchor counts or phase codes")


def _link_panel(panel, anchor, shard, raw):
    locale, split = SHARDS[shard]
    if (panel["locale"], panel["split"], panel["cohort"]) != (
        locale,
        split,
        f"MASSIVE {locale}",
    ):
        raise ValueError(f"Review receipt has the wrong locale or split for {shard}")
    for field, observed in (
        ("rows", panel["rows"]),
        ("scores", panel["candidates"]["native_scores"]),
        (SOURCE, panel[SOURCE]),
        (TYPED, panel["ordered_neural_sha256"]),
        (PAYLOAD, panel["producer"][PAYLOAD]),
        (DECISIONS, decision_digest(panel)),
    ):
        if type(observed) is not type(anchor[field]) or observed != anchor[field]:
            raise ValueError(
                f"Review receipt disagrees with the {shard} anchor on {field}"
            )
    if not numeric._digest(raw) or panel[RAW] != raw:
        raise ValueError(
            f"Review receipt has a different raw confidence fingerprint for {shard}"
        )


def profile(stream, panel, shard):
    codes, _ = numeric.reference_phases(stream.scores)
    anchor = {
        "rows": stream.rows,
        "scores": len(stream.scores),
        **stream.hashes,
        "phase_codes": codes,
        BINS: numeric.binned_hash(stream.scores, codes),
        DECISIONS: decision_digest(panel),
    }
    _link_panel(panel, anchor, shard, stream.hashes[RAW])
    return anchor


def _publisher_panel(panel, shard):
    if (
        panel["source"] != source_metadata(*SHARDS[shard])
        or panel["rows"] != panel["source"]["rows"]
    ):
        raise ValueError(f"Incomplete or different publisher source for {shard}")


def capture(streams, panel, shard):
    """Capture a first observation in the shard job while the private stream is available."""
    _publisher_panel(panel, shard)
    stream = numeric.read_stream(Path(streams) / f"nuner-{shard}.jsonl")
    anchor = profile(stream, panel, shard)
    return {
        "schema": CAPTURE_SCHEMA,
        "split": shard,
        "method_sha256": _digest(numeric.METHOD),
        "anchor_sha256": _digest(anchor),
        "anchor": anchor,
    }


def _combine(study, get_capture):
    panels = study["panels"]
    if set(panels) != set(SHARDS):
        raise ValueError(
            "Generating a reference requires all nine original Nordic study panels"
        )
    anchors = {}
    for shard in SHARDS:
        panel = panels[shard]
        _publisher_panel(panel, shard)
        record = get_capture(shard, panel)
        if (
            not isinstance(record, dict)
            or set(record)
            != {"schema", "split", "method_sha256", "anchor_sha256", "anchor"}
            or (record["schema"], record["split"], record["method_sha256"])
            != (CAPTURE_SCHEMA, shard, _digest(numeric.METHOD))
        ):
            raise ValueError(f"Expected the original numeric capture for {shard}")
        anchor = record["anchor"]
        _check_anchor(anchor)
        if record["anchor_sha256"] != _digest(anchor):
            raise ValueError(f"The captured anchor fingerprint differs for {shard}")
        _link_panel(panel, anchor, shard, anchor[RAW])
        anchors[shard] = anchor
    return {"schema": SCHEMA, "method": numeric.METHOD, "splits": anchors}


def generate(streams, study):
    return _combine(study, lambda shard, panel: capture(streams, panel, shard))


def assemble(anchors, study):
    return _combine(
        study,
        lambda shard, _: json.loads((Path(anchors) / f"{shard}.json").read_bytes()),
    )


def read_reference(path):
    result = json.loads(Path(path).read_bytes())
    if (
        not isinstance(result, dict)
        or set(result) != {"schema", "method", "splits"}
        or result["schema"] != SCHEMA
        or numeric._stable(result["method"]) != numeric._stable(numeric.METHOD)
        or not isinstance(result["splits"], dict)
        or set(result["splits"]) != set(SHARDS)
    ):
        raise ValueError(
            "Expected the complete nine-shard Nordic confidence reference and method"
        )
    for shard, anchor in result["splits"].items():
        _check_anchor(anchor)
        if anchor["rows"] != source_metadata(*SHARDS[shard])["rows"]:
            raise ValueError(
                f"Wrong publisher row count in the {shard} confidence reference"
            )
    return result


def _proof(anchor, raw, shard):
    return {
        "schema": PROOF_SCHEMA,
        "split": shard,
        "anchor_sha256": _digest(anchor),
        "status": "exact" if raw == anchor[RAW] else "bounded",
        "measured_confidence_sha256": raw,
        "reference_confidence_sha256": anchor[RAW],
        "absolute_difference_strictly_below": numeric.WIDTH / numeric.UNIT,
        **{
            key: anchor[key] for key in ("rows", "scores", SOURCE, TYPED, PAYLOAD, BINS)
        },
    }


def verify_stream(stream_path, anchor, shard, *, strict_bitwise=False):
    """Read the observed private file and use the original phase for every native score."""
    _check_anchor(anchor)
    stream = numeric.read_stream(Path(stream_path))
    for field, observed in (
        ("rows", stream.rows),
        ("scores", len(stream.scores)),
        *((key, stream.hashes[key]) for key in (SOURCE, TYPED, PAYLOAD)),
    ):
        if observed != anchor[field]:
            raise ValueError(
                f"Private stream differs from the {shard} reference on {field}"
            )
    if numeric.binned_hash(stream.scores, anchor["phase_codes"]) != anchor[BINS]:
        raise ValueError(
            f"The pointwise bound failed for {shard} because a confidence changed its original bin"
        )
    if strict_bitwise and stream.hashes[RAW] != anchor[RAW]:
        raise ValueError(
            f"The {shard} replay is bounded but its raw binary32 scores differ"
        )
    return _proof(anchor, stream.hashes[RAW], shard)


def validate_proof(proof, anchor, actual_panel, expected_panel, shard):
    """Bind a shard job's witness to the trusted anchor and independently scored review receipts."""
    _check_anchor(anchor)
    _link_panel(actual_panel, anchor, shard, actual_panel[RAW])
    if expected_panel is not None:
        _link_panel(expected_panel, anchor, shard, anchor[RAW])
    if numeric._stable(proof) != numeric._stable(
        _proof(anchor, actual_panel[RAW], shard)
    ):
        raise ValueError(
            f"Numeric proof does not bind the original bins and measured raw scores for {shard}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser(
        "generate",
        help="Freeze all nine original streams and their measured review evidence",
    )
    collect = commands.add_parser(
        "capture", help="Capture the original bins in one measurement job"
    )
    collect.add_argument(
        "--panel",
        type=Path,
        required=True,
        help="Original measured panel JSON for this shard",
    )
    combine = commands.add_parser(
        "assemble", help="Build the original reference from nine measured captures"
    )
    combine.add_argument(
        "--anchors",
        type=Path,
        required=True,
        help="Directory of LOCALE-SPLIT.json captures",
    )
    check = commands.add_parser(
        "verify", help="Verify one private stream and emit its aggregate CI witness"
    )
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument(
        "--strict-bitwise",
        action="store_true",
        help="Also require the original raw binary32 scores",
    )
    for command in (create, combine):
        command.add_argument(
            "--study",
            type=Path,
            required=True,
            help="Independently scored Nordic study JSON",
        )
    for command in (collect, check):
        command.add_argument("--locale", choices=LOCALES, required=True)
        command.add_argument("--split", choices=SPLITS, required=True)
    for command in (create, collect, check):
        command.add_argument(
            "--streams",
            type=Path,
            required=True,
            help="Directory of private nuner-LOCALE-SPLIT.jsonl files",
        )
    for command in (create, collect, combine, check):
        command.add_argument("--out", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        inputs = [
            vars(args)[name]
            for name in ("panel", "study", "reference")
            if name in vars(args)
        ]
        if args.command == "assemble":
            inputs.extend(args.anchors / f"{shard}.json" for shard in SHARDS)
        else:
            inputs.extend(args.streams / f"nuner-{shard}.jsonl" for shard in SHARDS)
        if args.out.resolve() in {path.resolve() for path in inputs}:
            parser.error(
                "Choose an output distinct from every measurement or verification input"
            )
        if args.command == "generate":
            result = generate(args.streams, json.loads(args.study.read_bytes()))
        elif args.command == "assemble":
            result = assemble(args.anchors, json.loads(args.study.read_bytes()))
        elif args.command == "capture":
            result = capture(
                args.streams,
                json.loads(args.panel.read_bytes()),
                f"{args.locale}-{args.split}",
            )
        else:
            shard = f"{args.locale}-{args.split}"
            anchor = read_reference(args.reference)["splits"][shard]
            result = verify_stream(
                args.streams / f"nuner-{shard}.jsonl",
                anchor,
                shard,
                strict_bitwise=args.strict_bitwise,
            )
        write_atomic(
            args.out, [(json.dumps(result, sort_keys=True, indent=2) + "\n").encode()]
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
