"""Run pinned stock NuNER on a complete Nordic MASSIVE split and bind its private output."""

import argparse
import json
import os
import re
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import nordic_place_sources as sources
from english_ner_source_replay import canonical, predict, sha
from norwegian_lowercase_places import native_outputs
from norwegian_nuner_places import (
    CHECKPOINT,
    FILES,
    MODEL,
    checkpoint,
    file_sha,
    read_predictions,
    write_atomic,
)
from norwegian_place_review_budget import _confidence_bits, _update
from replay_reader_cases import unique_fields

STOCK_THRESHOLD = 0.5
SCHEMA = "anno.nordic-place-nuner-stream/v1"


def dictionary_rows(panel, rows, entries):
    """Match this locale's supplied training entries with the native lexicon backend."""
    for _, lexicon in native_outputs(panel, entries, rows):
        yield tuple(lexicon)


def _validated(row, record):
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("entities"), list)
        or type(record.get("entity_count")) is not int
        or type(record.get("text_length")) is not int
    ):
        raise ValueError(f"Invalid native NuNER record at {row.identity}")
    spans = read_predictions(row, record)
    if any(not label for _, _, label in spans):
        raise ValueError(f"Empty native NuNER type at {row.identity}")
    return spans, [_confidence_bits(entity) for entity in record["entities"]]


def stock_predictions(row, record):
    """Check that native output could come from the three pinned prompts and cutoff."""
    spans, scores = _validated(row, record)
    if any(label not in {"PER", "ORG", "LOC"} for _, _, label in spans):
        raise ValueError("Unexpected type from the three stock NuNER prompts")
    if any(entity["confidence"] < STOCK_THRESHOLD for entity in record["entities"]):
        raise ValueError("NuNER prediction falls below the published stock threshold")
    return spans, scores


def read_records(rows, path):
    """Read one complete native record per supplied row, preserving empty rows and order."""
    with Path(path).open("rb") as stream:
        for row, line in zip(rows, stream, strict=True):
            record = json.loads(line, object_pairs_hook=unique_fields)
            stock_predictions(row, record)
            yield record


def _backend(binary_sha, version):
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Missing native Anno version")
    if not isinstance(binary_sha, str) or not re.fullmatch("[a-f0-9]{64}", binary_sha):
        raise ValueError("Invalid native executable SHA-256")
    return {
        "requested": MODEL,
        "observed": MODEL,
        "version": version,
        "executable_sha256": binary_sha,
        "checkpoint": CHECKPOINT,
        "checkpoint_sha256": FILES,
        "prompts": ["person", "organization", "location"],
        "threshold": STOCK_THRESHOLD,
        "input": "Original supplied text and case",
    }


def _annotation(row):
    """Inverse of the publisher's literal [slot : surface] annotation grammar."""
    parts, end = [], 0
    for a, b, label in row.spans:
        if not end <= a < b <= len(row.text):
            raise ValueError(f"Invalid publisher slot order at {row.identity}")
        parts.extend((row.text[end:a], f"[{label} : {row.text[a:b]}]"))
        end = b
    return "".join((*parts, row.text[end:]))


def stream_receipt(rows, path, locale, split, binary_sha, version):
    """Fingerprint source, gold, ordered model output, confidence bits and exact JSONL bytes."""
    scope = sources.source_metadata(locale, split)
    backend = _backend(binary_sha, version)
    files, ids, fields = sha256(), sha256(), sha256()
    source, gold, output, confidence = sha256(), sha256(), sha256(), sha256()
    seen, labels = set(), Counter()
    with Path(path).open("rb") as stream:
        for row, line in zip(rows, stream, strict=True):
            if (
                row.cohort != f"MASSIVE {locale}"
                or row.split != split
                or row.identity in seen
            ):
                raise ValueError(
                    "Native stream requires unique rows of the specified locale and split"
                )
            seen.add(row.identity)
            record = json.loads(line, object_pairs_hook=unique_fields)
            spans, scores = stock_predictions(row, record)
            files.update(line)
            ids.update(canonical(row.identity) + b"\n")
            fields.update(canonical([row.identity, row.text, _annotation(row)]) + b"\n")
            _update(source, row.identity, sha(row.text.encode()))
            _update(gold, row.identity, row.spans)
            _update(output, row.identity, spans)
            _update(confidence, row.identity, scores)
            labels.update(label for _, _, label in spans)
    if (
        len(seen) != scope["rows"]
        or ids.hexdigest() != scope["ordered_publisher_ids_sha256"]
        or fields.hexdigest() != scope["ordered_fields_sha256"]
    ):
        raise ValueError(
            f"Native stream requires the complete pinned {locale} {split} rows and annotations"
        )
    return {
        "schema": SCHEMA,
        "locale": locale,
        "split": split,
        "rows": len(seen),
        "source": scope,
        "backend": backend,
        "outputs_by_type": dict(sorted(labels.items())),
        "predictions_file_sha256": files.hexdigest(),
        "ordered_source_sha256": source.hexdigest(),
        "ordered_gold_sha256": gold.hexdigest(),
        "ordered_output_sha256": output.hexdigest(),
        "ordered_confidence_sha256": confidence.hexdigest(),
    }


def verify_stream_receipt(rows, path, receipt, locale, split):
    """Recompute all evidence and protocol settings from the private file and its source."""
    backend = receipt["backend"]
    actual = stream_receipt(
        rows, path, locale, split, backend["executable_sha256"], backend["version"]
    )
    if json.dumps(receipt, sort_keys=True) != json.dumps(actual, sort_keys=True):
        raise ValueError(
            f"Native {locale} {split} receipt differs from source, backend or private predictions"
        )
    return actual


def predict_checkpoint(checkpoint_dir, rows, binary):
    """Send original row IDs and text to the stock NuNER CLI with only pinned weights."""
    with TemporaryDirectory() as temp:
        ckpt = Path(temp) / "nuner"
        ckpt.mkdir()
        for name in FILES:
            (ckpt / name).symlink_to((checkpoint_dir / name).resolve())
        env = {
            **os.environ,
            "NUNER_MODEL_PATH": str(ckpt),
            "ANNO_NO_DOWNLOADS": "1",
            "ANNO_S3_CACHE": "0",
            "HF_HUB_OFFLINE": "1",
            "RAYON_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        return predict(binary, MODEL, ((r.identity, r.text, ()) for r in rows), env)


def run(args):
    import fcntl

    binary = args.anno.resolve()
    destinations = (args.predictions.resolve(), args.output.resolve())
    protected = {
        binary,
        *((args.checkpoint / n).resolve() for n in FILES),
        *(
            (args.cache / "massive" / x["path"]).resolve()
            for x in [*sources.MEMBERS.values(), *sources.NOTICES]
        ),
    }
    if destinations[0] == destinations[1] or protected.intersection(destinations):
        raise ValueError(
            "Private predictions and aggregate output must have distinct paths separate from the inputs"
        )
    for destination in destinations:
        if destination.is_dir():
            raise IsADirectoryError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.fetch_source:
        sources.fetch(args.cache, (args.locale,))
    rows = sources.load_split(args.cache, args.locale, args.split)
    checkpoint(args.checkpoint, args.fetch_checkpoint)
    binary_sha = file_sha(binary)
    version = subprocess.check_output([binary, "--version"], text=True).strip()
    with (
        TemporaryDirectory(dir=args.predictions.parent) as work,
        TemporaryDirectory(dir=args.output.parent) as reports,
    ):
        stage = Path(work) / "predictions"
        predictions = predict_checkpoint(args.checkpoint, rows, binary)
        write_atomic(stage, (canonical(r) + b"\n" for r in predictions), private=True)
        receipt = stream_receipt(
            rows, stage, args.locale, args.split, binary_sha, version
        )
        report = Path(reports) / "receipt"
        report.write_text(
            json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        # Match the existing native-panel builder: concurrent runs may infer in
        # parallel, but publication of one validated pair must finish together.
        directory = os.open(args.predictions.parent, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            stage.replace(args.predictions)
            report.replace(args.output)
        finally:
            os.close(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locale", choices=sources.LOCALES, required=True)
    parser.add_argument("--split", choices=sources.SPLITS, required=True)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Owner-private MASSIVE cache"
    )
    parser.add_argument(
        "--anno", type=Path, required=True, help="ONNX-enabled native Anno CLI"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Pinned NuNER checkpoint directory",
    )
    parser.add_argument(
        "--predictions", type=Path, required=True, help="Owner-private raw native JSONL"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Aggregate stream receipt JSON"
    )
    parser.add_argument(
        "--fetch-source",
        action="store_true",
        help="Download missing pinned MASSIVE inputs and notices",
    )
    parser.add_argument(
        "--fetch-checkpoint",
        action="store_true",
        help="Download missing verified NuNER checkpoint files",
    )
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
