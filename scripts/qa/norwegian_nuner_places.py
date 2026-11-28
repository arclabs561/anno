"""Replay stock NuNER on pinned Norwegian MASSIVE slots and synthetic clinical PHI."""

import argparse
import json
import os
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import norwegian_clinical_source as clinical
import norwegian_massive_source as massive
from english_ner_source_replay import canonical, predict, sha
from nuner_fallback_routing import CHECKPOINT, FILES, file_sha

MODEL = "nuner"
TARGETS = ("LOC", "PER")
OUTCOMES = ("exact_place", "exact_person", "other_exact", "partial", "unmarked")
SOURCES = {"massive": massive, "clinical": clinical}
SIZES = {
    "model.onnx": 1_849_839_003,
    "tokenizer.json": 8_657_176,
    "gliner_config.json": 888,
}


def read_predictions(row, result):
    entities = result["entities"]
    if (
        result["id"],
        result["model"],
        result["runtime_model"],
        result["text_length"],
        result["source_sha256"],
        result["entity_count"],
    ) != (
        row.identity,
        MODEL,
        MODEL,
        len(row.text),
        sha(row.text.encode()),
        len(entities),
    ):
        raise ValueError(
            f"NuNER runtime, row identity or source differs at {row.identity}"
        )
    spans = []
    for entity in entities:
        start, end, label = entity["start"], entity["end"], entity["type"]
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(row.text)
            or row.text[start:end] != entity["text"]
            or not isinstance(label, str)
        ):
            raise ValueError(f"Invalid NuNER surface or Unicode span at {row.identity}")
        spans.append((start, end, label))
    return spans


def boundary_outcome(start, end, gold, source):
    if (start, end) in gold:
        label = gold[start, end]
        if label in source.place_labels:
            return "exact_place"
        if label in source.person_labels:
            return "exact_person"
        return "other_exact"
    if any(a < end and start < b for a, b in gold):
        return "partial"
    return "unmarked"


def score(rows, predictions, source=massive):
    """Charge each proposed span once; recover each distinct gold identity at most once."""
    outcomes = {label: dict.fromkeys(OUTCOMES, 0) for label in TARGETS}
    recovered = {
        label: dict.fromkeys(sorted(source.place_labels | source.person_labels), 0)
        for label in TARGETS
    }
    source_labels, prediction_labels = Counter(), Counter()
    duplicates = Counter()
    source_digest, gold_digest, prediction_digest = sha256(), sha256(), sha256()
    count = nonempty = 0
    for row, result in zip(rows, predictions, strict=True):
        spans = read_predictions(row, result)
        gold = {(a, b): label for a, b, label in row.spans}
        if len(gold) != len(row.spans):
            raise ValueError(f"Ambiguous source boundaries at {row.identity}")
        count += 1
        nonempty += bool(spans)
        source_labels.update(gold.values())
        prediction_labels.update(label for _, _, label in spans)
        for accumulator, value in (
            (source_digest, [row.identity, sha(row.text.encode())]),
            (gold_digest, [row.identity, row.spans]),
            (prediction_digest, [row.identity, spans]),
        ):
            accumulator.update(canonical(value) + b"\n")
        seen = set()
        for start, end, label in spans:
            key = (start, end, label)
            repeated = key in seen
            seen.add(key)
            if repeated:
                duplicates[label] += 1
            if label not in outcomes:
                continue
            outcome = boundary_outcome(start, end, gold, source)
            outcomes[label][outcome] += 1
            if not repeated and outcome in {"exact_place", "exact_person"}:
                recovered[label][gold[start, end]] += 1
    return {
        "rows": count,
        "rows_with_predictions": nonempty,
        "recorded_slots": dict(sorted(source_labels.items())),
        "output_suggestions": dict(sorted(prediction_labels.items())),
        "duplicate_typed_suggestions": dict(sorted(duplicates.items())),
        "suggestion_outcomes": outcomes,
        "unique_exact_slots": recovered,
        "ordered_source_sha256": source_digest.hexdigest(),
        "ordered_gold_sha256": gold_digest.hexdigest(),
        "ordered_output_sha256": prediction_digest.hexdigest(),
    }


def measure(rows, predictions, binary_hash, version, source_name="massive"):
    source = SOURCES[source_name]
    if source_name == "massive":
        counts = {
            split: spec["rows"]
            for split, spec in massive.source_info["partitions"].items()
        }
        pin = {"url": massive.ARCHIVE_URL, "release": massive.source_info["release"]}
    else:
        counts = {"external": clinical.ROWS}
        pin = {"url": clinical.REPOSITORY, "revision": clinical.REVISION}
    pin["files_sha256"] = {f["path"]: f["sha256"] for f in source.source_info["files"]}
    splits = {}
    for row, result in zip(rows, predictions, strict=True):
        if row.cohort != source.COHORT or row.split not in counts:
            raise ValueError("Unexpected NuNER source or split")
        group = splits.setdefault(row.split, ([], []))
        group[0].append(row)
        group[1].append(result)
    if not splits:
        raise ValueError("The NuNER replay requires at least one complete split")
    panels = {}
    for split, (cases, results) in splits.items():
        panel = score(cases, results, source)
        if (
            panel["rows"] != counts[split]
            or len({r.identity for r in cases}) != counts[split]
        ):
            raise ValueError(f"Expected the complete {source.COHORT} {split} partition")
        if source_name == "massive":
            panel["ordered_publisher_fields_sha256"] = massive.source_info[
                "partitions"
            ][split]["ordered_fields_sha256"]
        panels[split] = panel
    return {
        "schema": "anno.norwegian-nuner-places/v1",
        "cohort": source.COHORT,
        "source": pin,
        "backend": {
            "requested": MODEL,
            "observed": MODEL,
            "version": version,
            "executable_sha256": binary_hash,
            "checkpoint": CHECKPOINT,
            "checkpoint_sha256": FILES,
            "prompts": ["person", "organization", "location"],
            "threshold": 0.5,
            "input": "Original supplied text and case",
        },
        "place_labels": sorted(source.place_labels),
        "person_labels": sorted(source.person_labels),
        "scoring": "Charge every LOC and PER using the supplied Unicode extents. Partial means any overlapping reference at different boundaries. Unmarked means no overlapping reference. All output labels count toward workload. Count each recovered source entity once per predicted type.",
        "splits": panels,
    }


def checkpoint(directory, fetch):
    """Verify the shared checkpoint pins, streaming new members to temporary files."""
    repo, revision = CHECKPOINT.split("@")
    for name, digest in FILES.items():
        path = directory / name
        if path.is_file():
            if path.stat().st_size != SIZES[name] or file_sha(path) != digest:
                raise ValueError(f"Unexpected pinned NuNER member {name}")
            continue
        if not fetch:
            raise FileNotFoundError(f"Missing {name} in the local NuNER checkpoint")
        directory.mkdir(parents=True, exist_ok=True)
        request = Request(
            f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
            headers={"User-Agent": "Anno Norwegian NuNER replay"},
        )
        with TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / name
            size, actual = 0, sha256()
            with urlopen(request, timeout=120) as response, staged.open("wb") as out:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    size += len(chunk)
                    if size > SIZES[name]:
                        raise ValueError(f"NuNER {name} exceeds its pinned size")
                    actual.update(chunk)
                    out.write(chunk)
            if size != SIZES[name] or actual.hexdigest() != digest:
                raise ValueError(f"NuNER {name} differs from its pinned size or digest")
            staged.replace(path)


def verify_receipt(result, expected):
    """Build metadata can vary. Check every selected split, including all ordered hashes."""
    for key in (
        "schema",
        "cohort",
        "source",
        "place_labels",
        "person_labels",
        "scoring",
    ):
        if result[key] != expected[key]:
            raise ValueError(f"NuNER receipt disagrees on {key}")
    for key in (
        "requested",
        "observed",
        "checkpoint",
        "checkpoint_sha256",
        "prompts",
        "threshold",
        "input",
    ):
        if result["backend"][key] != expected["backend"][key]:
            raise ValueError(f"NuNER receipt disagrees on {key}")
    for split, panel in result["splits"].items():
        if panel != expected["splits"].get(split):
            raise ValueError(f"NuNER {split} counts or ordered fingerprints differ")


def write_atomic(path, chunks, private=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / "result"
        with staged.open("wb") as output:
            if private:
                staged.chmod(0o600)
            for chunk in chunks:
                output.write(chunk)
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--anno", required=True, type=Path, help="ONNX-enabled Anno CLI"
    )
    parser.add_argument(
        "--checkpoint", required=True, type=Path, help="Local NuNER weight directory"
    )
    parser.add_argument(
        "--cache",
        required=True,
        type=Path,
        help="Directory containing the local publisher caches",
    )
    parser.add_argument("--source", choices=SOURCES, default="massive")
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "external"),
        action="append",
        help="Repeat for more complete partitions. Defaults to MASSIVE validation or the external clinical file.",
    )
    parser.add_argument(
        "--fetch-checkpoint",
        action="store_true",
        help="Download missing verified members from the pinned public Hub revision",
    )
    parser.add_argument(
        "--fetch-source",
        action="store_true",
        help="Download missing verified publisher files for the selected source",
    )
    parser.add_argument(
        "--expected",
        type=Path,
        help="Verify the selected splits against a previously recorded aggregate",
    )
    parser.add_argument(
        "--private-predictions",
        type=Path,
        help="Optional LOCAL JSONL containing predicted source excerpts, for paired analysis",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Aggregate JSON suitable for the figure workflow",
    )
    args = parser.parse_args()
    source = SOURCES[args.source]
    valid = (
        {"train", "validation", "test"} if args.source == "massive" else {"external"}
    )
    selected = set(
        args.split or ["validation" if args.source == "massive" else "external"]
    )
    if not selected <= valid:
        parser.error(f"{args.source} splits are {', '.join(sorted(valid))}")
    if (
        args.private_predictions
        and args.private_predictions.resolve() == args.output.resolve()
    ):
        parser.error("--private-predictions and --output must use different files")
    checkpoint(args.checkpoint, args.fetch_checkpoint)
    if args.fetch_source:
        source.fetch(args.cache)
    rows = [row for row in source.load(args.cache) if row.split in selected]
    binary = args.anno.resolve()
    version = subprocess.check_output([binary, "--version"], text=True).strip()
    with TemporaryDirectory() as temporary:
        # Expose only the verified graph, tokenizer and metadata to model selection.
        ckpt = Path(temporary) / "nuner"
        ckpt.mkdir()
        for name in FILES:
            (ckpt / name).symlink_to((args.checkpoint / name).resolve())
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
        predictions = predict(
            binary, MODEL, [(r.identity, r.text, r.spans) for r in rows], env
        )
    result = measure(rows, predictions, file_sha(binary), version, args.source)
    if args.expected:
        verify_receipt(result, json.loads(args.expected.read_bytes()))
    if args.private_predictions:
        write_atomic(
            args.private_predictions,
            (canonical(r) + b"\n" for r in predictions),
            private=True,
        )
    write_atomic(
        args.output,
        [
            (
                json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            ).encode()
        ],
    )


if __name__ == "__main__":
    main()
