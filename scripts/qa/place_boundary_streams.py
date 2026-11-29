"""Bind stock NuNER review streams to complete, checksum-pinned query corpora."""

import argparse
import json
import os
import subprocess
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from english_ner_source_replay import canonical, sha
from nordic_place_streams import _backend, _validated, predict_checkpoint
from norwegian_nuner_places import FILES, checkpoint, file_sha, write_atomic
from norwegian_place_review_budget import _update

SCHEMA = "anno.place-boundary-nuner-stream/v1"


def _verified_bytes(data, scope):
    if len(data) != scope["bytes"] or sha(data) != scope["sha256"]:
        raise ValueError(
            f"Different publisher bytes for {scope['dataset']} {scope['split']}"
        )
    return data


def read_pinned(path, scope):
    with Path(path).open("rb") as source:
        return _verified_bytes(source.read(scope["bytes"] + 1), scope)


def fetch(path, scope):
    """Download the registered bytes into the caller's private source directory."""
    path = Path(path)
    if path.exists():
        read_pinned(path, scope)
        return
    request = Request(
        scope["url"], headers={"User-Agent": "Anno location-boundary replay"}
    )
    with urlopen(request, timeout=120) as response:
        data = _verified_bytes(response.read(scope["bytes"] + 1), scope)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_atomic(path, [data], private=True)


def _inspect(rows, scope, raw, binary_sha, version):
    backend = _backend(binary_sha, version)
    backend["input"] = scope["reconstruction"]
    labels = Counter()
    ids, source, gold, output, confidence = (sha256() for _ in range(5))
    records = []
    row_ids = set()
    for row, line in zip(rows, raw.splitlines(), strict=True):
        if row.identity in row_ids or row.split != scope["split"]:
            raise ValueError("Duplicate publisher row or wrong split in native stream")
        row_ids.add(row.identity)
        record = json.loads(line)
        spans, scores = _validated(row, record)
        if any(label not in {"PER", "ORG", "LOC"} for _, _, label in spans):
            raise ValueError("Unexpected type from the three stock NuNER prompts")
        if any(
            entity["confidence"] < backend["threshold"] for entity in record["entities"]
        ):
            raise ValueError(
                "NuNER prediction falls below the published stock threshold"
            )
        labels.update(label for _, _, label in spans)
        ids.update(canonical(row.identity) + b"\n")
        _update(source, row.identity, sha(row.text.encode()))
        _update(gold, row.identity, row.spans)
        _update(output, row.identity, spans)
        _update(confidence, row.identity, scores)
        records.append(record)
    if len(records) != scope["rows"]:
        raise ValueError(
            "Native stream requires every row in the pinned publisher split"
        )
    return tuple(records), {
        "schema": SCHEMA,
        "source": scope,
        "rows": len(records),
        "backend": backend,
        "outputs_by_type": dict(sorted(labels.items())),
        "predictions_file_sha256": sha(raw),
        "ordered_ids_sha256": ids.hexdigest(),
        "ordered_source_sha256": source.hexdigest(),
        "ordered_gold_sha256": gold.hexdigest(),
        "ordered_output_sha256": output.hexdigest(),
        "ordered_confidence_sha256": confidence.hexdigest(),
    }


@contextmanager
def _lock_parents(paths, *, exclusive):
    # Both the producer and reader take the same locks in the same order.
    if not exclusive and os.name == "nt":
        # Read-only replays can always verify an exported pair by digest.
        yield
        return
    import fcntl

    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    with ExitStack() as cleanup:
        for directory in sorted({p.resolve().parent for p in paths}):
            fd = os.open(directory, os.O_RDONLY)
            cleanup.callback(os.close, fd)
            fcntl.flock(fd, mode)
        yield


def verify(rows, scope, predictions_path, receipt_path):
    """Recompute every fingerprint from the verified source and private JSONL."""
    rows = tuple(rows)
    predictions_path, receipt_path = Path(predictions_path), Path(receipt_path)
    with _lock_parents([predictions_path, receipt_path], exclusive=False):
        raw = predictions_path.read_bytes()
        expected = json.loads(receipt_path.read_bytes())
    producer = expected["backend"]
    records, actual = _inspect(
        rows, scope, raw, producer["executable_sha256"], producer["version"]
    )
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError(
            "Receipt differs from the pinned source, backend or native predictions"
        )
    return rows, records, actual


def produce(
    rows, scope, source_path, anno, checkpoint_dir, predictions_path, receipt_path
):
    """Run stock NuNER on clean text only and publish the fully validated private pair."""
    rows = tuple(rows)
    anno, checkpoint_dir = Path(anno).resolve(), Path(checkpoint_dir).resolve()
    predictions_path, receipt_path = (
        Path(predictions_path).resolve(),
        Path(receipt_path).resolve(),
    )
    outputs = (predictions_path, receipt_path)
    if any(path.exists() and not path.is_file() for path in outputs):
        raise ValueError("Native outputs require regular file destinations")
    destinations = {path.resolve() for path in outputs}
    protected = {
        Path(source_path).resolve(),
        anno,
        *((checkpoint_dir / f).resolve() for f in FILES),
    }
    if len(destinations) != 2 or protected & destinations:
        raise ValueError(
            "Native outputs must have distinct paths separate from source and checkpoint"
        )
    read_pinned(source_path, scope)
    checkpoint(checkpoint_dir, fetch=False)
    binary_sha = file_sha(anno)
    version = subprocess.check_output([anno, "--version"], text=True).strip()
    predictions = predict_checkpoint(checkpoint_dir, rows, anno)
    raw = b"".join(canonical(record) + b"\n" for record in predictions)
    _, receipt = _inspect(rows, scope, raw, binary_sha, version)
    for output in outputs:
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=predictions_path.parent) as stream_work,
        TemporaryDirectory(dir=receipt_path.parent) as receipt_work,
    ):
        stream, report = Path(stream_work) / "stream", Path(receipt_work) / "receipt"
        stream.write_bytes(raw)
        report.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        stream.chmod(0o600)
        report.chmod(0o600)
        with _lock_parents(outputs, exclusive=True):
            previous = Path(stream_work) / "previous"
            if predictions_path.exists():
                os.link(predictions_path, previous)
            stream.replace(predictions_path)
            try:
                report.replace(receipt_path)
            except OSError:
                if previous.exists():
                    previous.replace(predictions_path)
                else:
                    predictions_path.unlink()
                raise
    return receipt


def replay_cli(description, scopes, load_split, argv=None):
    parser = argparse.ArgumentParser(description=description)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "predict", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--split", choices=scopes, default="test")
        command.add_argument(
            "--source", type=Path, required=True, help="Private publisher file"
        )
        if name != "fetch":
            command.add_argument(
                "--predictions", type=Path, required=True, help="Private native JSONL"
            )
            command.add_argument(
                "--receipt", type=Path, required=True, help="Aggregate stream receipt"
            )
        if name == "predict":
            command.add_argument("--anno", type=Path, required=True)
            command.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    scope = scopes[args.split]
    if args.command == "fetch":
        fetch(args.source, scope)
        return
    rows = load_split(args.source, args.split)
    if args.command == "predict":
        receipt = produce(
            rows,
            scope,
            args.source,
            args.anno,
            args.checkpoint,
            args.predictions,
            args.receipt,
        )
    else:
        _, _, receipt = verify(rows, scope, args.predictions, args.receipt)
    print(
        f"{scope['dataset']} {scope['split']}: {receipt['rows']} verified records, SHA-256 {receipt['predictions_file_sha256']}"
    )
