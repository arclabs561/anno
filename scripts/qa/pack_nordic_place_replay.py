"""Build an owner-private offline Nordic replay from the measured source and native streams."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import nordic_place_confidence as confidence
import nordic_place_sources as sources
from english_ner_source_replay import EVAL
from nordic_place_streams import stream_receipt

README = """# Nordic place-review replay

This personal research archive contains three original MASSIVE 1.1 locale files, their
four release notices and nine complete prediction streams. Every locale has 16,521
utterances in publisher order across train, validation and test. The three files
translate the same prompt IDs. Amazon released MASSIVE under CC BY 4.0. Read its
original LICENSE, NOTICE.md and CITATION.md under sources/massive/.

The adjacent native receipts record the producer for each original prediction stream.
The three Norwegian streams reuse the earlier published model run. The checkpoint
and executables can be fetched or built separately from the pins in the repository.

Extract into an owner-private directory. From its root, run `sha256sum -c SHA256SUMS`.
Use this directory's sources/ and streams/ with the offline replay commands at
https://github.com/arclabs561/anno/blob/main/docs/eval/nordic-place-review.md
"""


def payloads(cache, predictions, study, reference):
    for spec in [*sources.MEMBERS.values(), *sources.NOTICES]:
        data = (cache / "massive" / spec["path"]).read_bytes()
        sources.massive.verify(data, spec, spec["path"])
        yield "sources/massive/" + spec["path"], data

    for key, (locale, split) in confidence.SHARDS.items():
        panel = study["panels"][key]
        stem = f"nuner-{key}"
        path = predictions / f"{stem}.jsonl"
        producer = panel["producer"]
        rows = sources.load_split(cache, locale, split)
        receipt = stream_receipt(
            rows,
            path,
            locale,
            split,
            producer["executable_sha256"],
            producer["version"],
        )
        # Norwegian rows originally shipped with the previous study's aggregate
        # receipt. Rebind those archived rows using their documented producer.
        original = predictions / f"{stem}.receipt.json"
        if (original.exists() or locale != "nb-NO") and json.loads(
            original.read_bytes()
        ) != receipt:
            raise ValueError(f"The original native receipt disagrees for {key}")
        anchor = reference["splits"][key]
        proof = confidence.verify_stream(path, anchor, key, strict_bitwise=True)
        confidence.validate_proof(proof, anchor, panel, panel, key)
        if receipt["ordered_gold_sha256"] != panel["ordered_gold_sha256"]:
            raise ValueError(
                f"Publisher annotations differ from the scored {key} panel"
            )
        data = path.read_bytes()
        if sha256(data).hexdigest() != receipt["predictions_file_sha256"]:
            raise ValueError(f"The native stream changed while packing {key}")
        yield f"streams/{stem}.jsonl", data
        yield (
            f"streams/{stem}.receipt.json",
            (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode(),
        )


def write_member(archive, name, data):
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100600 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def pack(cache, streams, output):
    study_path = EVAL / "nordic-place-review.json"
    anchor_path = EVAL / "nordic-place-confidence.json"
    protected = {study_path, anchor_path}
    for member in (*sources.MEMBERS.values(), *sources.NOTICES):
        protected.add(cache / "massive" / member["path"])
    for shard in confidence.SHARDS:
        protected.update(
            streams / f"nuner-{shard}.{ext}" for ext in ("jsonl", "receipt.json")
        )
    if output.resolve() in {path.resolve() for path in protected}:
        raise ValueError(
            "Choose a ZIP destination separate from the sources, predictions and measurements"
        )
    study = json.loads(study_path.read_bytes())
    reference = confidence.read_reference(anchor_path)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "replay.zip"
        hashes = []
        with ZipFile(staged, "w") as archive:
            for name, data in payloads(cache, streams, study, reference):
                hashes.append(f"{sha256(data).hexdigest()}  {name}\n")
                write_member(archive, name, data)
            readme = README.encode()
            hashes.append(f"{sha256(readme).hexdigest()}  README.md\n")
            write_member(archive, "README.md", readme)
            write_member(archive, "SHA256SUMS", "".join(hashes).encode())
        with ZipFile(staged) as archive:
            if archive.testzip() is not None:
                raise ValueError("Offline replay failed its ZIP checksums")
        staged.chmod(0o600)
        staged.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Verified MASSIVE sources directory"
    )
    parser.add_argument(
        "--streams", type=Path, required=True, help="Private native prediction streams"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Private ZIP destination"
    )
    args = parser.parse_args()
    pack(args.cache, args.streams, args.output)


if __name__ == "__main__":
    main()
