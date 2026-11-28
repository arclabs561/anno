"""Prepare and validate the pinned CPU WikiBELA lookup on a Linux runner."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

RELEASE = "sntcristian/WikiBELA"
REV = "82b71b08c596b821e4a44c29a23d1c5fecd8165c"
FILES = {
    "faiss.index": (19765027245, "17e71167c992ec4ecc6e7747b6d78a3efa3d32d2a89856b2fc0b465cbc3e4575"),
    "index.txt": (158216234, "65403dd2c236629cba026156acc8fb31c1907525824d512a90679d16ea1fe124"),
    "knowledge_base.sqlite": (3159400448, "af09701a1f4c7b78c92a87b2c55747cf4c097dbde4bbd15f351a2a6a8f043068"),
    "model_wiki.ckpt": (2243434498, "b13ec79092a6a60db30e3e366aa1e0dc55ecc85a02ab4427ef4d163847a7dd26"),
}
XLM_FILES = {
    "config.json": (616, "ec7c3a99c58a38ebb702a2297f1c4586944e841b5eb29d201ff87e0f9c9abe0e"),
    "model.safetensors": (2244817354, "2dfa19f172412917cab174da04b46e2134811b723666965fd0aabd97caa6e23b"),
    "sentencepiece.bpe.model": (5069051, "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"),
    "tokenizer.json": (9096718, "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c"),
    "tokenizer_config.json": (25, "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce"),
}
XLM_REV = "c23d21b0620b635a76227c604d44e43a9f0ee389"
GIB = 1024 ** 3


def budget(work):
    # --bounded-index maps the verified vector file read-only, so its pages
    # can be reclaimed while the encoder and the Python title catalogue remain
    # resident. 12 GiB is a provisioning allowance, not a measured peak.
    info = {line.split(":")[0]: int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines() if line.endswith("kB")}
    ram, swap = info["MemAvailable"], info["SwapFree"]
    cg = Path("/sys/fs/cgroup")
    for label, limit, current in [("ram", "memory.max", "memory.current"),
                                  ("swap", "memory.swap.max", "memory.swap.current")]:
        cf = cg / limit
        if cf.is_file() and cf.read_text().strip() != "max":
            cap = int(cf.read_text()) - int((cg / current).read_text())
            if label == "ram":
                # File cache is reclaimable. MemAvailable already accounts for it.
                cached = int(re.search(r"^inactive_file (\d+)$", (cg / "memory.stat").read_text(), re.M)[1])
                ram = min(ram, max(0, cap + cached))
            else:
                swap = min(swap, max(0, cap))
    missing_swap = math.ceil(max(0, 12 * GIB - ram - swap) / GIB)
    disk = shutil.disk_usage(work).free
    required = sum(size for size, _ in [*FILES.values(), *XLM_FILES.values()]) + 2 * GIB
    print(f"Available RAM {ram:,} bytes, swap {swap:,} bytes, disk {disk:,} bytes. "
          f"Need {required:,} bytes free for models and working space plus {missing_swap} GiB new swap.",
          file=sys.stderr)
    if disk < required + missing_swap * GIB:
        raise SystemExit("insufficient disk for this full release and its RAM shortfall")
    return missing_swap


def progress(message):
    print(message, file=sys.stderr, flush=True)


def transfer(url, partial, size):
    # Allow a slow runner about 8 MiB/s for the whole asset, plus startup time.
    # Each fresh curl resumes the current local length after a transient failure.
    deadline = time.monotonic() + 180 + size / (8 * 1024**2)
    for attempt in range(1, 5):
        received = partial.stat().st_size if partial.exists() else 0
        if received == size:
            return
        if received > size:
            raise ValueError(f"oversized partial transfer for {partial.name}")
        remaining = math.ceil(deadline - time.monotonic())
        if remaining <= 0:
            break
        progress(f"Fetching {partial.stem}: attempt {attempt}/4, {received:,}/{size:,} bytes")
        command = ["curl", "-fLsS", "--connect-timeout", "30", "--speed-limit", "65536",
                   "--speed-time", "90", "--max-time", str(remaining), "-C", "-",
                   "-o", str(partial), url]
        with subprocess.Popen(command) as process:
            while True:
                try:
                    status = process.wait(timeout=60)
                    break
                except subprocess.TimeoutExpired:
                    received = partial.stat().st_size if partial.exists() else 0
                    progress(f"Fetching {partial.stem}: {received:,}/{size:,} bytes")
        received = partial.stat().st_size if partial.exists() else 0
        if status == 0 and received == size:
            return
        progress(f"Transfer stopped for {partial.stem}: curl exit {status}, {received:,}/{size:,} bytes")
        if status == 33 and received:
            # The server rejected the requested range. Make the next request from byte zero.
            partial.unlink()
        if attempt < 4:
            time.sleep(min(2 ** (attempt - 1), max(0, deadline - time.monotonic())))
    raise RuntimeError(f"Transfer did not finish within the attempt/time limits: {partial.stem}")


def download(root, repo, revision, files):
    root.mkdir(exist_ok=True)
    for name, (size, expected) in files.items():
        started = time.monotonic()
        path = root / name
        payload = path if path.exists() else root / (name + ".partial")
        if payload != path:
            transfer(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", payload, size)
        progress(f"Verifying {repo}/{name}: {size:,} bytes")
        try:
            check_file(payload, size, expected)
        except ValueError:
            if payload != path:
                payload.unlink(missing_ok=True)
            raise
        if payload != path:
            payload.rename(path)
        progress(f"Verified {repo}/{name} in {time.monotonic() - started:.1f}s")


def check_file(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError(f"wrong size for {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 << 20), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != expected:
        raise ValueError(f"checksum mismatch for {path}")


def prepare_lookup(work):
    download(work / "wikibela", RELEASE, REV, FILES)
    download(work / "xlm-roberta-large", "FacebookAI/xlm-roberta-large", XLM_REV, XLM_FILES)


def run_lookup(work, anno):
    model = work / "wikibela"
    with (model / "faiss.index").open("rb") as file:
        header = file.read(45)
    if struct.unpack_from("<4sIQ", header) != (b"IxFI", 300, 16470856):
        raise ValueError("unexpected released FAISS index header")
    sourcefile = Path(__file__).resolve().with_name("source.json")
    command = [anno, "mhel", "retrieve", "--python", sys.executable, "--upstream", work / "mhel",
               "--model-dir", model, "--documents", sourcefile, "--device", "cpu", "--top-k", "5",
               "--bounded-index"]
    # The pinned upstream encoder asks for xlm-roberta-large by relative name.
    started = time.monotonic()
    progress("All pinned files verified. Starting the offline WikiBELA model load and full-index search.")
    output = subprocess.check_output(command, cwd=work, text=True)
    progress(f"Offline WikiBELA CLI returned in {time.monotonic() - started:.1f}s")
    row, = json.loads(output)
    if (row["doc_id"], row["entity_id"], row["text"], row["start"], row["end"]) != (14, "city", "Paris", 5, 10):
        raise ValueError("retriever lost source identity or character coordinates")
    candidates = row["candidates"]
    if len(candidates) != 5 or any(not re.fullmatch(r"Q[1-9][0-9]*", c["wb_id"])
                                   or not math.isfinite(c["score"]) for c in candidates):
        raise ValueError("unexpected candidate count, identifier or score")
    report = {"wiki_revision": REV, "xlm_revision": XLM_REV, "index_vectors": 16470856,
              "index_storage": "faiss-read-only-file-mapping",
              "verified_asset_bytes": sum(n for n, _ in FILES.values()), "result": row}
    (work / "receipt.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["budget", "fetch", "query", "lookup"])
    p.add_argument("work", type=Path)
    p.add_argument("--anno", default="anno")
    args = p.parse_args()
    if args.operation == "budget":
        print(budget(args.work))
    else:
        work = args.work.resolve()
        if args.operation in ("fetch", "lookup"):
            prepare_lookup(work)
        if args.operation in ("query", "lookup"):
            run_lookup(work, args.anno)
