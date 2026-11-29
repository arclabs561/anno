"""Compare six production NER backends on fixed fine-grained and ordinary NER panels."""

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from ner_language_length import MULTINERD_HASHES, MULTINERD_REVISION, SAUERKRAUT
from nuner_fallback_routing import (
    BERT_CHECKPOINT,
    BERT_FILES,
    CHECKPOINT,
    FILES,
    file_sha,
)

CROSS_REV = "2e7ba2a7798c961e3f29fbc51252c5a8d40224bf"
CROSS = f"https://raw.githubusercontent.com/zliucr/CrossNER/{CROSS_REV}/ner_data"
MULTI = f"https://huggingface.co/datasets/Babelscape/multinerd/resolve/{MULTINERD_REVISION}/test"
SOURCES = {
    "music": (
        f"{CROSS}/music/test.txt",
        "c66e345f959ac65593f76c6b1bd8c6d75f2a6f0bc197389b2e6700d101fd094c",
    ),
    "politics": (
        f"{CROSS}/politics/test.txt",
        "05cadc5e129d394f7f92b4a052cf4b6ea4c60878d32a833e500cf046c297455f",
    ),
    "en": (f"{MULTI}/test_en.jsonl", MULTINERD_HASHES["test_en"]),
    "ru": (f"{MULTI}/test_ru.jsonl", MULTINERD_HASHES["test_ru"]),
    "news": (
        f"{CROSS}/conll2003/test.txt",
        "18d9d738defc506ebc5d6748cb580245327ef5c4357b026d7d9ba7c6e55fe841",
    ),
}
# CrossNER inventories come from the training files. MultiNERD lists its numerical tag IDs in its card.
MULTI_LABELS = (
    "person",
    "organization",
    "location",
    "animal",
    "biological entity",
    "celestial body",
    "disease",
    "event",
    "food",
    "instrument",
    "media",
    "mythological entity",
    "plant",
    "time",
    "vehicle",
)
LABELS = {
    "music": (
        "album",
        "award",
        "band",
        "country",
        "event",
        "location",
        "miscellaneous",
        "musical artist",
        "musical instrument",
        "music genre",
        "organization",
        "person",
        "song",
    ),
    "politics": (
        "country",
        "election",
        "event",
        "location",
        "miscellaneous",
        "organization",
        "person",
        "political party",
        "politician",
    ),
    "en": MULTI_LABELS,
    "ru": MULTI_LABELS,
    "news": ("person", "organization", "location"),
}
PROMPT = {
    "musicalartist": "musical artist",
    "musicalinstrument": "musical instrument",
    "musicgenre": "music genre",
    "politicalparty": "political party",
    "organisation": "organization",
    "org": "organization",
    "per": "person",
    "loc": "location",
    "misc": "miscellaneous",
}
CUSTOM = ("otter-cross", "glinerel-72m", "otter-bi", "gliner")
ORDINARY = ("stacked", "bert-onnx")
ROOT = Path(__file__).resolve().parents[2]


def source_cases(cell, directory, fetch):
    url, expected = SOURCES[cell]
    path = (
        directory / url.rsplit("/", 1)[-1]
        if cell in ("en", "ru")
        else directory / f"{cell}.txt"
    )
    if fetch and not path.exists():
        with urlopen(url, timeout=120) as source:
            raw = source.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Source digest differs for {cell}")
        path.write_bytes(raw)
    if file_sha(path) != expected:
        raise ValueError(f"Source digest differs for {cell}")
    data = path.read_text(encoding="utf-8")
    if cell in ("en", "ru"):
        for line in data.splitlines():
            row = json.loads(line)
            tags = [
                "O"
                if v == 0
                else ("B-" if v % 2 else "I-") + MULTI_LABELS[(v - 1) // 2]
                for v in row["ner_tags"]
            ]
            yield list(zip(row["tokens"], tags, strict=True))
    else:
        for block in data.strip().split("\n\n"):
            if block.strip():
                yield [line.split("\t") for line in block.strip().splitlines()]


def enrolled(cell, directory, fetch):
    seen = {}
    for index, tokens in enumerate(source_cases(cell, directory, fetch)):
        text = " ".join(word for word, tag in tokens)
        seen.setdefault(text, (index, tokens))
    # Rank source text independently of the gold tags, length or number of entities.
    key = lambda text: hashlib.sha256(
        f"anno-ner-defaults-v1/{cell}\0{text}".encode()
    ).digest()
    items = []
    for text in sorted(seen, key=key)[: 128 if cell == "news" else 20]:
        index, tokens = seen[text]
        prev, pos, spans = None, 0, []
        for word, tag in tokens:
            end = pos + len(word)
            if tag == "O":
                prev = None
            else:
                boundary, raw_label = tag.split("-", 1)
                label = PROMPT.get(raw_label, raw_label)
                if boundary == "B":
                    spans.append([pos, end, label])
                elif boundary == "I" and prev == label:
                    spans[-1][1] = end
                else:
                    raise ValueError(
                        f"Unexpected BIO sequence in {cell} record {index}"
                    )
                prev = label
            pos = end + 1
        gold = {tuple(s) for s in spans if cell != "news" or s[2] in LABELS[cell]}
        if any(label not in LABELS[cell] for _, _, label in gold):
            raise ValueError("Gold label absent from fixed schema")
        items.append((cell, index, text, gold))
    return items


def metric(rows):
    tp, fp, fn = map(sum, zip(*rows))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def paired_interval(a, b):
    # Preserve corpus composition and pair each draw by document on both arms.
    rng = random.Random(20261128)
    diffs = []
    for _ in range(2000):
        left, right = [], []
        for cell in a:
            for index in rng.choices(range(len(a[cell])), k=len(a[cell])):
                left.append(a[cell][index])
                right.append(b[cell][index])
        diffs.append(metric(left)["f1"] - metric(right)["f1"])
    diffs.sort()
    return [round(diffs[49], 5), round(diffs[1949], 5)]


def pinned_cache(directory, checkpoint, files, source):
    model, revision = checkpoint.split("@")
    model_root = directory / "hub" / ("models--" + model.replace("/", "--"))
    snapshot = model_root / "snapshots" / revision
    if snapshot.exists():
        return
    snapshot.mkdir(parents=True)
    for name, expected in files.items():
        path = (source / name).resolve(strict=True)
        if file_sha(path) != expected:
            raise ValueError(f"Unexpected checkpoint file {path}")
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).symlink_to(path)
    (model_root / "refs").mkdir()
    (model_root / "refs/main").write_text(revision)


def measure(binary, arm, cases, env):
    import psutil

    before = time.perf_counter()
    proc = subprocess.Popen(
        [binary, arm],
        env=env,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=1,
    )
    root = psutil.Process(proc.pid)
    peak = [0]
    done = threading.Event()

    def monitor():
        while not done.is_set():
            try:
                processes = [root, *root.children(recursive=True)]
                rss = sum(p.memory_info().rss for p in processes if p.is_running())
                peak[0] = max(peak[0], rss)
            except psutil.NoSuchProcess:
                pass
            done.wait(0.02)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()

    def request(text, labels):
        start = time.perf_counter()
        proc.stdin.write(json.dumps({"text": text, "labels": list(labels)}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise ValueError(f"Backend {arm} exited during inference")
        return json.loads(line), 1000 * (time.perf_counter() - start)

    rows, schedule, timings = {}, Counter(), {}
    fine_grained = []
    outside_schema = Counter()
    try:
        ready_line = proc.stdout.readline()
        if not ready_line:
            raise ValueError(f"Backend {arm} failed to initialize")
        header = json.loads(ready_line)
        ready = time.perf_counter() - before
        # ORT can set its own affinity when NuNER constructs its session.
        # Restore the caller's mask on the loaded worker's existing threads.
        if hasattr(os, "sched_setaffinity"):
            allowed = os.sched_getaffinity(0)
            for child in [root, *root.children(recursive=True)]:
                for thread in child.threads():
                    try:
                        os.sched_setaffinity(thread.id, allowed)
                    except ProcessLookupError:
                        pass
        if arm == "stacked" and header["layers"] != [
            "bert-onnx",
            "nuner",
            "regex",
            "heuristic",
        ]:
            raise ValueError(f"Incomplete default stack: {header['layers']}")
        first_cell = next(iter(cases))
        _, first = request(
            "Ada saw Berlin.", LABELS[first_cell] if arm in CUSTOM else ()
        )
        for cell, records in cases.items():
            rows[cell], timings[cell] = [], []
            for _, _, text, gold in records:
                reply, elapsed = request(text, LABELS[cell] if arm in CUSTOM else ())
                timings[cell].append(elapsed)
                predicted = set()
                for start, end, name, surface in reply["spans"]:
                    if (
                        not (0 <= start < end <= len(text))
                        or text[start:end] != surface
                    ):
                        raise ValueError(f"{arm} returned an invalid character range")
                    label = PROMPT.get(name.lower(), name.lower())
                    if arm in CUSTOM or label in LABELS[cell]:
                        predicted.add((start, end, label))
                    if arm in CUSTOM and label not in LABELS[cell]:
                        outside_schema[label] += 1
                sets = (gold & predicted, predicted - gold, gold - predicted)
                rows[cell].append(tuple(len(spans) for spans in sets))
                if arm in CUSTOM:
                    fine_grained.append(
                        tuple(
                            sum(label not in LABELS["news"] for _, _, label in spans)
                            for spans in sets
                        )
                    )
                schedule.update(
                    f"{layer}:{state}" for layer, state in reply["outcomes"]
                )
    finally:
        proc.stdin.close()
        status = proc.wait()
        done.set()
        watcher.join()
    if status:
        raise ValueError(f"Backend {arm} exited {status}")
    ms = [v for vs in timings.values() for v in vs]
    performance = {
        "cold_ready_s": round(ready, 3),
        "cold_first_result_s": round(ready + first / 1000, 3),
        "warm_median_ms": round(statistics.median(ms), 2),
        "warm_p95_ms": round(sorted(ms)[(95 * len(ms) + 99) // 100 - 1], 2),
        "peak_tree_rss_mib": round(peak[0] / 1024**2, 1),
    }
    return {
        "layers": header["layers"],
        "prompt_threshold": round(header["threshold"], 3)
        if header["threshold"] is not None
        else None,
        "layer_outcomes": dict(schedule),
        **(
            {"out_of_schema_predictions": dict(outside_schema)} if arm in CUSTOM else {}
        ),
        "performance": performance,
        "cells": {cell: metric(v) for cell, v in rows.items()},
        "overall": metric([r for v in rows.values() for r in v]),
        **(
            {"outside_person_organization_location": metric(fine_grained)}
            if fine_grained
            else {}
        ),
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "data", "gliner-dir", "bert-dir", "nuner-dir", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch pinned missing datasets into --data"
    )
    parser.add_argument(
        "--arms", nargs="+", choices=CUSTOM + ORDINARY, default=CUSTOM + ORDINARY
    )
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    docs = {cell: enrolled(cell, args.data, args.fetch) for cell in SOURCES}
    otter = json.loads(
        (ROOT / "crates/anno/src/backends/otter/models.json").read_bytes()
    )
    checkpoints = {
        f"otter-{k}": f"{v['repo']}@{v['revision']}" for k, v in otter.items()
    }
    checkpoints.update(
        {
            "glinerel-72m": "VAGOsolutions/SauerkrautLM-GLiNEREL-72m@34c024bb2ea85326526f6c5d150b9afe8bbe4808",
            "gliner": "onnx-community/gliner_small-v2.1@8142fb00740ccea973e64b1272949ff48653df5e",
            "bert-onnx": BERT_CHECKPOINT,
            "nuner": CHECKPOINT,
        }
    )
    report = {
        "checkpoints": checkpoints,
        "enrollment": {},
        "arms": {},
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "paired_f1_difference_95pct": {},
    }
    for cell, records in docs.items():
        fingerprint = hashlib.sha256(
            "\n".join(text for _, _, text, _ in records).encode()
        ).hexdigest()
        report["enrollment"][cell] = {
            "documents": len(records),
            "gold": sum(len(g) for _, _, _, g in records),
            "ordered_text_sha256": fingerprint,
            "source_sha256": SOURCES[cell][1],
        }
    env = {
        **os.environ,
        "ANNO_NO_DOWNLOADS": "1",
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "RAYON_NUM_THREADS": "1",
    }
    with tempfile.TemporaryDirectory(prefix="anno-ner-panel-") as work:
        cache = Path(work)
        raw = {}
        for arm in args.arms:
            run_env = env.copy()
            if arm in ORDINARY:
                # Isolate and construct exactly the same local default graph inventory for both.
                pinned_cache(cache, BERT_CHECKPOINT, BERT_FILES, args.bert_dir)
                pinned_cache(cache, CHECKPOINT, FILES, args.nuner_dir)
            if arm == "gliner":
                pinned_cache(
                    cache,
                    checkpoints["gliner"],
                    {
                        "onnx/model.onnx": "874bc905cf3537a3bca91a55c3d99c78dbc571ebc2d8e209eb0aadd63e9d3948",
                        "tokenizer.json": "677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3",
                        "gliner_config.json": "8e8b59de124a256a3f3de67879d0da686fe3f73ecc05093506ba525e451b920d",
                    },
                    args.gliner_dir,
                )
            if arm in ORDINARY or arm == "gliner":
                run_env["HF_HOME"] = str(cache)
                run_env["HF_HUB_CACHE"] = str(cache / "hub")
            elif arm == "glinerel-72m":
                for name, digest in SAUERKRAUT.items():
                    if file_sha(Path(env["ANNO_GLINEREL_MODEL_DIR"]) / name) != digest:
                        raise ValueError(f"Unexpected GLiNEREL file {name}")
            cases = {
                cell: rows
                for cell, rows in docs.items()
                if (cell == "news") == (arm in ORDINARY)
            }
            result, raw[arm] = measure(args.binary, arm, cases, run_env)
            report["arms"][arm] = result
            print(arm, result["overall"], flush=True)
            for baseline in ("otter-cross", "stacked"):
                if (
                    baseline in raw
                    and baseline != arm
                    and raw[baseline].keys() == raw[arm].keys()
                ):
                    report["paired_f1_difference_95pct"][f"{baseline} minus {arm}"] = (
                        paired_interval(raw[baseline], raw[arm])
                    )
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
