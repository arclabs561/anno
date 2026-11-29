"""Prepare a pinned, dedicated HF_HOME and optionally replay an installed CPU Candle wheel."""
import argparse
import json
import math
import os
from pathlib import Path

from run import verify_assets


def prepare(home, spec, fetch):
    repo = home / "hub" / ("models--" + spec["repo"].replace("/", "--"))
    snapshot = repo / "snapshots" / spec["revision"]
    ref = repo / "refs" / "main"
    if ref.exists() and ref.read_text().strip() != spec["revision"]:
        raise ValueError(f"{ref} selects another revision; supply a dedicated HF_HOME")
    if snapshot.exists() and (set(os.listdir(snapshot)) - spec["files"].keys()):
        raise ValueError(f"{snapshot} contains additional unpinned files; supply a dedicated HF_HOME")
    verify_assets(snapshot, spec, fetch)
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(spec["revision"], encoding="ascii")


def replay(home, cases):
    os.environ.update({
        "HF_HOME": str(home), "HF_HUB_CACHE": str(home / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(home / "hub"), "HF_HUB_OFFLINE": "1",
        "ANNO_NO_DOWNLOADS": "1", "TOKENIZERS_PARALLELISM": "false",
    })
    import anno_py

    if not anno_py.__candle_enabled__ or anno_py.__onnx_enabled__:
        raise RuntimeError("Expected the standard CPU Candle wheel without ONNX Runtime")
    checks = []
    for name, extract in (("Extractor()", anno_py.Extractor().extract),
                          ("extract()", anno_py.extract)):
        for case in cases:
            text = case["text"]
            entities = extract(text)
            spans = [[e.text, e.label, e.start, e.end] for e in entities]
            if spans != case["entities"] or any(text[e.start:e.end] != e.text for e in entities):
                raise ValueError(f"Unexpected {name} typed Unicode spans: {spans!r}")
            scores = [e.confidence for e in entities]
            if len(scores) != len(case["confidence"]) or not all(math.isclose(score, expected, abs_tol=0.0001)
                       for score, expected in zip(scores, case["confidence"])):
                raise ValueError(f"Unexpected {name} span confidence: {scores!r}")
            checks.append({"api": name, "text": text, "entities": spans, "confidence": scores})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf_home", type=Path, help="dedicated Hugging Face cache root")
    parser.add_argument("--fetch", action="store_true", help="download missing or damaged pinned files")
    parser.add_argument("--replay", action="store_true", help="run the installed standard wheel with downloads disabled")
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    home = args.hf_home.resolve()
    prepare(home, spec, args.fetch)
    if args.replay:
        result = replay(home, spec["cases"])
        print(json.dumps({"repo": spec["repo"], "revision": spec["revision"], "checks": result}))


if __name__ == "__main__":
    main()
