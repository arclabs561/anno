"""Prepare a pinned, dedicated HF_HOME and optionally replay an installed CPU Candle wheel."""
import argparse
import json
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


def replay(home, case):
    os.environ.update({
        "HF_HOME": str(home), "HF_HUB_CACHE": str(home / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(home / "hub"), "HF_HUB_OFFLINE": "1",
        "ANNO_NO_DOWNLOADS": "1", "TOKENIZERS_PARALLELISM": "false",
    })
    import anno_py

    if not anno_py.__candle_enabled__ or anno_py.__onnx_enabled__:
        raise RuntimeError("Expected the standard CPU Candle wheel without ONNX Runtime")
    text = case["text"]
    for name, extract in (("Extractor()", anno_py.Extractor().extract),
                          ("extract()", anno_py.extract)):
        result = [[e.text, e.label, e.start, e.end] for e in extract(text)]
        if result != case["entities"] or any(text[start:end] != surface for surface, _, start, end in result):
            raise ValueError(f"Unexpected {name} typed Unicode spans: {result!r}")
    return result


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
        result = replay(home, spec["case"])
        print(json.dumps({"repo": spec["repo"], "revision": spec["revision"], "entities": result}))


if __name__ == "__main__":
    main()
