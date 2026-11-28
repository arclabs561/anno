"""Compare CONTACT coverage before and after the script-adjacent mailbox rule."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

import contact_privacy as study

CJK_PANEL_SHA256 = "05be92aa3a04c4ff6466c4d0449ca657d2e1ec4cb78633886d82d820ab76cb81"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--rules-challenge", action="store_true", help="score uncached rules on the remaining CJK records")
    parser.add_argument("--before-cli", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    raw = args.data.read_bytes()
    panel = study.select_panel(raw, boundary_followup=True, remaining_cjk=args.rules_challenge)
    discovery = study.select_panel(raw)
    # These two positions had partially masked contacts on the earlier panel.
    diagnostic = [discovery[i] for i in (34, 46)]
    configs = ["fallback"]
    if args.rules_challenge:
        digest = study.sha256(json.dumps([row["text"] for row in panel]).encode())
        if digest != CJK_PANEL_SHA256:
            raise ValueError("the remaining CJK texts differ from the frozen evaluation cohort")
        diagnostic = []
    else:
        if args.model_dir is None:
            parser.error("--model-dir is required for the prepared comparison")
        study.verify_checkpoint(args.model_dir)
        configs.append("prepared")

    def check_prepared_backend(cli):
        env = dict(os.environ, ANNO_NO_DOWNLOADS="1", HF_HOME=tmp,
                   GLINER2_PII_MODEL_DIR=str(args.model_dir.resolve()))
        result = subprocess.run(
            [cli.resolve(), "extract", "--model", "gliner2-pii", "--format", "json",
             "--text", "Email example@example.org."],
            env=env, capture_output=True, text=True, encoding="utf-8", check=True, timeout=180,
        )
        if json.loads(result.stdout)["provenance"]["runtime_model"] != "GLiNER2-PII":
            raise ValueError("the named selector did not run the prepared GLiNER2-PII model")

    def replay(item):
        index, row, check_all = item
        text = row["text"]
        gold = study.reference_spans(row)
        scores, timings, pairs = {}, {}, {}
        for config in configs:
            weights = args.model_dir.resolve() if config == "prepared" else Path(tmp) / "absent"
            env = dict(os.environ, ANNO_NO_DOWNLOADS="1", HF_HOME=tmp, GLINER2_PII_MODEL_DIR=str(weights))
            masks = {}
            for version, binary in [("before", args.before_cli), ("after", args.cli)]:
                route = f"{config}_{version}"
                start_time = time.monotonic()
                report = study.privacy_action(binary.resolve(), env, text, "report")
                timings[route] = time.monotonic() - start_time
                spans = study.report_spans(report, len(text))
                scores[route] = study.score(gold, spans)
                # Check actual output on every changed document and a fixed sample.
                if version == "before":
                    previous_spans = spans
                if check_all or index % 10 == 0 or spans != previous_spans:
                    if study.privacy_action(binary.resolve(), env, text, "redact") != study.redacted(text, spans) + "\n":
                        raise ValueError(f"{route} redaction mismatch at position {index}")
                    scores[route]["redact_output_checks"] += 1
                masks[version] = study.mask(spans)
            pairs[config] = Counter(
                previous_mask_preserved=(masks["before"] <= masks["after"]),
                changed_mask=(masks["before"] != masks["after"]),
            )
        return scores, timings, pairs

    routes = [f"{cfg}_{ver}" for cfg in configs for ver in ["before", "after"]]
    totals = {route: Counter() for route in routes}
    costs = {route: [] for route in routes}
    paired = {cfg: Counter() for cfg in configs}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        if not args.rules_challenge:
            check_prepared_backend(args.before_cli)
            check_prepared_backend(args.cli)
        for scores, timings, pairs in pool.map(replay, ((i, row, False) for i, row in enumerate(panel))):
            for route in routes:
                totals[route].update(scores[route])
                costs[route].append(timings[route])
            for cfg in paired:
                paired[cfg].update(pairs[cfg])
        diagnostic_totals = {route: Counter() for route in routes}
        for scores, _, _ in pool.map(replay, ((i, row, True) for i, row in enumerate(diagnostic))):
            for route in routes:
                diagnostic_totals[route].update(scores[route])
    result = {
        "dataset_sha256": study.DATA_SHA256,
        "documents": len(panel),
        "locales": len({row["axes"]["language"] for row in panel}),
        "metrics": totals,
        "paired_documents": paired,
        "median_report_seconds_including_process_and_model_load": {k: round(median(v), 3) for k, v in costs.items()},
        "parallel_documents": args.jobs,
    }
    if args.rules_challenge:
        result["cohort"] = "All distinct remaining JA, KO, ZH_CN and ZH_TW texts in source order, all lengths"
        result["panel_texts_sha256"] = CJK_PANEL_SHA256
    else:
        result["panel_sha256"] = study.BOUNDARY_PANEL_SHA256
        result["fp32_manifest_sha256"] = study.MANIFEST_SHA256
        result["earlier_partial_contact_documents"] = {"documents": len(diagnostic), "metrics": diagnostic_totals}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
