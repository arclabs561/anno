"""Compare a fresh mapped-index lookup with the released eager-index receipt."""
import json
import math
from pathlib import Path
import sys


def compare(stock, mapped):
    if mapped["index_storage"] != "faiss-read-only-file-mapping":
        raise ValueError("expected a file-backed lookup receipt")
    for key in ("wiki_revision", "xlm_revision", "index_vectors", "verified_asset_bytes"):
        if stock[key] != mapped[key]:
            raise ValueError(f"lookup receipts disagree on {key}")
    left, right = stock["result"], mapped["result"]
    if {k: v for k, v in left.items() if k != "candidates"} != {
        k: v for k, v in right.items() if k != "candidates"
    }:
        raise ValueError("lookup receipts disagree on mention identity, type or span")
    expected, actual = left["candidates"], right["candidates"]
    if len(expected) != 5 or len(actual) != len(expected):
        raise ValueError("expected five candidates in each lookup")
    score_errors = [abs(a["score"] - b["score"]) for a, b in zip(expected, actual)]
    return {
        "stock_top5": [item["wb_id"] for item in expected],
        "mapped_top5": [item["wb_id"] for item in actual],
        "absolute_score_errors": score_errors,
        "absolute_score_tolerance": 0.0001,
    }


if __name__ == "__main__":
    stock, mapped = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
    report = compare(stock, mapped)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["stock_top5"] != report["mapped_top5"] or not all(
        math.isfinite(error) and error <= report["absolute_score_tolerance"]
        for error in report["absolute_score_errors"]
    ):
        raise SystemExit("mapped-index lookup differs from the stock FAISS receipt")
