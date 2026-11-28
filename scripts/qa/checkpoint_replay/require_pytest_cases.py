"""Fail CI if a targeted pytest checkpoint suite did not run every required case."""

import argparse
from xml.etree import ElementTree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", help="pytest --junitxml output")
    parser.add_argument("count", type=int, help="number of required passing test cases")
    args = parser.parse_args()
    cases = ElementTree.parse(args.report).findall(".//testcase")
    passed = sum(
        all(case.find(status) is None for status in ("skipped", "failure", "error"))
        for case in cases
    )
    if len(cases) != args.count or passed != args.count:
        raise SystemExit(f"Expected {args.count} passing checkpoint tests, got {passed}/{len(cases)}")


if __name__ == "__main__":
    main()
