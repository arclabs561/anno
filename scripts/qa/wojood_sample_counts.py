"""Reproduce the aggregate release regression from the public Wojood test file."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct


PIN = "28b02687c1619df1edacbbd4f9fdc43dddfa01f4221b633300fe47459f900a42"


def project(block):
    rows = [line.split() for line in block.splitlines()]
    tokens = [row[0] for row in rows]
    text = " ".join(tokens)
    starts, cursor = [], 0
    for word in tokens:
        starts.append(cursor)
        cursor += len(word) + 1
    spans = []
    for depth in range(max(len(row) for row in rows) - 1):
        labels = [row[depth + 1] if depth + 1 < len(row) else "O" for row in rows]
        pos = 0
        while pos < len(tokens):
            if labels[pos] == "O":
                pos += 1
                continue
            if not labels[pos].startswith("B-"):
                raise ValueError("unexpected BIO continuation")
            label = labels[pos][2:]
            end = pos + 1
            while end < len(tokens) and labels[end] == "I-" + label:
                end += 1
            a, b = starts[pos], starts[end - 1] + len(tokens[end - 1])
            spans.append((a, b, label, text[a:b], depth))
            pos = end
    return text, sorted(spans), len(tokens), sum(row[1] != "O" for row in rows)


def measure(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("expected the pinned public test file")
    stream = hashlib.sha256()

    def number(n):
        stream.update(struct.pack("<Q", n))

    def string(s):
        payload = s.encode()
        number(len(payload))
        stream.update(payload)

    counts = Counter()
    depths, types = Counter(), Counter()
    for block in re.split(r"\n\s*\n", raw.decode().strip()):
        text, spans, n, tagged = project(block)
        counts.update(
            segments=1,
            tokens=n,
            tagged_tokens=tagged,
            mentions=len(spans),
            negatives=int(not spans),
        )
        string(text)
        number(len(spans))
        for a, b, label, surface, depth in spans:
            number(a)
            number(b)
            string(label)
            string(surface)
            depths[depth] += 1
            types[label] += 1
    return dict(
        counts=counts, depth=depths, types=types, stream_sha256=stream.hexdigest()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_test", type=Path)
    print(
        json.dumps(measure(parser.parse_args().public_test), indent=2, sort_keys=True)
    )
