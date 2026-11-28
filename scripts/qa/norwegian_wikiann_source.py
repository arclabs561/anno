"""Read all six Norwegian files in the pinned, balanced WikiANN release."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

REVISION = "f0a3be6dc5564c0cc4150bb660144800a1f539d4"
REPO = "https://huggingface.co/datasets/unimelb-nlp/wikiann"
TAGS = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC")
place_labels = {"LOC"}
person_labels = {"PER"}

# Row counts come from the publisher card. Digests and byte counts come from
# the files' LFS identities at REVISION and are checked against downloaded bytes.
SHARDS = {
    ("no", "train"): (
        20000,
        1531778,
        "74a20e856d6ca754875681712c3e89b83b84e8d99577a2d07e05d4377ad022ca",
    ),
    ("no", "validation"): (
        10000,
        768032,
        "529cfb1425ed2f9806c6ebc6d7be75b728f30e32d32b9aaabaf515746a342a7b",
    ),
    ("no", "test"): (
        10000,
        763643,
        "de10f0a7ece906439cdbc511cd0e1053abfd7ac84824dd76489b1eb153280575",
    ),
    ("nn", "train"): (
        20000,
        1492524,
        "b17d3aa47b70a97509f5c16f9bd2efd46b9b71b5bb2aaa96c3530ffc62369e9b",
    ),
    ("nn", "validation"): (
        1000,
        77193,
        "02217e0338159239b774090fa5ece6397b1c1a2512d1411256a653a17dc5e2fa",
    ),
    ("nn", "test"): (
        1000,
        74787,
        "d8529b99d623b6515b0ecef6889e8e8790ba665a330fe0975792a24f15502b2d",
    ),
}


def source_file(relative, size, digest):
    return {
        "path": relative,
        "size": size,
        "sha256": digest,
        "url": f"{REPO}/resolve/{REVISION}/{relative}",
    }


def shard_name(lang, split):
    return f"{lang}/{split}-00000-of-00001.parquet"


source_info = {
    "repository": REPO,
    "revision": REVISION,
    "card": f"{REPO}/blob/{REVISION}/README.md",
    "source_paper": "https://aclanthology.org/P17-1178/",
    "split_paper": "https://aclanthology.org/P19-1015/",
    "annotations": "Automatically derived PER, LOC and ORG labels on selected Wikipedia text. Rahimi et al. balanced a skewed label distribution before splitting the corpus.",
    "rights": "The distributor's card lists the dataset license as unknown. Fetch original files locally and retain the card. Article-level attribution is absent from these Parquet rows.",
    "coordinates": "Unicode scalar indices in the release tokens joined with one ASCII space. Source article whitespace and document IDs are unavailable.",
    "files": [
        source_file(
            "README.md",
            157610,
            "75477d9d1890dd2845b1a83b37eaf7a345688229841314069a4b3ae6766a7929",
        ),
        *(
            {**source_file(shard_name(lang, split), size, digest), "rows": count}
            for (lang, split), (count, size, digest) in SHARDS.items()
        ),
    ],
}


def verify(data, file):
    if len(data) != file["size"] or sha256(data).hexdigest() != file["sha256"]:
        raise ValueError(
            f"WikiANN file differs from the pinned release: {file['path']}"
        )
    return data


def fetch(directory: Path):
    """Cache and verify the immutable publisher card and all six source files."""
    for file in source_info["files"]:
        path = directory / "wikiann" / file["path"]
        if path.exists():
            verify(path.read_bytes(), file)
            continue
        request = Request(file["url"], headers={"User-Agent": "Anno dataset replay"})
        with urlopen(request, timeout=60) as response:
            data = verify(response.read(file["size"] + 1), file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            staged.write_bytes(data)
            staged.chmod(0o600)
            staged.replace(path)


def parse_row(row, lang, split, number):
    """Reconcile literal BIO tags with the separate publisher list of typed surfaces."""
    from norwegian_review_transfer import SourceRow

    words, labels = row["tokens"], row["ner_tags"]
    if not words or len(words) != len(labels) or row["langs"] != [lang] * len(words):
        raise ValueError("WikiANN word, language or tag counts disagree")
    text = " ".join(words)
    tokens, spans = [], []
    start, previous = 0, 0
    for word, idx in zip(words, labels, strict=True):
        if not word or type(idx) is not int or not 0 <= idx < len(TAGS):
            raise ValueError("WikiANN has an empty word or unknown tag")
        end = start + len(word)
        tokens.append((start, end))
        if idx:
            label = TAGS[idx][2:]
            if idx % 2:
                spans.append((start, end, label))
            elif previous in (idx - 1, idx):
                spans[-1] = (spans[-1][0], end, label)
            else:
                raise ValueError(
                    "WikiANN inside tag does not continue the same entity type"
                )
        start, previous = end + 1, idx
    if row["spans"] != [f"{t}: {text[a:b]}" for a, b, t in spans]:
        raise ValueError("WikiANN BIO labels disagree with the release span column")
    return SourceRow(
        cohort=f"WikiANN {lang}",
        split=split,
        identity=f"wikiann:{lang}:{split}:{number}",
        text=text,
        tokens=tuple(tokens),
        spans=tuple(spans),
    )


def load(directory: Path):
    """Yield every release row in its split, retaining repeated texts and their IDs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = directory / "wikiann"
    files = {file["path"]: file for file in source_info["files"]}
    verify((root / "README.md").read_bytes(), files["README.md"])
    for (lang, split), (count, _, _) in SHARDS.items():
        name = shard_name(lang, split)
        data = verify((root / name).read_bytes(), files[name])
        with pq.ParquetFile(pa.BufferReader(data)) as table:
            features = json.loads(table.schema_arrow.metadata[b"huggingface"])["info"][
                "features"
            ]
            names = features["ner_tags"]["feature"]["names"]
            if tuple(names) != TAGS or table.metadata.num_rows != count:
                raise ValueError(
                    f"Unexpected WikiANN label dictionary or row count for {name}"
                )
            number = 0
            for batch in table.iter_batches(batch_size=512):
                for row in batch.to_pylist():
                    number += 1
                    yield parse_row(row, lang, split, number)
            if number != count:
                raise ValueError(
                    f"WikiANN row count differs from release metadata for {name}"
                )
