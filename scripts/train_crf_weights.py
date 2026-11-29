#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "python-crfsuite>=0.9.10",
#     "datasets>=2.14.0",
# ]
# ///
"""
Train compact CRF NER weights on a redistributable dataset.

This script trains a CRF model using python-crfsuite and exports feature weights for use in the
Rust CRF backend.

Why “compact”:
- We keep general features (shape/affix/casing/context and transitions).
- We include token-identity features (`word.lower=...`) only for a **bounded frequent vocab** so the
  weights file stays small enough to ship in the crate.

Default dataset:
- `unimelb-nlp/wikiann` (WikiANN / PAN-X). The Hugging Face dataset card/discussion indicate
  Apache-2.0 for the packaged dataset. See:
  - https://huggingface.co/datasets/unimelb-nlp/wikiann
  - https://huggingface.co/datasets/unimelb-nlp/wikiann/discussions/6

Usage:
    uv run scripts/train_crf_weights.py
    uv run scripts/train_crf_weights.py --checkpoint-format anno-crf-v2 --tokenization whitespace
    uv run --with regex==2024.11.6 scripts/train_crf_weights.py --checkpoint-format anno-crf-v2 --tokenization word_punct_han

Output (by default):
    - .generated/classical/crf_weights.json: Feature weights for Rust CRF backend (shipped)
    - .generated/crf_model.crfsuite: Native CRFsuite model file (local artifact)
"""

import json
import math
import struct
import unicodedata
from pathlib import Path
import os
import argparse
from numbers import Integral
from collections import defaultdict
from collections import Counter


def word_shape(word: str) -> str:
    """Compute word shape (e.g., 'John' -> 'Xx', 'USA' -> 'X')."""
    shape = []
    prev = None
    for c in word:
        if c.isupper():
            ch = 'X'
        elif c.islower():
            ch = 'x'
        elif c.isdigit():
            ch = '0'
        else:
            ch = c
        if ch != prev:
            shape.append(ch)
            prev = ch
    return ''.join(shape)


def word2features(sent, i):
    """Extract features for a word at position i."""
    word = sent[i][0]
    
    features = [
        'bias',
        f'word.lower={word.lower()}',
        f'word.shape={word_shape(word)}',
        f'word.isdigit={word.isdigit()}',
        f'word.istitle={word.istitle()}',
        f'word.isupper={word.isupper()}',
    ]
    
    # Prefixes and suffixes
    if len(word) >= 2:
        features.append(f'prefix2={word[:2].lower()}')
        features.append(f'suffix2={word[-2:].lower()}')
    if len(word) >= 3:
        features.append(f'prefix3={word[:3].lower()}')
        features.append(f'suffix3={word[-3:].lower()}')
    
    # Context features
    if i > 0:
        word1 = sent[i-1][0]
        features.extend([
            f'-1:word.lower={word1.lower()}',
            f'-1:word.istitle={word1.istitle()}',
            f'-1:word.isupper={word1.isupper()}',
            f'-1:word.shape={word_shape(word1)}',
        ])
    else:
        features.append('BOS')
        
    if i < len(sent)-1:
        word1 = sent[i+1][0]
        features.extend([
            f'+1:word.lower={word1.lower()}',
            f'+1:word.istitle={word1.istitle()}',
            f'+1:word.isupper={word1.isupper()}',
            f'+1:word.shape={word_shape(word1)}',
        ])
    else:
        features.append('EOS')
    
    return features


def sent2features(sent):
    return [word2features(sent, i) for i in range(len(sent))]


def sent2labels(sent):
    return [label for token, _, label in sent]


def valid_fitted_label(label):
    """Match the v2 Rust loader's BIO states and unambiguous weight-key grammar."""
    if not isinstance(label, str):
        return False
    if label == "O":
        return True
    if not label.startswith(("B-", "I-")) or len(label) <= 2:
        return False
    kind = label[2:]
    return ":" not in kind and "->" not in kind and all(
        not char.isspace() and unicodedata.category(char) not in {"Cc", "Cs"} for char in kind
    )


def require_fitted_inventory(labels):
    if not labels or not all(map(valid_fitted_label, labels)) or len(set(labels)) != len(labels):
        raise ValueError("a fitted checkpoint requires a nonempty ordered inventory of unique valid BIO labels")


def hf_ner_to_sentences(dataset, tokens_field="tokens", tags_field="ner_tags", *, allow_conll_fallback=True):
    """Preserve every source token and BIO label, including publisher-specific ID order."""
    feature = getattr(dataset, "features", {}).get(tags_field)
    names = getattr(getattr(feature, "feature", None), "names", None)
    if names is not None and not allow_conll_fallback:
        require_fitted_inventory(names)
    declared = set(names) if names is not None else None
    # Untyped integer data historically used the CoNLL-2003 inventory.
    integer_labels = names
    if names is None and allow_conll_fallback:
        integer_labels = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC")

    sentences = []
    for row, example in enumerate(dataset, 1):
        tokens, tags = example[tokens_field], example[tags_field]
        if isinstance(tokens, str) or isinstance(tags, str) or len(tokens) != len(tags):
            raise ValueError(f"row {row}: expected parallel token and label sequences")
        sentence = []
        for index, (token, tag) in enumerate(zip(tokens, tags, strict=True), 1):
            if isinstance(tag, Integral) and not isinstance(tag, bool):
                if integer_labels is None:
                    raise ValueError(f"row {row}, token {index}: integer tags require dataset label names")
                label = integer_labels[tag] if 0 <= tag < len(integer_labels) else None
            else:
                label = tag
            if allow_conll_fallback:
                valid = label == "O" or (
                    isinstance(label, str) and len(label) > 2 and label.startswith(("B-", "I-"))
                )
            else:
                valid = valid_fitted_label(label)
            if not valid or (declared is not None and label not in declared):
                raise ValueError(f"row {row}, token {index}: invalid BIO label {tag!r}")
            if not isinstance(token, str) or not token:
                raise ValueError(f"row {row}, token {index}: expected a nonempty token")
            sentence.append((token, 0, label))
        sentences.append(sentence)
    return sentences

def export_weight_table(info, keep_words=None):
    """Export all transition and state weights, optionally limiting word identities."""
    weights = {}
    for (attr, label), weight in info.state_features.items():
        if keep_words is not None and attr.startswith(("word.lower=", "-1:word.lower=", "+1:word.lower=")):
            if attr.split("=", 1)[1] not in keep_words:
                continue
        weights[f"{attr}:{label}"] = weight
    weights.update({f"trans:{a}->{b}": w for (a, b), w in info.transitions.items()})
    return weights


def export_fitted_checkpoint(model_path, tokenization):
    """Read a CRFsuite 0.12 linear-chain model with its full binary64 coefficients.

    Tagger.info() prints weights to six decimal places. Use its official name/ID
    mapping and verify each FEAT record against its human-readable counterpart.
    The layout is the little-endian CRFsuite crf1d_model.c FOMC format, version 100.
    """
    if tokenization not in ("whitespace", "word_punct", "word_punct_han"):
        raise ValueError("a fitted checkpoint requires an explicit runtime tokenizer")
    import pycrfsuite

    model = Path(model_path).read_bytes()
    header = struct.Struct("<4sI4sIIIIIIIII")
    if len(model) < header.size:
        raise ValueError("truncated CRFsuite header")
    magic, size, kind, version, _, nlabels, nattrs, start, *_ = header.unpack_from(model)
    if (magic, size, kind, version) != (b"lCRF", len(model), b"FOMC", 100):
        raise ValueError("unsupported CRFsuite binary format")
    if start < header.size or start + 12 > len(model):
        raise ValueError("invalid CRFsuite FEAT offset")
    section, size, count = struct.unpack_from("<4sII", model, start)
    record = struct.Struct("<IIId")
    if section != b"FEAT" or size != 12 + count * record.size or start + size > len(model):
        raise ValueError("invalid CRFsuite feature table")

    tagger = pycrfsuite.Tagger()
    tagger.open_inmemory(model)
    labels = tagger.labels()
    require_fitted_inventory(labels)
    info = tagger.info()
    attrs = {int(i): name for name, i in info.attributes.items()}
    if (len(attrs) != nattrs or list(range(nlabels)) != [int(info.labels[label]) for label in labels]):
        raise ValueError("inconsistent CRFsuite vocabulary")
    displayed = export_weight_table(info)
    weights = {}
    for feature_type, src, dst, weight in record.iter_unpack(memoryview(model)[start + 12:start + size]):
        if feature_type == 0 and src in attrs and dst < nlabels:
            key = f"{attrs[src]}:{labels[dst]}"
        elif feature_type == 1 and src < nlabels and dst < nlabels:
            key = f"trans:{labels[src]}->{labels[dst]}"
        else:
            raise ValueError("invalid CRFsuite state or transition index")
        if key in weights or key not in displayed or not math.isfinite(weight) or not math.isclose(weight, displayed[key], abs_tol=5.01e-7, rel_tol=0):
            raise ValueError(f"binary weight disagrees with CRFsuite vocabulary or dump for {key!r}")
        weights[key] = weight
    if weights.keys() != displayed.keys():
        raise ValueError("incomplete CRFsuite export")
    return {"format": "anno-crf-v2", "tokenization": tokenization, "labels": labels, "weights": weights}


def retokenize_fitted(sentences, policy):
    """Keep publisher BIO extents when the runtime splits one form into several tokens."""
    if policy == "whitespace":
        import re
        # Python's whitespace class adds four C0 controls to Unicode White_Space.
        tokenize = re.compile(r"(?:\S|[\x1c-\x1f])+").findall
    else:
        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("regex")
        except PackageNotFoundError:
            installed = None
        if installed != "2024.11.6":
            raise ValueError(f"{policy} training requires regex==2024.11.6 (Unicode 16)")
        import regex

        patterns = {
            "word_punct": r"[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]",
            "word_punct_han": r"[[\p{L}\p{N}_]--[\p{Script=Han}]]+|[^\s]",
        }
        tokenize = regex.compile(patterns[policy], regex.VERSION1).findall

    result = []
    for sentence in sentences:
        expanded = []
        for word, pos, label in sentence:
            pieces = tokenize(word)
            if not pieces:
                raise ValueError(f"{policy} cannot represent an empty publisher token")
            continuation = "I-" + label[2:] if label.startswith("B-") else label
            expanded.append((pieces[0], pos, label))
            expanded.extend((piece, pos, continuation) for piece in pieces[1:])
        result.append(expanded)
    return result


def train_crf(dataset_id, config, out_weights_path, out_model_path, max_train_sents, max_test_sents,
              checkpoint_format=None, tokenization=None):
    """Train CRF model and export weights."""
    if (checkpoint_format, tokenization) != (None, None) and (
        checkpoint_format != "anno-crf-v2" or tokenization not in ("whitespace", "word_punct", "word_punct_han")
    ):
        raise ValueError("a fitted checkpoint requires --checkpoint-format anno-crf-v2 and --tokenization")
    if out_weights_path is None:
        out_weights_path = (
            ".generated/crf_checkpoint.json" if tokenization is not None
            else ".generated/classical/crf_weights.json"
        )
    import pycrfsuite
    from datasets import load_dataset

    print(f"Loading dataset: {dataset_id} config={config!r} ...")
    ds = load_dataset(dataset_id, config)
    
    print("Converting to sentences...")
    train_sents = hf_ner_to_sentences(ds['train'], allow_conll_fallback=checkpoint_format is None)
    test_sents = hf_ner_to_sentences(ds['test'], allow_conll_fallback=checkpoint_format is None)

    if max_train_sents and max_train_sents > 0:
        train_sents = train_sents[:max_train_sents]
    if max_test_sents and max_test_sents > 0:
        test_sents = test_sents[:max_test_sents]

    if checkpoint_format == "anno-crf-v2":
        train_sents = retokenize_fitted(train_sents, tokenization)
        test_sents = retokenize_fitted(test_sents, tokenization)
    
    print(f"Train sentences: {len(train_sents)}")
    print(f"Test sentences: {len(test_sents)}")

    # Build a bounded “shippable vocab” for word.lower features.
    # Token-identity features can explode weight count; we keep only frequent words.
    wc = Counter()
    for s in train_sents:
        for tok, _pos, _lab in s:
            wc[tok.lower()] += 1
    vocab_top_k = 2000
    vocab_min_count = 20
    keep_words = {w for (w, c) in wc.most_common(vocab_top_k) if c >= vocab_min_count}
    print(f"Shippable vocab: {len(keep_words)} words (top_k={vocab_top_k}, min_count={vocab_min_count})")
    
    # Extract features
    print("Extracting features...")
    X_train = [sent2features(s) for s in train_sents]
    y_train = [sent2labels(s) for s in train_sents]
    X_test = [sent2features(s) for s in test_sents]
    y_test = [sent2labels(s) for s in test_sents]
    
    # Train CRF
    print("Training CRF model...")
    trainer = pycrfsuite.Trainer(verbose=False)
    
    for xseq, yseq in zip(X_train, y_train):
        trainer.append(xseq, yseq)
    
    trainer.set_params({
        'c1': 0.1,  # L1 regularization
        'c2': 0.1,  # L2 regularization
        'max_iterations': 100,
        'feature.possible_transitions': True,
    })
    
    os.makedirs(os.path.dirname(out_model_path) or ".", exist_ok=True)
    trainer.train(out_model_path)
    print(f"Model saved to {out_model_path}")
    
    # Extract weights
    print("Extracting feature weights...")
    tagger = pycrfsuite.Tagger()
    tagger.open(out_model_path)
    
    if checkpoint_format == "anno-crf-v2":
        checkpoint = export_fitted_checkpoint(out_model_path, tokenization)
        weights = checkpoint["weights"]
    else:
        weights = export_weight_table(tagger.info(), keep_words)
        checkpoint = weights

    os.makedirs(os.path.dirname(out_weights_path) or ".", exist_ok=True)
    with open(out_weights_path, 'w') as f:
        json.dump(checkpoint, f, indent=2, allow_nan=False)
    print(f"Saved {len(weights)} feature weights to {out_weights_path}")

    # Evaluate
    print("\nEvaluating on test set...")
    y_pred = [tagger.tag(xseq) for xseq in X_test]
    
    # Calculate F1
    correct = 0
    predicted = 0
    actual = 0
    
    for y_true_seq, y_pred_seq in zip(y_test, y_pred):
        for y_true, y_pred_tag in zip(y_true_seq, y_pred_seq):
            if y_true != 'O':
                actual += 1
            if y_pred_tag != 'O':
                predicted += 1
            if y_true != 'O' and y_true == y_pred_tag:
                correct += 1
    
    precision = correct / predicted if predicted > 0 else 0
    recall = correct / actual if actual > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    
    return weights


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="unimelb-nlp/wikiann")
    ap.add_argument("--config", default="en", help="HF config/subset (language code for WikiANN)")
    ap.add_argument("--max-train-sents", type=int, default=15000, help="0 means no limit")
    ap.add_argument("--max-test-sents", type=int, default=3000, help="0 means no limit")
    ap.add_argument(
        "--out-weights",
        help="Output JSON. The compact default uses .generated/classical/crf_weights.json; versioned checkpoints use .generated/crf_checkpoint.json.",
    )
    ap.add_argument(
        "--out-model",
        default=".generated/crf_model.crfsuite",
    )
    ap.add_argument("--checkpoint-format", choices=["anno-crf-v2"],
                    help="Export every fitted weight and the CRFsuite label order")
    ap.add_argument("--tokenization", choices=["whitespace", "word_punct", "word_punct_han"],
                    help="Inference token boundaries for a fitted checkpoint")
    args = ap.parse_args()
    train_crf(
        dataset_id=args.dataset,
        config=args.config,
        out_weights_path=args.out_weights,
        out_model_path=args.out_model,
        max_train_sents=args.max_train_sents,
        max_test_sents=args.max_test_sents,
        checkpoint_format=args.checkpoint_format,
        tokenization=args.tokenization,
    )

