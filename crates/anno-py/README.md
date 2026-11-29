# anno-py

Python bindings for [anno](https://github.com/arclabs561/anno).

Offsets count Unicode code points and index Python strings directly. The
released PyPI 0.1.0 wheel runs its default extractor offline. A checkout
wheel built with Maturin uses CPU Candle for neural NER by default.

## Compare dates in two bulletins

A harbor office extended its application deadline. From the repository root,
install the released wheel and run the example on the two original notices:

```sh
cd crates/anno-py
python3 -m venv .venv
.venv/bin/python -m pip install anno-py==0.1.0
.venv/bin/python examples/bulletin_diff.py \
  examples/bulletins/bulletin-edition-1.txt examples/bulletins/bulletin-edition-2.txt
grep -n 'public drawing' examples/bulletins/bulletin-edition-*.txt
```

The JSON shows December 4 removed and December 7 added. Each occurrence
includes its source line and Unicode character ranges. Each file has a SHA-256.
The PyPI wheel supplies contiguous spans and leaves the example's `detector`
field null. The checkout build also supplies the detector when available.

The final command shows that both notices still schedule the drawing on
December 9. The example compares counts of detected date strings. Passing the
same file twice gives an empty `date_count_changes` list, as does moving a date
to another event while preserving its count. Substitute your own UTF-8 files
to review another pair of editions.
To hand the comparison to another reader, put both editions in one directory.
Run the example from that directory with the two filenames and redirect stdout
to `changed-dates.json`. Send all three files together. The reader can check
each original file against its SHA-256 in `sources`, slice the decoded UTF-8 text
at each reported range, and open both drawing lines. Preserve the original
bytes when copying the notices, including line endings.

[Example source](examples/bulletin_diff.py) · [Notice license](examples/bulletins/LICENSE)

## Install from a checkout

From the repository root, build the standard CPU extension with `uv` and
`maturin`. The first extraction can download the English BERT checkpoint.
To prepare its cache ahead of time, run
`hf download dslim/bert-base-NER --include config.json model.safetensors vocab.txt`.
Set `ANNO_NO_DOWNLOADS=1` when running from the prepared cache.

```sh
cd crates/anno-py
uv venv && maturin develop --uv
```

To test the standard checkout wheel, which omits ONNX, run the following from the repository root. The wheel and test environment are created outside the source tree.

```sh
work=$(mktemp -d)
(cd crates/anno-py && maturin build --locked --out "$work/wheels")
python3 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install "$work"/wheels/*.whl pytest
"$work/venv/bin/python" -I -m pytest -q crates/anno-py/tests
```

To exercise ONNX and Fastino together, configure ONNX Runtime for the build and add `--features extension-module,onnx,fastino` to the Maturin command. With local checkpoints and worker interpreters configured as described below, the following test opens each supplied model, extracts twice, and checks the resulting Unicode source spans. Set `ANNO_PY_TEST_BERT_DIR` to include a local BERT NER ONNX checkpoint. Set `ANNO_PY_TEST_GLINER_EDGE=knowledgator/gliner-pii-edge-v1.0` to include a cached GLiNER PII Edge checkpoint. Set `ANNO_PY_TEST_GLINER_V1_DIR` to the prepared `deepanwa/NuNerZero_onnx` export to exercise local GLiNER v1 loading with an empty Hub cache. Set `ANNO_PY_TEST_CLI` to an Anno executable with the matching backends to compare GLiNER v1 and worker spans against the installed wheel. The worker-checkpoint CI job verifies the two Otter snapshots, GLiNEREL and Kniv’s fixed-label NER assets before running that comparison offline. [CI workflow](../../.github/workflows/worker-checkpoint-replay.yml)

```sh
ANNO_PY_TEST_MODELS=1 "$work/venv/bin/python" -I -m pytest -q \
  crates/anno-py/tests/test_local_checkpoints.py
```

## Usage

```python
import anno_py

ents = anno_py.extract("Ada Lovelace lived in London.")
for e in ents:
    print(e.text, e.label, e.start, e.end, e.confidence)
```

For repeated calls, reuse an extractor with `ex = anno_py.Extractor()`, then
call `ex.extract(text)`. With the standard wheel, this reuses the loaded
`dslim/bert-base-NER` checkpoint. Choose `anno_py.Extractor("offline")`
for pattern and heuristic extraction.

In a checkout build, a contiguous entity has `e.segments == [(e.start, e.end)]`.
For a discontinuous entity, `e.start` and `e.end` bound the whole mention,
including any gaps. Get the exact source pieces with
`[text[start:end] for start, end in e.segments]`.

Entities from a checkout build also expose optional `source`, `method`, and `model_version`
fields when its producing backend recorded provenance. `source` identifies the
layer that produced that entity, which can differ across results from a stacked
extractor. It does not identify the requested extractor configuration or prove
model artifact selection or device placement. `model_version` remains `None`
when the backend did not record one; it is never inferred from a backend name.

## Select a model in a checkout build

In a checkout build, `Extractor()`, `Extractor(backend="auto")` and
`anno_py.extract(text)` use the Rust learned-model selector. The standard
wheel uses CPU Candle with an English BERT token classifier (PER, ORG, LOC
and MISC). Its safetensors file is 433,292,294 bytes and is downloaded
separately from the wheel. Each span's confidence is the opening token’s softmax probability
for its predicted BIO label. [Verified checkpoint and MIT license](https://huggingface.co/dslim/bert-base-NER/tree/d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc)

An ONNX-enabled build can also open BERT, NuNER and GLiNER ONNX
checkpoints and acquire the default BERT or GLiNER checkpoint. Set `ANNO_NO_DOWNLOADS=1` to
require a prepared cache. Model loading raises
`RuntimeError` if no learned checkpoint can be loaded. For dates, email
addresses and other structured patterns without model files, use
`anno_py.Extractor(backend="offline")`. Reuse an `Extractor` to keep a
selected checkpoint loaded between documents. All selectors return entities
with end-exclusive Python string offsets.

| Backend | Extraction schema | Setup |
|---|---|---|
| `crf` | Checkpoint BIO labels and tokenization | Fetches the pinned English WikiANN table on first use and reuses its verified cache offline. Supply a JSON file in `model` or set `ANNO_CRF_MODEL_PATH` to override it. |
| `bert` | Fixed checkpoint labels | Build with `onnx`. Pass a Hub ID or local ONNX checkpoint directory in `model`, or set `BERT_ONNX_MODEL_PATH` as for CLI `--model bert-onnx`. |
| `gliner` | Prompted, defaults to person, organization and location | Build with `onnx`. Pass a Hub ID or a prepared GLiNER v1 ONNX directory, or set `GLINER_MODEL_DIR` to the directory. |
| `gliner-poly` | Prompted GLiNER Bi, with optional labels and threshold | Build with `onnx`. Pass the prepared split or fused export directory as `model`, or select it with `GLINER_POLY_MODEL_PATH`. The exporter defaults to Large v2. [Export instructions](../../docs/BACKENDS.md#selecting-ner-checkpoints) |
| `otter-cross`, `otter-bi` | Prompted multilingual NER | [Prepare the matching snapshot and worker](../../docs/models/otter.md). Set `OTTER_CROSS_MODEL_DIR` or `OTTER_BI_MODEL_DIR`. |
| `glinerel-72m` | Prompted multilingual NER | [Install the worker](../../docs/models/glinerel-72m.md). Uses the pinned Hub snapshot or `ANNO_GLINEREL_MODEL_DIR`. |
| `kniv` | Fixed English BIO labels | [Prepare the checkpoint and worker](../../docs/models/kniv.md). Set `KNIV_MODEL_DIR`. |
| `adaptner` | Fixed Arabic Wojood labels, including nested spans | Build with `onnx` and [prepare the local export](../../docs/models/adaptner.md). Set `ADAPTNER_MODEL_DIR`. |
| `gliner2-pii` | Prompted PII extraction, defaults to email and phone | Build with `fastino`. Uses the [pinned Hub export or a local snapshot](../../docs/models/gliner2-pii.md) at `GLINER2_PII_MODEL_DIR`. |

Fitted CRF checkpoints in the `anno-crf-v2` format preserve the trained
label order and tokenizer. Historical JSON weight tables are also supported.
Pass a path string or a `pathlib.Path` object. For example,
`anno_py.Extractor(backend="crf", model="fitted.json")` loads the supplied
file even when `ANNO_CRF_MODEL_PATH` points elsewhere. The trainer writes
this format with `--checkpoint-format anno-crf-v2` and a `--tokenization`
policy matching the training tokens. [Training script](../../scripts/train_crf_weights.py)

An explicit `model` takes precedence over the backend's environment setting.
A `pathlib.Path` always selects a filesystem path. With `backend="bert"` or
`backend="gliner"`, a string can also select a Hub ID. With both `model` and the
corresponding environment variable unset, BERT loads
`protectai/bert-base-NER-onnx` and GLiNER loads `onnx-community/gliner_small-v2.1`.
A local GLiNER v1 uni-encoder export has `tokenizer.json` and `gliner_config.json`
at the root, plus `model.onnx`, `model_quantized.onnx` or `model_int8.onnx` at
the root or under `onnx/`.

To use the same pinned MasqueNER checkpoint from an ONNX-enabled Python wheel
and the CLI, run these commands from the repository root. The preparation step
verifies each downloaded file. Repeating it without `--fetch` verifies the
existing files offline.

```sh
python3 scripts/qa/checkpoint_replay/prepare.py masquener --models .generated/models --fetch
anno models checkpoints masquener
```

```python
from pathlib import Path
import anno_py

model = anno_py.Extractor(backend="bert", model=Path(".generated/models/masquener"))
text = "À Abidjan, Adjoua Koné a quitté Abidjan pour Bouaké."
for entity in model.extract(text):
    print(entity.label, text[entity.start:entity.end])
```

For a prepared GLiNER Bi export, construct one extractor with your labels
and reuse it across documents. The split graphs cache the latest ordered
label embeddings when they fit in the backend's 4 MiB cache. For example,
`anno_py.Extractor("gliner-poly", model=Path("exports/bi-edge"), labels=["person", "location"])`
opens that directory and uses its recorded precision.
[GLiNER Bi export recipes](../../docs/BACKENDS.md#selecting-ner-checkpoints)

Worker-backed selectors start the current Python interpreter. Set `ANNO_OTTER_PYTHON`, `ANNO_GLINEREL_PYTHON`, or `KNIV_PYTHON`
to use a separate environment with the backend's dependencies. The native
ONNX and Fastino selectors are available together in this checkout build:

```sh
cd crates/anno-py
maturin develop --uv --features extension-module,onnx,fastino
```

```python
import anno_py

arabic = anno_py.Extractor(backend="adaptner")
otter = anno_py.Extractor(backend="otter-bi", labels=["person", "location"])
text = "🙂 Angela Merkel besuchte Berlin."
for entity in otter.extract(text):
    print(entity.label, text[entity.start:entity.end])
```

For prompted models, `labels` replaces the default schema and `threshold`
overrides the checkpoint's detection threshold. Otter-bi defaults to 0.2.
Fixed-schema models raise `ValueError` for either option. Use
`ANNO_NO_DOWNLOADS=1` to require cached or local model assets. An unavailable
native feature or model raises `RuntimeError`. The GLiNEREL and Kniv
integration guides also describe relation extraction through the CLI and Rust.

## Experimental Fastino source build

Fastino provides zero-shot typed extraction and single-label classification.
It is an explicit `FastinoExtractor` API because classification is not a
capability of every `Extractor` backend. The `fastino` build feature adds native ONNX Runtime support.
Supply the model weights separately.

```sh
cd crates/anno-py
maturin develop --uv --features extension-module,fastino
```

The default model is the verified pinned
`jugaadsrl/gliner2-multi-v1-onnx` export. Its first use downloads roughly
1.25 GB of assets into the Hugging Face cache. Set `ANNO_NO_DOWNLOADS=1`
to require cached assets. To use a prepared Fastino ONNX export directly,
pass its root directory, for example `FastinoExtractor(model=Path("exports/gliner2"))`
with `Path` imported from `pathlib`.

```python
from anno_py import FastinoExtractor

fastino = FastinoExtractor()
entities = fastino.extract(
    "Acme Corp signed a deal in Paris.",
    labels=["organization", "location"],
    threshold=0.5,
)
classes = fastino.classify(
    "This product is wonderful, I love it.",
    labels=["positive", "negative", "neutral"],
)
print(classes[0].label, classes[0].probability)
```

`classify` returns all supplied labels in descending softmax probability. The
current Fastino classifier is single-label; it has no threshold argument. If
Fastino's internal count head produces no classification, `classify` raises
`RuntimeError`; it does not fabricate or normalize an all-zero score vector.
`FastinoExtractor` releases the GIL while loading and running the native
model. Linux CI builds and installs the ONNX/Fastino wheel in a clean environment and
replays the multilingual PII checkpoint offline. [Native checkpoint workflow](../../.github/workflows/native-checkpoint-replay.yml)

## Tests

```sh
pytest tests/
```

The native checkpoint workflow tests local BERT, GLiNER v1 and GLiNER2-PII
through the installed extension. To compare `FastinoExtractor` directly with
the Rust API on the general-purpose checkpoint, use the following commands
from the repository root with the pinned assets already cached:

```sh
ANNO_NO_DOWNLOADS=1 cargo run -p anno-py --example fastino_reference \
  --features fastino > /tmp/anno-fastino-reference.json
ANNO_NO_DOWNLOADS=1 ANNO_PY_TEST_MODELS=1 \
  ANNO_PY_FASTINO_REFERENCE=/tmp/anno-fastino-reference.json \
  python -m pytest crates/anno-py/tests -q
```

The oracle comparison checks entity labels, character spans, confidence scores,
and ordered classification probabilities against the direct Rust API.
