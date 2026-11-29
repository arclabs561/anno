# Native checkpoint replay

The Linux CPU job reads immutable revisions and SHA-256 hashes from [models.json](models.json). It loads BERT-large, ModernBERT, MasqueNER v5 INT8, NuNER Zero-span INT8, GLiNER2.5 FP32 and multilingual GLiNER2-PII FP32 through `anno extract`. The cases check the runtime identity, entity type, occurrence IDs, and half-open character and UTF-8 byte offsets into the source. The GLiNER2.5 cases also compare probabilities with the upstream Python output (absolute tolerance 0.001), including repeated names, Unicode, missing terminal punctuation and an empty prediction.

## Prepare one native checkpoint

Run the preparer from the repository root with Python 3.11 or later. Its individual catalog IDs are `bert-large`, `modernbert`, `masquener`, `nuner-span`, `gliner25` and `gliner2-pii`. It creates a directory named for the ID inside the path supplied to `--models`. Use `--fetch` to acquire missing or incorrect files, then omit it to verify every local file against the manifest offline. The catalog prints the runtime selector and configuration variable for each checkpoint. For example, an ONNX-enabled CLI can run the French MasqueNER checkpoint as follows.

```sh
python3 scripts/qa/checkpoint_replay/prepare.py masquener --models .generated/models --fetch
python3 scripts/qa/checkpoint_replay/prepare.py masquener --models .generated/models
anno models checkpoints masquener
BERT_ONNX_MODEL_PATH=.generated/models/masquener anno extract --model bert-onnx \
  --text 'Monsieur YAO Exemple, domicilié à Koumassi, est convoqué à Sinfra.'
```

The expected mentions are “YAO Exemple” (PER), “Koumassi” (LOC) and “Sinfra” (LOC). For a prepared split-encoder GLiNER Bi checkpoint, see its separate [export and cache verification guide](../gliner_bi_large/README.md).

The MasqueNER replay covers three short French inputs, including repeated place names, accented text and an input with no entities. Anno and the publisher’s Python decoder produced identical types and character spans on all three. Both labeled the city Bouaké as an organization in the second input. The fixture preserves this observed model error. Confidence scores differed between the two runtimes, so the replay checks spans for this checkpoint. [Publisher’s model card](https://huggingface.co/JPMSA1212/distilbert-ner-masquener/blob/e04859d750a458787b5ddcf9e5668928cf25a8fb/README.md) · [Publisher’s decoder](https://github.com/jpsangare/MasqueNER/blob/e8ad8638570fee152e2dd7a762e3f0cb55252bdf/masquener/onnx_ner.py)

## Replay the native and default checkpoints

On pull requests and pushes to main that change the replay or extraction code, CI restores two GitHub Actions caches, one for explicit checkpoints and one for BERT and NuNER routing. Each key includes the source repositories, immutable revisions, filenames and SHA-256 hashes. A cold run downloads the files and saves them after verification. Inference verifies every file again, including on a cache hit, and both Anno and Hugging Face run offline. If GitHub evicts a cache, the next run downloads its pinned files again. A missing or damaged file in a restored entry fails the replay. Delete the affected Actions cache to rebuild it on the next run.

To reproduce the [workflow](../../../.github/workflows/native-checkpoint-replay.yml) with Python 3.11+ on Linux x86_64, build the CLI with `gliner2-fastino` and link it to the ONNX Runtime 1.24.2 CPU library from the specified wheel. Set `LD_LIBRARY_PATH` to its directory. Then run:

```sh
python3 scripts/qa/checkpoint_replay/run.py --binary target/debug/anno \
  --models /path/to/model-cache --fetch --receipt checkpoint-receipt.json
```

Omit `--fetch` for an offline replay. The verifier gives the loader only the verified files and runs one inference process at a time on up to two allowed CPUs. The hosted workflow additionally limits the replay service to 6 GiB with swap disabled. The receipt records binary and artifact hashes, ONNX Runtime identity, the cases that completed and cold elapsed time including model load. Its memory field is the largest individual child process peak RSS. The cases exercise integration and have no corpus-level accuracy denominator.

The same job rebuilds the CLI and its layer observer with `onnx-local`, then exercises the default model selected by `anno extract` without compiling the native Hub transport. The replay checks the default CLI in three isolated offline Hugging Face caches. An empty cache must produce an actionable missing-model error, NuNER alone must run NuNER, and adding BERT-base must select BERT. The prepared cases check runtime provenance and exact Unicode spans. With BERT prepared, both all-category privacy and a PERSON/DOB/CONTACT filter must redact a name, a numeric date and an email while preserving the surrounding sentence. With an empty cache, CONTACT-only privacy must still redact a synthetic email through the contact rules for both an omitted selector and `--model auto`. The replay also verifies `--model stacked` in all three caches. With pretrained weights, a layer observer checks which backends ran on all four inputs and verifies exact typed spans under the stock routing and the Rust `with_nuner_fallback()` opt-in. Without BERT, the fallback must recover “Harvard” as an organization on the fourth input.

```sh
cargo build --locked -p anno-cli --no-default-features --features onnx-local,extractor-html2text
cargo build --locked -p anno --no-default-features --features onnx-local --example stacked_nuner_routing
python3 scripts/qa/checkpoint_replay/stacked.py --fetch --cli target/debug/anno \
  --worker target/debug/examples/stacked_nuner_routing --models /path/to/model-cache \
  --receipt stacked-receipt.json
```

The hosted job also installs a freshly built ONNX/Fastino Python wheel into a clean environment. It requires five pytest cases to pass. Three load local BERT, GLiNER v1 and GLiNER2-PII weights. The fourth checks the GLiNER Bi binding with a small split-graph fixture. The fifth compares both Python defaults and explicit auto against the prepared BERT checkpoint, including exact spans and confidences. The `native-checkpoint-receipt` artifact contains `checkpoint-receipt.json`, `stacked-receipt.json` and the wheel test results in `native-wheel-tests.xml`.
