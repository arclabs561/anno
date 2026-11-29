# Native checkpoint replay

The Linux CPU job reads immutable revisions and SHA-256 hashes from [models.json](models.json). It loads BERT-large, ModernBERT, NuNER Zero-span INT8, GLiNER2.5 FP32 and multilingual GLiNER2-PII FP32 through `anno extract`. The cases check the runtime identity, entity type, occurrence IDs, and half-open character and UTF-8 byte offsets into the source. The GLiNER2.5 cases also compare probabilities with the upstream Python output (absolute tolerance 0.001), including repeated names, Unicode, missing terminal punctuation and an empty prediction.

To prepare one checkpoint from the repository root, use its catalog ID. For example, these commands download and verify ModernBERT, then run it on local text:

```sh
python3 scripts/qa/checkpoint_replay/prepare.py modernbert --models .generated/models --fetch
BERT_ONNX_MODEL_PATH=.generated/models/modernbert anno extract --model bert-onnx --text "Marie Curie worked in Paris."
```

The same preparer accepts `bert-large`, `nuner-span`, `gliner25` and `gliner2-pii`. Run `anno models checkpoints ID` for the matching extraction command. Omitting `--fetch` verifies the files offline. Preparation requires Python 3.11 or later.

On pull requests and pushes to main that change the replay or extraction code, CI restores two GitHub Actions caches, one for explicit checkpoints and one for the default stack. Each key includes the source repositories, immutable revisions, filenames and SHA-256 hashes. A cold run downloads the files and saves them after verification. Inference verifies every file again, including on a cache hit, and both Anno and Hugging Face run offline. If GitHub evicts a cache, the next run downloads its pinned files again. A missing or damaged file in a restored entry fails the replay. Delete the affected Actions cache to rebuild it on the next run.

To reproduce the [workflow](../../../.github/workflows/native-checkpoint-replay.yml) with Python 3.11+ on Linux x86_64, build the CLI with `gliner2-fastino` and link it to the ONNX Runtime 1.24.2 CPU library from the specified wheel. Set `LD_LIBRARY_PATH` to its directory. Then run:

```sh
python3 scripts/qa/checkpoint_replay/run.py --binary target/debug/anno \
  --models /path/to/model-cache --fetch --receipt checkpoint-receipt.json
```

Omit `--fetch` for an offline replay. The verifier gives the loader only the verified files and runs one inference process at a time on up to two allowed CPUs. The hosted workflow additionally limits the replay service to 6 GiB with swap disabled. The receipt records binary and artifact hashes, ONNX Runtime identity, the cases that completed and cold elapsed time including model load. Its memory field is the largest individual child process peak RSS. The cases exercise integration and have no corpus-level accuracy denominator.

The same job rebuilds the CLI and its layer observer with `onnx-local`, then exercises the default model selected by `anno extract` without compiling the native Hub transport. It creates two isolated offline Hugging Face caches, both containing the pinned NuNER FP32 checkpoint. Only one contains BERT-base. A layer observer checks which backends actually ran on all four inputs and verifies exact typed spans under default routing and the Rust `with_nuner_fallback()` opt-in, while the CLI checks runtime provenance and Unicode entity spans on the first input. Without BERT, the fallback must recover “Harvard” as an organization on the fourth input.

```sh
cargo build --locked -p anno-cli --no-default-features --features onnx-local,extractor-html2text
cargo build --locked -p anno --no-default-features --features onnx-local --example stacked_nuner_routing
python3 scripts/qa/checkpoint_replay/stacked.py --fetch --cli target/debug/anno \
  --worker target/debug/examples/stacked_nuner_routing --models /path/to/model-cache \
  --receipt stacked-receipt.json
```
