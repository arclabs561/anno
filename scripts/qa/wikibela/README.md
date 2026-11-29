# Full WikiBELA candidate lookup

The smoke test runs `anno mhel retrieve --documents` on a short English source containing an emoji and the name Paris. The source uses `en-GB` to exercise regional-tag handling in retrieval and reranking. It verifies five scored Wikidata candidates and preserves the caller’s document ID, entity ID, surface and Unicode character range. For this mention the full-index lookup ranks Paris (Q90) first, and the chat reranker selects Q90 from the five candidates. Both stage receipts preserve the source coordinates. Measuring retrieval recall across mentions requires a labeled collection. [Lookup receipt](../../../docs/eval/wikibela-full-lookup.json) · [Reranking receipt](../../../docs/eval/wikibela-rerank.json)

| Publisher asset | Bytes | Runtime use |
|---|---:|---|
| `faiss.index` | 19,765,027,245 | FAISS scans all 16,470,856 float32 vectors of dimension 300 for exhaustive inner-product search |
| `knowledge_base.sqlite` | 3,159,400,448 | Disk-backed entity and localized description lookup |
| `model_wiki.ckpt` | 2,243,434,498 | BELA query encoder and task weights |
| `index.txt` | 158,216,234 | Entity catalog loaded into a Python dictionary |
| **WikiBELA total** | **25,326,078,425** | Four independently verified SHA-256 hashes |

The upstream encoder also opens XLM-RoBERTa-large at startup. Its pinned base weights add 2,244,817,354 bytes plus configuration and tokenizer files. The workflow checks for roughly 29.7 GB of available disk after dependency installation. It provisions 12 GiB of combined available RAM and swap for the encoder, catalog and working allocations. Actual peak usage depends on the host. [WikiBELA snapshot](https://huggingface.co/sntcristian/WikiBELA/tree/82b71b08c596b821e4a44c29a23d1c5fecd8165c) · [Retriever implementation](https://github.com/sntcristian/MHEL-LLAMO/blob/b262dfb77285ea00993af8d453387fd7bf81228b/src/retriever.py) · [XLM-RoBERTa-large snapshot](https://huggingface.co/FacebookAI/xlm-roberta-large/tree/c23d21b0620b635a76227c604d44e43a9f0ee389)

The hosted CLI passes `--bounded-index`. FAISS reads the flat codes with `IO_FLAG_MMAP_IFC | IO_FLAG_READ_ONLY`. The 18.4 GiB vector array then resides in an OS-reclaimable, file-backed mapping. The same `IndexFlatIP.search` implementation computes scores in both modes. On Linux, Anno checks the full vector address range against the backing file’s device and inode in `/proc/self/maps`. The pinned CPU FAISS test compares scores and IDs bit-for-bit across batch sizes, top-k values and ties. The hosted job compares all five IDs, their order and the mention coordinates to the recorded eager lookup. Its cross-host absolute score tolerance is 0.0001. Two earlier eager runs on the same input differed by up to 0.0000191.

The hosted workflow runs on pushes that change the retriever or this smoke test on main and release branches. It also supports manual dispatch. The job fetches the complete index into runner scratch space. Keeping the 25.3 GB release out of the shared Actions cache leaves room for the smaller checkpoints used on pull requests. A disposable Ubuntu runner removes unused preinstalled SDKs, builds the local CLI, installs the authors' Python 3.10 environment with CPU PyTorch and FAISS, checks capacity, verifies each asset, then runs the pinned models offline. The job uploads the retrieval and reranking receipts. [Workflow](../../../.github/workflows/wikibela-retrieval.yml)

For a machine with the Python environment and pinned MHEL source already installed, place the checkout at `$work/mhel`, activate the environment and run the following. The capacity probe prints the additional GiB of swap needed for the provisioning allowance. Use an absolute path for a locally built CLI.

~~~sh
python scripts/qa/wikibela/smoke.py budget "$work"
HF_HUB_OFFLINE=1 python scripts/qa/wikibela/smoke.py lookup "$work" --anno "$anno"
~~~

## Pass retrieved candidates to the chat model

The hosted workflow feeds the lookup receipt from the current job to the MHEL reranker. The runner preserves the five retrieved candidate IDs, scores, descriptions and order. A score threshold of zero forces the authors’ chat prompt path for this mention. The reference answer enters only after inference. The workflow caches the small chat checkpoint by publisher revision and rechecks its file hashes on every run. The full WikiBELA index is downloaded explicitly. For this fixed Paris input, CI requires Q90 at retrieval rank one and as the final chat selection. It uploads both stage receipts even if that comparison fails.

The same step can run locally from the saved full-index receipt. Use the pinned MHEL checkout and a separate Python environment with CPU PyTorch 2.8.0, Transformers 4.55.4 and Accelerate 1.10.1. The script prepares the pinned SmolLM2-135M-Instruct checkpoint (269 MB of weights) and checks its publisher hashes. The CPU replay uses two threads and sampling seed 42.

~~~sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python scripts/qa/wikibela/rerank.py \
  --lookup-receipt docs/eval/wikibela-full-lookup.json --upstream "$work/mhel" \
  --model-dir "$work/smollm2-135m" --anno "$anno"
~~~

For the ten-mention historical test, include `test_data/HIPE_FR` and `results/HIPE_FR` in the upstream checkout. The script uses the authors’ released French retrieval candidates for each sampled occurrence and scores the chat model against the independent annotations. Source passages and individual model completions stay outside this repository.

~~~sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python scripts/qa/wikibela/published_panel.py \
  --upstream "$work/mhel" --model-dir "$work/smollm2-135m" --anno "$anno"
~~~
