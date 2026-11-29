# Historical Wikidata entity linking

MHEL-LLaMo links identified mentions to Wikidata. Its retrieval stage encodes each mention with WikiBELA and uses FAISS to find the Wikidata entity vectors with the highest inner-product scores. Its reranking stage uses a chat model to select a candidate or return NIL. If you already have candidate lists, you can go directly to `anno mhel rerank` with the upstream source and your chat environment. Only WikiBELA retrieval needs FAISS and the index.

Both stages use the authors’ pinned source. From the Anno source checkout, prepare a working directory outside the repository.

~~~sh
work="$HOME/.local/share/anno-mhel"
mkdir -p "$work"
git clone https://github.com/sntcristian/MHEL-LLAMO "$work/mhel"
git -C "$work/mhel" checkout b262dfb77285ea00993af8d453387fd7bf81228b
~~~

## Prepare WikiBELA retrieval on CPU

These commands use Python 3.10 on x86-64 Linux. The upstream requirements include a CUDA FAISS package. The hosted CPU replay uses the following CPU wheel and `faiss-cpu` installation in a dedicated environment. [Hosted workflow](../../.github/workflows/wikibela-retrieval.yml)

~~~sh
python3.10 -m venv "$work/bela-env"
bela_python="$work/bela-env/bin/python"
"$bela_python" -m pip install --upgrade 'pip<26' 'setuptools<81' wheel
"$bela_python" -m pip install 'https://download-r2.pytorch.org/whl/cpu/torch-2.8.0%2Bcpu-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=16d75fa4e96ea28a785dfd66083ca55eb1058b6d6c5413f01656ca965ee2077e'
sed -E '/^(nvidia-|faiss-gpu-cu12==|triton==)/d' "$work/mhel/requirements_bela.txt" > "$work/requirements-cpu.txt"
"$bela_python" -m pip install --no-build-isolation -r "$work/requirements-cpu.txt" 'faiss-cpu==1.11.0.post1'
"$bela_python" scripts/qa/wikibela/smoke.py fetch "$work"
~~~

The fetch command verifies the four WikiBELA files (25.3 GB) and the XLM-RoBERTa-large checkpoint (about 2.26 GB). It places them in `$work/wikibela` and `$work/xlm-roberta-large`. The pinned upstream encoder and tokenizer look for the latter by relative name, so run retrieval from `$work` as shown below.

## Link mentions in your own documents

Pass a JSON array with `--documents`. Each document has a unique string or integer `id`, its original `text`, a `language` code, and an `entities` array. Each entity has an ID unique within the document, a `type`, and one or more mention ranges. The linker predicts Wikidata IDs separately for each occurrence. Ranges use zero-based Unicode character offsets with an exclusive end. An optional mention `text` must match the source slice. The published WikiBELA tables and reranker prompts support `de`, `en`, `fi`, `fr`, `it`, `nl` and `sv`. With `--documents`, a tag such as `fr-CA` selects the French table and prompt. Optional document strings `genre` and `publication_date` supply historical context.

~~~json
[{"id":7,"language":"en","text":"📰 Ada Lovelace wrote notes.","entities":[{"id":"ada","type":"PER","mentions":[{"start":2,"end":14}]}]}]
~~~

Save the source JSON as `documents.json`. From its directory, run the CPU retriever with the prepared files.

~~~sh
docs="$PWD/documents.json"
(cd "$work" && HF_HUB_OFFLINE=1 anno mhel --python "$bela_python" retrieve \
  --upstream "$work/mhel" --model-dir "$work/wikibela" \
  --documents "$docs" --device cpu --bounded-index --top-k 50) > candidates.json
~~~

With `--bounded-index`, FAISS searches the complete index of 16,470,856 vectors (300 float32 values each) using read-only file-backed storage, so the OS can reclaim pages as needed. On Linux the CLI verifies the mapping covers every vector in the supplied file. This mode requires FAISS with `IO_FLAG_MMAP_IFC` (tested with `faiss-cpu==1.11.0.post1`). The default uses the upstream loader and supports its CPU and GPU configurations.

To rerank, set `llm_python` to the Python executable in your chat environment and `local_chat_model` to the path of its Transformers checkpoint. Supply the candidate file from the retrieval step or from your own system. [Authors’ environment instructions](https://github.com/sntcristian/MHEL-LLAMO/tree/b262dfb77285ea00993af8d453387fd7bf81228b)

~~~sh
anno mhel --python "$llm_python" rerank --upstream "$work/mhel" --model-dir "$local_chat_model" \
  --documents documents.json --candidates candidates.json --top-k 20 > links.jsonl
~~~

The candidate file contains one entry per supplied occurrence. You can also provide candidates from another retriever in this format. `wb_id` and `label` are required. Candidate `descr`, `type` and `min_date` provide context for disambiguation. A positive threshold requires a finite numeric `score` on each candidate, with the best candidate first.

~~~json
[{"doc_id":7,"entity_id":"ada","start":2,"end":14,"candidates":[{"wb_id":"Q7259","label":"Ada Lovelace","descr":"English mathematician"}]}]
~~~

Each output line includes the original `doc_id`, `entity_id`, `start`, `end`, source `text`, `type` and predicted `wikidata_id`. Different entities may share the same mention range. Unresolved occurrences have a null `wikidata_id`. With the authors’ CSV format, `anno mhel retrieve --dataset DIRECTORY` reads `paragraphs_test.csv` for source text and `annotations_test.csv` for mention spans. For `anno mhel rerank --dataset DIRECTORY --candidates FILE`, provide `paragraphs_test.csv` and the candidate file in the authors’ format. Each candidate row supplies its own mention span.

The authors' reported models include Mistral-Small-24B-Instruct-2501. The local chat checkpoint and candidate count are explicit choices. The optional `--seed` fixes the sampling seed for replay with the same model, runtime and device. A positive score threshold accepts high-confidence retrievals directly. With threshold zero the model makes the NIL and candidate decisions.

You can also import released predictions without loading either model:

~~~sh
anno mhel import --dataset "$work/mhel/test_data/HIPE_FR" \
  --predictions "$work/mhel/results/HIPE_FR/mistral_24B_chain_k20_fr/output.csv"
~~~

The French import validated all 1,522 surface strings and offsets. The published predictions returned 801 correct IDs among 1,211 known mentions and correctly abstained on 232 of 311 NIL mentions. A CPU replay through `anno mhel rerank --documents` used SmolLM2-135M-Instruct, a caller-supplied candidate, and a document beginning with an emoji and a CRLF. The prompt run returned NIL for Ada Lovelace. The result retained integer document ID 7, entity ID `ada` and source offsets 3–15. A fresh run with the authors’ 24B reranker remains unverified.

A hosted CPU run verified all four WikiBELA files (25,326,078,425 bytes) and searched the full index of 16,470,856 vectors. For the document “📰 In Paris, the French government met.”, `anno mhel retrieve` returned Paris (Q90) first among five candidates at score 22.270. The output preserved document ID 14, entity ID `city` and half-open character range 5–10. This single lookup checks the retrieval path and Unicode grounding. [Candidate receipt](../eval/wikibela-full-lookup.json) · [Successful hosted run](https://github.com/arclabs561/anno/actions/runs/46172166166) · [Replay and resource budget](../../scripts/qa/wikibela/README.md)

The same full-index result provided all five candidates for a CPU run of the pinned MHEL prompt chain with SmolLM2-135M-Instruct. With threshold zero, the model evaluated the candidate list and selected Q90. This retained the correct first-ranked result for Paris with the original source coordinates. The seeded replay reproduced the same answer. [Reranking receipt](../eval/wikibela-rerank.json) · [Run both stages](../../scripts/qa/wikibela/README.md#pass-retrieved-candidates-to-the-chat-model)

On ten French historical occurrences from HIPE, the authors’ published WikiBELA rankings placed the correct entity first for six of eight known mentions and within the first five for seven. The same 135M reranker correctly linked two of eight, returned NIL for five and chose a wrong ID for one. It retained two of the six correct first choices, lost four and recovered no lower-ranked correct ID. It correctly abstained on one of two annotated NIL cases. The sample was hash-selected within known and NIL strata; the reranker received the original top five and no reference IDs. These counts apply to the small chat checkpoint and the selected occurrences. [Panel counts and input digest](../eval/mhel-historical-candidates.json) · [Replay code](../../scripts/qa/wikibela/published_panel.py)

Across the 12 upstream test sets, the released tokenizer could represent 13,925 of 14,056 annotated occurrences. Of these, 1,035 required a shorter left context to keep the mention inside the 254-subword limit. Retrieval reports and skips annotations with missing source paragraphs (130 in the release). It raises an error identifying the occurrence if the mention alone exceeds the window. This happens for a single 788-character mention in German NewsEye. These counts measure input coverage before candidate scoring.
