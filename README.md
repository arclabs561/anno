# anno

Anno finds named entities in text, links mentions, and extracts relations.
Use the Rust library in an application or the `anno` command on a directory
of documents. Each mention points back to the words in its source.

This README describes the current checkout. The crate on crates.io predates the
changes listed under [Unreleased](CHANGELOG.md#unreleased), including the
learned extraction defaults.

[CLI](#extract-a-directory) · [Rust](#find-mentions-in-rust) · [Python](#compare-two-notices-in-python) · [Models](#choose-what-to-extract) · [API](https://docs.rs/anno) · <a href="https://arclabs561.github.io/anno/" aria-label="Dock at Saltglass Reach" title="Dock at Saltglass Reach">☾</a>

## Extract a directory

Who attended Babbage’s meetings in Turin and later appeared in his account of
Lovelace’s translation? Build a person index over two excerpts from chapter VIII
of Charles Babbage’s *Passages from the Life of a Philosopher* (1864). The
excerpts use the public-domain English text with line wraps joined and the
footnote marker omitted. [Source transcription](https://github.com/GITenberg/Passages-from-the-Life-of-a-Philosopher_57532/blob/a311ed9b4f4c17563b77751c5900403031e1d2eb/57532-0.txt#L4679-L4896) ·
[Inspect the inputs](docs/examples/computing-history/babbage)

From the repository root, install the checkout CLI and download the pinned
GLiNER2.5 checkpoint with the Hugging Face CLI (`hf`). The FP32 encoder is
about 1 GiB. Once the weights are on disk, extraction runs locally.

```sh
cargo install --locked --path crates/anno-cli --features gliner2-fastino
export GLINER25_MODEL_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/anno/gliner25-3de2c11"
hf download jugaadsrl/gliner2.5-multi-v1-onnx \
  --revision 3de2c11f55853b7919f985a59bfc8df27b5ec991 \
  --include 'fp32_25/*' --local-dir "$GLINER25_MODEL_DIR"
anno batch --model gliner25 --dir docs/examples/computing-history/babbage \
  --format jsonl > mentions.jsonl
```

Find person names that occur in both files and print the source range for
each mention:

```sh
jq -sr '
  [.[] | .id as $doc | .entities[] | select(.type == "PER")
   | {name: .text, doc: $doc, start, end}]
  | group_by(.name)[] | select((map(.doc) | unique | length) > 1)
  | .[] | [.name, .doc, .start, .end] | @tsv
' mentions.jsonl
```

| Name | Excerpt | Start | End |
| --- | --- | ---: | ---: |
| Menabrea | translation | 185 | 193 |
| Menabrea | translation | 434 | 442 |
| Menabrea | turin | 204 | 212 |

The Turin passage lists Menabrea among Babbage’s guests. The translation
passage identifies him as the author of the memoir Lovelace translated.
The query groups exact spellings. In the translation passage the model also
returns *Countess of Lovelace* and *Lovelace* as separate mentions.
[Export the passages and spans for review](docs/EXTRACTION_WORKFLOWS.md#saving-and-converting-annotations)

## Find mentions in Rust

To use the current checkout in a Rust project, run
`cargo add anno --path /path/to/anno/crates/anno --features onnx`.
To run offline, install the checkout CLI with
`cargo install --locked --path crates/anno-cli` and prefetch the general BERT
checkpoint with `anno models download bert-onnx`. Put this in `src/main.rs`
and run `cargo run`:

```rust,no_run
fn main() -> anno::Result<()> {
    let model = anno::auto()?;
    let text = "Lynn Conway worked at IBM.";
    for m in model.extract_entities(text, None)? {
        let span = m.start()..m.end();
        println!("{} [{}] {span:?}", m.text, m.entity_type);
    }
    Ok(())
}
```

```text
Lynn Conway [PER] 0..11
IBM [ORG] 22..25
```

Count from zero: the letters in `IBM` occupy positions 22, 23, and 24.
The range ends just before the period. Anno counts Unicode scalar values.
[Using these ranges in Rust](docs/CONTRACT.md#source-text-and-offsets)

## Choose what to extract

In the current checkout, `anno extract` and `anno batch` prefer a prepared
neural checkpoint. Ordinary text uses BERT ONNX first when its weights are
available. A Candle-enabled build can use cached English BERT safetensors before
downloading an ONNX model. Prepared Otter Cross is first for custom entity
labels. If no trained candidate can load, the command reports how to prepare
one. Choose `--model pattern` for
structured strings such as email addresses, or `--model crf` for the trained
classical baseline.

```sh
anno models explain extract
anno models explain extract --extract-types musician,instrument
anno models checkpoints
```

The first two commands inspect the current build, profile and local files. The
catalog lists model sources and preparation instructions and can be queried
offline. [Defaults by task](docs/BACKENDS.md#defaults-by-task) · [Measured NER comparisons](docs/eval/ner-defaults-panel.md)

Give GLiNER2.5 the labels
`person`, `organization`, and `location`. In Anno’s pinned checkpoint replay,
it picks out *Mario Rossi*, *Apple*, and *Cupertino* from a sentence. To try the same input,
build the checkout CLI with `gliner2-fastino` and point `GLINER25_MODEL_DIR`
at the FP32 ONNX export:

```sh
anno extract --model gliner25 \
  --extract-types person,organization,location \
  --text 'Mario Rossi works at Apple in Cupertino'
```

For a directed edge such as `person → works_for → organization`, the
separate `anno joint` command accepts a relation schema and a local PyTorch
checkpoint. [Model setup and examples](docs/BACKENDS.md#fastino-gliner25) ·
[Checkpoint replay](scripts/qa/checkpoint_replay/README.md)

## Same text, different source

Two addresses on a page both read `alice@example.org`. Select the `@` in
each one. Where should an editor put the cursor in the original HTML?

| On screen | In the HTML file | UTF-8 bytes |
| --- | --- | --- |
| First `@` | `&#64;` | `20..25` |
| Second `@` | `@` | `48..49` |

The checkout CLI can save the source map with the annotations and look up
either occurrence after cleaning the page. [Replay both lookups](docs/EXTRACTION_WORKFLOWS.md#trace-a-signal-to-its-original-html)

## Follow a pronoun across captions

> **Émilie Durand** inspected *the east gate*.\
> **She** said *it* would reopen on Monday.

Select *She* in the cue at **14.9 seconds**. FCoref links it to *Émilie
Durand* in the cue at **12.3 seconds**. The caption adapter returns both cue
ranges so an editor can jump to the earlier line.
[Reproduce with FCoref](crates/anno/examples/caption_links/README.md)

Already have word boundaries? Aurelius passes its document text and word
spans to Anno’s `analyze_words`. [Read the caller](https://github.com/arlyon/aurelius/blob/1319bcdcee28ee5b668b41a2a4f85dd0722b460f/lanes/src/language.rs#L317)

## Compare two notices in Python

To extract names in Python, build the current checkout in a virtual environment
with Rust installed. The standard source build runs English BERT on CPU with
Candle. The first extraction downloads about 433 MB of weights and reuses
the local cache on later runs.

Install with `python -m pip install ./crates/anno-py` from the repository root.

```python
from anno_py import Extractor

mentions = Extractor().extract("Marie Curie worked in Paris.")
print([(e.text, e.label) for e in mentions])
# [('Marie Curie', 'PER'), ('Paris', 'LOC')]
```

To compare deadlines in two winter berth notices, the example uses the
weight-free date extractor. It also runs with the published
`anno-py==0.1.0` wheel. From the repository root, run:

```sh
cd crates/anno-py/examples
python bulletin_diff.py \
  bulletins/bulletin-edition-1.txt \
  bulletins/bulletin-edition-2.txt
```

The script compares the dates in the two notices and returns the source lines
for the dates whose counts changed:

> Issued 2026-11-18. Applications for a winter berth close on **2026-12-04**.\
> Issued 2026-11-18. Applications for a winter berth now close on **2026-12-07**.

Applications stay open three days longer. The drawing is still on December 9.
[Compare your own notices](crates/anno-py/README.md#compare-dates-in-two-bulletins)

## What survives an export?

Two annotations can start at the same letter:

```text
cyclophilin gene
^^^^^^^^^^^^^^^^  DNA
^^^^^^^^^^^       protein
```

Anno’s HTML preview highlights the longer phrase once. Its JSONL exporter
writes a record for each annotation.

On the GENIA corpus, HTML displayed **50,709 of 55,740** supplied mentions.
JSONL preserved **all 55,740**. Both exporters received the reference
annotations directly, so the difference measures what a reviewer can see.
[Inspect the overlaps and replay the exports](docs/EXTRACTION_WORKFLOWS.md#review-overlapping-highlights)

## What else can you do with a mention?

- **Correct a namesake.** Two entries in the same log say “Ora Venn.” Assign the signature to the clerk while keeping the other entry under the musician. [Review one occurrence](docs/QUICKSTART.md#review-a-catalog-link-from-a-source-mention)
- **Hand annotations to another tool.** Save a grounded document once. Write BRAT annotations for an editor or graph CSV for analysis without rerunning the extractor. [Convert saved annotations](docs/EXTRACTION_WORKFLOWS.md#saving-and-converting-annotations)
- **Find out what a stronger model buys.** Compare recovered labels with the extra predictions someone must review, or inspect where two labels overlap. [Visualize evaluation results](docs/QUICKSTART.md#visualize-evaluation-results)
- **Check what the benchmark gave the model.** On CrossRE, giving the same checkpoint each test sentence’s annotated labels raised strict relation F1 from 29.5% to 58.2%. [Inspect the paired comparison](docs/eval/crossre-full-prompt-comparison.md)

<details>
<summary>Cargo dependency for the 0.16 release line</summary>

Once published, this checkout’s release line can be selected in `Cargo.toml`:

```toml
[dependencies]
anno = "0.16"
```

</details>

## Documentation

[Quickstart](docs/QUICKSTART.md) · [Agent guide](docs/README.md#use-anno-with-an-agent) · [Source text and offsets](docs/CONTRACT.md) · [Backends and features](docs/BACKENDS.md)

[Evaluation and datasets](docs/QA.md) · [Evaluation sampling](docs/EVALUATION_SAMPLING.md) · [Research references](docs/REFERENCES.md) · [All examples](crates/anno/examples/)

## License

MIT or Apache-2.0.
