# Saltglass Reach

The Anno project's playable GitHub Pages port. Reader lab input stays in the browser. The port gazetteer uses Anno's LexiconNER with a fictional local registry. The pattern and heuristic readers run Anno's RegexNER and HeuristicNER. Each instrument has a two-position bench test. At the mission desk, the Outfitter also previews the selected tide notice. Local storage keeps equipment and dispatch progress. Edited passages stay in page memory. The lab compares the five readers, groups detected mentions with SimpleCorefResolver, runs heuristic relation extraction and previews pattern-based PII redaction. Redaction exports contain the preview without the original passage.

Serve this branch with a static HTTP server. GitHub Pages serves its root. The generated WebAssembly and JavaScript bindings are checked in so loading the port requires no build service.

To rebuild the reader with Rust and wasm-bindgen-cli 0.2.130:

```sh
rustup target add wasm32-unknown-unknown
cargo build --manifest-path engine/Cargo.toml --locked --release --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir engine/pkg engine/target/wasm32-unknown-unknown/release/saltglass_reader.wasm
```

The upstream Anno source revision is pinned in engine/Cargo.toml. The port landscapes and module illustrations were generated for this demo.

Fresh pilots start with Harbor pilot, which keeps registered names first, then non-overlapping pattern matches, then remaining predictions from Anno’s CrfNER. The port uses the hand-tuned CRF configuration with bundled trained weights disabled. The raw CRF remains available separately. The port log’s watch ledger compares the fitted reader with the clerk’s four references to the captain. The reader lab also runs Anno’s brat standoff and CoNLL BIO exporters.

The optional Survey receiver runs GLiNER-small-v2 through GLiNER.js and ONNX Runtime Web, alongside the fitted Anno WASM reader. Open its Outfitter bench, enter a passage and entity labels, and start the scan. The first scan retrieves 183,403,734 bytes of quantized weights from the pinned onnx-community checkpoint, plus tokenizer and runtime files. Model weights can be cached by the browser. The JSON log includes both readings, the checkpoint revision, requested labels, threshold, model scores and Unicode character offsets. The adapted GLiNER.js browser module comes from npm package gliner 0.0.19 with its distributed license in vendor/gliner-LICENSE.

[Model weight inventory](model-weights.json) records the external survey checkpoint, the two classical tables, and the historical CRF table. The survey worker verifies downloaded and browser-cached weights against the recorded SHA-256 before inference and includes the digest in exported survey logs.

The Tide comparator in the Outfitter compares the trained Anno CRF and HMM on the same editable dispatch. Its first pull retrieves 963,895 bytes of model tables from the pinned [Anno classical release](https://huggingface.co/arclabs561/anno-classical-ner/tree/d0432ebd218a5e1434f40a2d8903ae207729122a). Each table is size-checked and SHA-256-verified before the worker installs it. The browser can cache the tables for later pulls. The comparison tape aligns exact character ranges and labels. The JSON receipt includes both predictions, timings, table digests and release revision.

The landing description is unmarked. Open **Port ledger** and expand **Compare register out and in** to see what the same dispatch yields in both configurations. The comparison shows the detected vessel and its character range. Select **View in Outfitter** to examine and fit the register. Both positions run Harbor pilot in Anno WASM. The comparison requires no remote model tables and keeps the current fitting.

Choose **Leave port** to try the helm near the west berth. Use the arrow keys or hold the helm buttons to steer, thrust, and brake. Slow inside the landing circle and press **L** or **Request landing** to redock.

Use **Read a passage** from landing to extract mentions from editable text. In the lab, **Compare readers** puts readings of the same character range in the same row. Expand **Source passage** to see the whole input.

In **Mission BBS**, accept the dispatch, compare the two notices, and file notice 42 with the clerk’s amendment and a registered vessel reading. Filing loads the mail aboard the Kestrel and saves the source, machine spans, equipment and amendment in browser storage. The course chart shows both routes and the filed sounding. Plot a course and pilot past the marked buoy. **M** or **Chart** pauses the flight while you check your position. Slow inside the Low Bell landing circle and request landing. Export the receipt at the quay or fly back past the west buoy and export it from the Mission BBS at Saltglass. If an older save has no filed reading, its export identifies the evidence as unrecorded.
