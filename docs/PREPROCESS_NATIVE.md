# Native preprocess (Tier 2) — scope and testing strategy

## Supported profile

`boltr preprocess --mode native` and `boltr predict --preprocess native|auto` use [`write_native_preprocess_bundle`](../boltr-io/src/preprocess/native.rs), which is **only** valid when:

- Every `sequences:` entry is a **`protein:`** with **canonical** one-letter amino acid sequences.
- There are **no** `dna:`, `rna:`, or `ligand:` entries.
- **`templates:`** and **`constraints:`** are absent from the YAML.
- **`protein.modifications:`** is absent.

**Coordinates** are placeholders (chains separated along +X; residues spaced along a line). They are sufficient for the Rust `load_input` → collate → `predict_step` bridge, but **not** for biologically realistic starting geometry. For that, use **upstream Boltz** (`boltr preprocess --mode boltz` or `--preprocess boltz`).

## MSA handling

- Both native preprocessing and `boltr msa-to-npz` read Boltz CSV (`key,sequence`), plain A3M, and gzipped A3M files. An explicitly supplied alignment needs a query row. Set `msa: empty` to generate a query-only alignment from the input sequence.
- When YAML omits `msa:`, native preprocessing requires a fetched `{chain}.a3m`. Provide an alignment path, use `--use-msa-server`, or set `msa: empty`.
- With **`boltr predict --preprocess native|auto`**, **`--use-msa-server`**, and **no** `msa:` in YAML, the CLI writes MSAs to **`./msa/<CHAIN>.a3m`** next to the YAML, then native preprocess reads **`first_chain.a3m`** per protein entity when building MSA `.npz`. Prefer adding explicit `msa:` paths in YAML for multi-entity cases.
- **`--preprocess auto`**: if native is otherwise eligible but MSA is unresolved, Boltr tries upstream Boltz (when on `PATH`) instead of writing an empty MSA.

## Verification record for 2026-11-30

| Completed work | Regression coverage |
|---|---|
| Both structure writers emit NumPy-compatible packed records. Repeated chains share an entity ID, retain distinct chain and copy IDs, and carry the first copy’s cyclic period through tokenization. Shipped in `899ffd3`. | [Structure layout tests](../boltr-io/src/structure_v2_npz.rs) and [bundle and tokenization tests](../boltr-io/tests/preprocess_bundle.rs) |
| MSA sequence records use the declared 22-byte layout. The reader also accepts historical 24-byte records. Native receipt v4 triggers regeneration of older native bundles. Compatible upstream receipts remain at v2. | [Rust ↔ NumPy archive check](../scripts/verify_msa_npz_golden.py) and [receipt tests](../boltr-io/tests/preprocess_bundle.rs) |
| Populated CSV alignments reach prediction features. Tied taxa retain first-seen order at the depth limit. Wider alignments reproduce Boltz 2.2.1’s unpaired-row reuse and deletion features. An invalid later alignment leaves an existing bundle intact. | [CLI-to-feature regression](../boltr-cli/tests/msa_to_npz_cli.rs) |

The default workspace suite passed 316 tests with one ignored. An independent CPU review compared seven MSA tensors against Boltz 2.2.1 across four input sets, six depth limits, and six fresh processes per combination. All 144 comparisons matched. Workspace QC remains open with 36 pre-existing strict Clippy diagnostics and eight outstanding review gates. [Boltz 2.2.1 pairing reference](https://github.com/jwohlwend/boltz/blob/v2.2.1/src/boltz/data/feature/featurizerv2.py)

Rerun the checked-in regressions from the repository root with Rust and NumPy installed.

```sh
cargo test --locked --workspace
python3 scripts/verify_msa_npz_golden.py
```

The next accuracy measurement is a paired Boltr and Boltz-2 prediction run using identical populated alignments and experimental reference structures. The existing accuracy panel uses empty alignments. [Panel implementation](../boltr-cli/src/accuracy_panel.py)

Broader eligibility (fewer `boltz predict` subprocesses): see [`NATIVE_PREPROCESS_ROADMAP.md`](NATIVE_PREPROCESS_ROADMAP.md).

## Affinity

Native preprocess does **not** produce `pre_affinity_{id}.npz` under `{id}/`. Do not use **`--affinity`** with native-only bundles until that layout is implemented.
