# Prediction parity fixtures

Checked-in YAML (and one mmCIF sidecar) for the opt-in matrix in
[`docs/PREDICTION_PARITY_BASELINE.md`](../../../../docs/PREDICTION_PARITY_BASELINE.md).

| ID | File | Native? |
| --- | --- | --- |
| `protein_minimal` | [`protein_minimal.yaml`](protein_minimal.yaml) | yes (`msa: empty`) |
| `protein_ligand_affinity` | [`protein_ligand_affinity.yaml`](protein_ligand_affinity.yaml) | no (ligand) |
| `template_complex` | [`template_complex.yaml`](template_complex.yaml) + [`template_complex.cif`](template_complex.cif) | no (templates) |
| `constrained_complex` | [`constrained_complex.yaml`](constrained_complex.yaml) | no (constraints) |

Machine-readable copy: [`manifest.json`](manifest.json).
