#!/usr/bin/env python3
"""Export predicted-frame and pTM/ipTM fixtures from the bundled Boltz reference.

Run from the repository root with the development environment:
  .venv/bin/python scripts/export_confidence_frames_golden.py

Requires torch, safetensors and boltz.data.const. Executes the bundled
confidence_utils.py directly, so expected values never come from the Rust port.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path,
        default=root / "boltr-backend-tch/tests/fixtures/confidence_frames_golden/frames.safetensors",
    )
    args = parser.parse_args()
    reference_path = root / "boltz-reference/src/boltz/model/layers/confidence_utils.py"
    spec = importlib.util.spec_from_file_location("reference_confidence_utils", reference_path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)

    # Two inputs, two samples each; protein + ligand + ion and two proteins + RNA.
    # Both inputs contain token/atom padding. Ligand geometry changes across samples.
    batch, mult, tokens, atoms = 2, 2, 6, 12
    coords = torch.zeros(batch * mult, atoms, 3)
    protein = torch.tensor([[0., 0., 0.], [1.2, .1, 0.], [1.8, 1.1, .2]])
    coords[0:2, 0:3] = protein
    coords[0, 3:6] = torch.tensor([[4., 0., 0.], [5.2, 0., 0.], [4.4, 1.7, .3]])
    coords[1, 3:6] = torch.tensor([[4., 0., 0.], [5.2, 0., 0.], [6.9, 0., 0.]])
    coords[0:2, 6] = torch.tensor([8., 0., 0.])
    coords[2:4, 0:3] = protein
    coords[2, 3:6] = protein + torch.tensor([4., 1., .5])
    coords[3, 3:6] = torch.tensor([4., 1., .5])  # coincident frame atoms
    coords[2, 6:9] = torch.tensor([[7., 0., 0.], [8., 0., 0.], [10., 0., 0.]])
    coords[3, 6:9] = protein + torch.tensor([7., 2., 1.])
    atom_to_token = torch.zeros(batch, atoms, tokens)
    atom_to_token[0, :3, 0] = 1
    for atom in range(3, 7):
        atom_to_token[0, atom, atom - 2] = 1
    for token in range(3):
        atom_to_token[1, token * 3:token * 3 + 3, token] = 1
    atom_pad_mask = torch.zeros(batch, atoms)
    atom_pad_mask[0, :7] = 1
    atom_pad_mask[1, :9] = 1
    feats = {
        "asym_id": torch.tensor([[0, 1, 1, 1, 2, 0], [0, 1, 2, 0, 0, 0]]),
        "mol_type": torch.tensor([[0, 3, 3, 3, 3, 0], [0, 0, 1, 0, 0, 0]]),
        "token_pad_mask": torch.tensor([[1., 1., 1., 1., 1., 0.], [1., 1., 1., 0., 0., 0.]]),
        "atom_pad_mask": atom_pad_mask,
        "atom_to_token": atom_to_token,
        "frames_idx": torch.tensor([
            [[0, 1, 2], [3, 3, 3], [4, 4, 4], [5, 5, 5], [6, 6, 6], [0, 0, 0]],
            [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        ]),
    }
    values = torch.arange(batch * mult * tokens * tokens * 64, dtype=torch.float32)
    logits = (torch.sin(values * .137) + torch.cos(values * .061)).reshape(
        batch * mult, tokens, tokens, 64,
    )
    frames, mask = reference.compute_frame_pred(
        coords, feats["frames_idx"], feats, mult, inference=True,
    )
    assert mask.tolist() == [
        [[1., 1., 1., 1., 0., 0.], [1., 0., 0., 0., 0., 0.]],
        [[1., 1., 0., 0., 0., 0.], [1., 0., 1., 0., 0., 0.]],
    ]
    scores = reference.compute_ptms(logits, coords, feats, mult)
    tensors = {f"input.{name}": value for name, value in feats.items()}
    tensors.update({
        "input.coords": coords, "input.logits": logits,
        "expected.frames": frames, "expected.mask": mask,
    })
    for name, score in zip(("ptm", "iptm", "ligand_iptm", "protein_iptm"), scores[:4]):
        tensors[f"expected.{name}"] = score
    for chain1, others in scores[4].items():
        for chain2, score in others.items():
            tensors[f"expected.pair_chains_iptm.{int(chain1)}.{int(chain2)}"] = score
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: value.contiguous() for name, value in tensors.items()}, str(args.out),
        metadata={"reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest()},
    )
    print(f"Wrote {len(tensors)} reference tensors to {args.out}")


if __name__ == "__main__":
    main()
