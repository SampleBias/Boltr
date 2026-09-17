#!/usr/bin/env python3
"""Export explicitly trusted, local Boltz/RDKit molecule assets to Rust CCD JSON.

No downloads or conformer generation. Pickle can execute code: only use verified
assets from the pinned reference distribution. Multi-conformer molecules require
an explicit conformer ID for a deterministic baseline; this does not reproduce
upstream per-residue conformer sampling. Requires RDKit in the invoking environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def export_molecule(code, mol, conformer_id=None):
    ids = [conf.GetId() for conf in mol.GetConformers()]
    if not ids:
        raise ValueError(f"{code}: no reference conformer")
    if conformer_id is None:
        if len(ids) != 1:
            raise ValueError(f"{code}: multiple conformers {ids}; specify --conformer-id")
        conformer_id = ids[0]
    if conformer_id not in ids:
        raise ValueError(f"{code}: unknown conformer ID {conformer_id}")
    conformer = mol.GetConformer(conformer_id)
    atoms, indices = [], {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        name = atom.GetProp("name")  # Missing identity must fail, never infer atom ordering.
        if not name or name in {a["name"] for a in atoms}:
            raise ValueError(f"{code}: missing or duplicated atom name {name!r}")
        position = conformer.GetAtomPosition(atom.GetIdx())
        coords = [position.x, position.y, position.z]
        if not all(math.isfinite(x) for x in coords):
            raise ValueError(f"{code}: nonfinite conformer coordinates")
        indices[atom.GetIdx()] = len(atoms)
        atoms.append({"name": name, "atomic_num": atom.GetAtomicNum(),
                      "formal_charge": atom.GetFormalCharge(),
                      "chirality_tag": str(atom.GetChiralTag()),
                      "leaving_atom": atom.HasProp("leaving_atom") and atom.GetProp("leaving_atom").lower() in ("1", "true", "y"),
                      "conformer_coords": coords})
    if not atoms:
        raise ValueError(f"{code}: no heavy atoms")
    bonds = []
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if start in indices and end in indices:
            bonds.append({"atom_idx_1": indices[start], "atom_idx_2": indices[end], "bond_type": str(bond.GetBondType())})
    return {"code": code, "atoms": atoms, "bonds": bonds}, conformer_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mols_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--codes", nargs="+", required=True)
    parser.add_argument("--conformer-id", type=int)
    parser.add_argument("--trust-local-pickles", action="store_true")
    args = parser.parse_args(argv)
    if not args.trust_local_pickles:
        parser.error("pickle may execute code; verify the source and explicitly pass --trust-local-pickles")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", code) for code in args.codes):
        parser.error("invalid molecule code")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be empty; existing assets are never overwritten")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    receipt = {"schema_version": 1, "conformer_policy": "explicit_fixed", "molecules": {}}
    for code in args.codes:
        source = args.mols_dir / f"{code}.pkl"
        with source.open("rb") as file:
            mol = pickle.load(file)
        data, conformer = export_molecule(code, mol, args.conformer_id)
        dest = args.output_dir / f"{code}.json"
        dest.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        receipt["molecules"][code] = {"source_sha256": digest(source), "json_sha256": digest(dest), "conformer_id": conformer}
    # Deliberately not *.json: the CCD directory loader treats each JSON as a molecule.
    (args.output_dir / "chemistry.manifest").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Exported {len(receipt['molecules'])} molecules; supply --extra-mols-dir {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
