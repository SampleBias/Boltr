#!/usr/bin/env python3
"""Fail-closed deterministic comparison; not a stochastic quality benchmark.

Compare explicitly named PDB predictions and confidence JSON, optionally PAE/PDE.
Use matched inputs, weights and externally controlled randomness. Independently
sampled predictions need the held-out statistical protocol, not raw equality.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

MODEL = re.compile(r"(.+)_model_(\d+)\.pdb$")
CONFIDENCE_KEYS = ("confidence_score", "complex_plddt", "ptm", "iptm")


def predictions(root: Path) -> dict[tuple[str, int], Path]:
    result = {}
    for path in sorted(root.rglob("*_model_*.pdb")):
        match = MODEL.fullmatch(path.name)
        if not match:
            continue
        key = (match[1], int(match[2]))
        if key in result:
            raise ValueError(f"ambiguous prediction {key}: {result[key]} and {path}")
        result[key] = path
    if not result:
        raise ValueError(f"no named PDB predictions in {root}; use --output-format pdb/--output_format pdb")
    return result


def require_native(structure: Path, record: str) -> None:
    marker = structure.parent / "boltr_predict_complete.txt"
    value = json.loads(marker.read_text())
    if (value.get("status") != "predict_step_complete"
            or value.get("engine") != "native"
            or value.get("record_id") != record
            or value.get("structure_source") != "native_diffusion"):
        raise ValueError(f"{marker}: not a verified native diffusion result")
    if structure.with_suffix(".upstream_boltz.txt").exists():
        raise ValueError(f"{structure}: upstream fallback marker present")


def read_pdb(path: Path):
    atoms, coords, plddt = [], [], []
    for line in path.read_text().splitlines():
        if line[:6] not in ("ATOM  ", "HETATM"):
            continue
        atoms.append((line[:6], line[12:16].strip(), line[16:17], line[17:20], line[21:22], line[22:27]))
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        plddt.append(float(line[60:66]))
    if not atoms or len(set(atoms)) != len(atoms):
        raise ValueError(f"{path}: empty structure or ambiguous atom identifiers")
    return atoms, np.asarray(coords), np.asarray(plddt)


def compare_array(label, expected, actual, rtol, atol, errors) -> int:
    expected, actual = np.asarray(expected), np.asarray(actual)
    if expected.shape != actual.shape:
        errors.append(f"{label}: shape mismatch {expected.shape} != {actual.shape}")
        return 0
    if not expected.size or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        errors.append(f"{label}: empty or nonfinite values")
        return 0
    if not np.allclose(expected, actual, rtol=rtol, atol=atol, equal_nan=False):
        errors.append(f"{label}: max absolute difference {np.max(np.abs(expected - actual)):.6g}")
    return 1


def align_complex(expected, actual):
    """Fit one proper rigid transform on all matched atoms, including all chains."""
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("nonfinite coordinates")
    reference = expected - expected.mean(axis=0)
    moving = actual - actual.mean(axis=0)
    u, _, vt = np.linalg.svd(moving.T @ reference)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return reference, moving @ (u @ vt)


def compare_outputs(boltz_dir, boltr_dir, args) -> tuple[list[str], int]:
    errors, compared = [], 0
    try:
        expected, actual = predictions(boltz_dir), predictions(boltr_dir)
    except (OSError, ValueError) as error:
        return [str(error)], 0
    if expected.keys() != actual.keys():
        errors.append(f"record/sample mismatch: missing={sorted(expected.keys()-actual.keys())}, extra={sorted(actual.keys()-expected.keys())}")
    for record, sample in sorted(expected.keys() & actual.keys()):
        key = (record, sample)
        label = f"{record}/model_{sample}"
        bz, br = expected[key], actual[key]
        try:
            require_native(br, record)
            bz_atoms, bz_coords, bz_plddt = read_pdb(bz)
            br_atoms, br_coords, br_plddt = read_pdb(br)
            if bz_atoms != br_atoms:
                errors.append(f"{label}: atom identity/order mismatch")
            else:
                reference, aligned = align_complex(bz_coords, br_coords)
                compared += compare_array(label + "/coords", reference, aligned, args.coord_rtol, args.coord_atol, errors)
                compared += compare_array(label + "/plddt", bz_plddt, br_plddt, args.plddt_rtol, args.plddt_atol, errors)
            filename = f"confidence_{record}_model_{sample}.json"
            bz_conf, br_conf = (json.loads((p.parent / filename).read_text()) for p in (bz, br))
            for name in CONFIDENCE_KEYS:
                if name not in bz_conf or name not in br_conf:
                    errors.append(f"{label}: missing confidence field {name}")
                    continue
                compared += compare_array(label + "/" + name, float(bz_conf[name]), float(br_conf[name]), args.plddt_rtol, args.plddt_atol, errors)
            for tag in args.require_matrix:
                filename = f"{tag}_{record}_model_{sample}.npz"
                with np.load(bz.parent / filename, allow_pickle=False) as left, np.load(br.parent / filename, allow_pickle=False) as right:
                    if not left.files or set(left.files) != set(right.files):
                        errors.append(f"{label}/{tag}: empty or mismatched array keys")
                        continue
                    for name in sorted(left.files):
                        compared += compare_array(label + "/" + tag + "/" + name, left[name], right[name], args.pae_rtol, args.pae_atol, errors)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{label}: {error}")
    if compared == 0:
        errors.append("zero numerical comparisons executed")
    return errors, compared


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boltz_dir", type=Path)
    parser.add_argument("boltr_dir", type=Path)
    for name, default in [("coord-rtol", 1e-3), ("coord-atol", 1e-4), ("plddt-rtol", 1e-3), ("plddt-atol", 1e-2), ("pae-rtol", 1e-3), ("pae-atol", 1e-2)]:
        parser.add_argument("--" + name, type=float, default=default)
    parser.add_argument("--require-matrix", action="append", default=[], choices=["pae", "pde", "plddt"])
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if name.endswith(("rtol", "atol")) and (not math.isfinite(value) or value < 0):
            parser.error(f"{name} must be finite and nonnegative")
    errors, compared = compare_outputs(args.boltz_dir, args.boltr_dir, args)
    print(f"Numerical comparisons executed: {compared}")
    for error in errors:
        print(f"FAIL: {error}", file=sys.stderr)
    print("FAILED" if errors else "All required comparisons passed.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
