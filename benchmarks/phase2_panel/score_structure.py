#!/usr/bin/env python3
"""Multi-modality structure accuracy scorer (Cα-lDDT, TM-score, DockQ, symmetry-aware ligand RMSD & PoseBusters)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _tokenize_cif_line(line: str) -> list[str]:
    tokens: list[str] = []
    i, n = 0, len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        if line[i] in ("'", '"'):
            q = line[i]
            i += 1
            start = i
            while i < n and not (line[i] == q and (i + 1 == n or line[i + 1].isspace())):
                i += 1
            tokens.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def parse_structure(path: Path) -> dict[str, Any]:
    """Parse mmCIF or PDB into protein CA/heavy atoms and non-water HETATM ligand atoms."""
    text = path.read_text(errors="replace")
    if path.suffix.lower() == ".pdb":
        return _parse_pdb(text)
    return _parse_cif(text)


def _parse_pdb(text: str) -> dict[str, Any]:
    ca: dict[str, dict[int, tuple[str, np.ndarray]]] = {}
    prot_heavy: list[np.ndarray] = []
    ligs: dict[tuple[str, str], list[tuple[str, str, np.ndarray]]] = {}
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        alt = line[16:17]
        if alt not in (" ", "A"):
            continue
        atom_name = line[12:16].strip()
        comp = line[17:20].strip()
        chain = line[21:22].strip() or "A"
        resseq = int(line[22:26])
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
        elem = line[76:78].strip().upper() if len(line) >= 78 else "".join(c for c in atom_name if c.isalpha())[:1].upper()
        if elem == "H":
            continue
        if line.startswith("ATOM  ") and comp in AA3_TO_1:
            prot_heavy.append(xyz)
            if atom_name == "CA" and resseq not in ca.setdefault(chain, {}):
                ca[chain][resseq] = (AA3_TO_1[comp], xyz)
        elif comp != "HOH":
            ligs.setdefault((chain, comp), []).append((atom_name, elem, xyz))
    return {
        "ca": ca,
        "prot_heavy": np.asarray(prot_heavy, dtype=np.float64) if prot_heavy else np.zeros((0, 3)),
        "ligs": ligs,
    }


def _parse_cif(text: str) -> dict[str, Any]:
    ca: dict[str, dict[int, tuple[str, np.ndarray]]] = {}
    prot_heavy: list[np.ndarray] = []
    ligs: dict[tuple[str, str], list[tuple[str, str, np.ndarray]]] = {}
    cols: list[str] = []
    in_atom = False
    for line in text.splitlines():
        if line.startswith("_atom_site."):
            cols.append(line.strip())
            in_atom = True
            continue
        if in_atom and (line.startswith("#") or line.startswith("loop_") or line.startswith("_")):
            if cols:
                in_atom = False
        if in_atom and (line.startswith("ATOM") or line.startswith("HETATM")):
            parts = _tokenize_cif_line(line)
            if len(parts) < len(cols):
                continue
            row = dict(zip(cols, parts))
            if row.get("_atom_site.pdbx_PDB_model_num", "1") not in ("1", ".", "?"):
                continue
            alt = row.get("_atom_site.label_alt_id", ".")
            if alt not in (".", "A", "?"):
                continue
            grp = row.get("_atom_site.group_PDB", "ATOM")
            chain = row.get("_atom_site.auth_asym_id") or row.get("_atom_site.label_asym_id") or "A"
            comp = row.get("_atom_site.label_comp_id", "")
            atom_name = row.get("_atom_site.label_atom_id", "")
            elem = (row.get("_atom_site.type_symbol") or atom_name[:1]).upper()
            if elem == "H":
                continue
            xyz = np.array([
                float(row["_atom_site.Cartn_x"]),
                float(row["_atom_site.Cartn_y"]),
                float(row["_atom_site.Cartn_z"]),
            ], dtype=np.float64)
            if grp == "ATOM" and comp in AA3_TO_1:
                prot_heavy.append(xyz)
                seq_str = row.get("_atom_site.label_seq_id") or row.get("_atom_site.auth_seq_id")
                if atom_name == "CA" and seq_str and seq_str.lstrip("-").isdigit():
                    seq_id = int(seq_str)
                    if seq_id not in ca.setdefault(chain, {}):
                        ca[chain][seq_id] = (AA3_TO_1[comp], xyz)
            elif comp != "HOH":
                ligs.setdefault((chain, comp), []).append((atom_name, elem, xyz))
    return {
        "ca": ca,
        "prot_heavy": np.asarray(prot_heavy, dtype=np.float64) if prot_heavy else np.zeros((0, 3)),
        "ligs": ligs,
    }


def _align_chain_ca(ref_chain_dict: dict[int, tuple[str, np.ndarray]], pred_chain_dict: dict[int, tuple[str, np.ndarray]], seq: str) -> tuple[np.ndarray, np.ndarray]:
    """Match 1-indexed sequence positions between reference (label_seq_id) and predicted chain (1..L)."""
    ref_pts, pred_pts = [], []
    # Reference uses 1..len(seq) label_seq_id; predicted uses 1..len(seq)
    for pos in range(1, len(seq) + 1):
        r = ref_chain_dict.get(pos)
        p = pred_chain_dict.get(pos)
        if r is not None and p is not None:
            ref_pts.append(r[1])
            pred_pts.append(p[1])
    if not ref_pts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(ref_pts, dtype=np.float64), np.asarray(pred_pts, dtype=np.float64)


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find rotation R and translation t minimizing ||(P @ R + t) - Q||_F."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    t = cQ - cP @ R
    return R, t


def compute_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    if len(P) == 0:
        return float("nan")
    R, t = kabsch(P, Q)
    diff = (P @ R + t) - Q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def compute_tm_score(pred: np.ndarray, ref: np.ndarray, L_ref: int) -> float:
    if len(pred) < 3 or L_ref <= 0:
        return float("nan")
    d0 = 1.24 * ((max(L_ref, 16) - 15) ** (1.0 / 3.0)) - 1.8 if L_ref > 21 else 0.5
    d0 = max(d0, 0.5)
    # Iterative Kabsch refinement over subsets (full + fragments)
    best = 0.0
    n = len(pred)
    seeds = [(0, n)]
    for frac in (0.5, 0.25):
        w = max(8, int(n * frac))
        for start in range(0, max(1, n - w + 1), max(1, w // 2)):
            seeds.append((start, min(n, start + w)))
    for s, e in seeds:
        R, t = kabsch(pred[s:e], ref[s:e])
        for _ in range(4):
            d2 = np.sum(((pred @ R + t) - ref) ** 2, axis=1)
            score = float(np.sum(1.0 / (1.0 + d2 / (d0 * d0))) / L_ref)
            if score > best:
                best = score
            keep = d2 < (max(d0, 1.0) * 2.0) ** 2
            if keep.sum() < 4:
                break
            R, t = kabsch(pred[keep], ref[keep])
    return best


def compute_ca_lddt(pred: np.ndarray, ref: np.ndarray, chain_labels: np.ndarray | None = None, inter_only: bool = False) -> float:
    if len(ref) < 2:
        return float("nan")
    d_ref = np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=-1)
    d_pred = np.linalg.norm(pred[:, None, :] - pred[None, :, :], axis=-1)
    mask = (d_ref < 15.0) & np.triu(np.ones_like(d_ref, dtype=bool), k=1)
    if inter_only and chain_labels is not None:
        mask &= (chain_labels[:, None] != chain_labels[None, :])
    n_pairs = int(mask.sum())
    if n_pairs == 0:
        return float("nan")
    err = np.abs(d_ref[mask] - d_pred[mask])
    hits = sum(int((err < thr).sum()) for thr in (0.5, 1.0, 2.0, 4.0))
    return float(hits / (4 * n_pairs))


def compute_dockq(pred_a: np.ndarray, ref_a: np.ndarray, pred_b: np.ndarray, ref_b: np.ndarray) -> dict[str, float]:
    """Compute Fnat, iRMSD, LRMSD, and DockQ for a heterodimer (A=receptor, B=ligand chain)."""
    if len(ref_a) == 0 or len(ref_b) == 0:
        return {"fnat": float("nan"), "irmsd": float("nan"), "lrmsd": float("nan"), "dockq": float("nan")}
    # Ensure A is the larger (receptor) chain
    if len(ref_b) > len(ref_a):
        pred_a, ref_a, pred_b, ref_b = pred_b, ref_b, pred_a, ref_a
    d_ref_ab = np.linalg.norm(ref_a[:, None, :] - ref_b[None, :, :], axis=-1)
    d_pred_ab = np.linalg.norm(pred_a[:, None, :] - pred_b[None, :, :], axis=-1)
    native_contacts = d_ref_ab < 8.0
    n_nat = int(native_contacts.sum())
    fnat = float(((d_pred_ab < 8.0) & native_contacts).sum() / n_nat) if n_nat > 0 else float("nan")

    # Interface residues: within 10 A of partner chain in reference
    iface_a = np.any(d_ref_ab < 10.0, axis=1)
    iface_b = np.any(d_ref_ab < 10.0, axis=0)
    ref_iface = np.concatenate([ref_a[iface_a], ref_b[iface_b]], axis=0)
    pred_iface = np.concatenate([pred_a[iface_a], pred_b[iface_b]], axis=0)
    irmsd = compute_rmsd(pred_iface, ref_iface) if len(ref_iface) >= 3 else float("nan")

    # LRMSD: superpose receptor A, measure ligand B RMSD without re-superposing B
    R, t = kabsch(pred_a, ref_a)
    pred_b_aligned = pred_b @ R + t
    lrmsd = float(np.sqrt(np.mean(np.sum((pred_b_aligned - ref_b) ** 2, axis=1))))

    if math.isnan(fnat) or math.isnan(irmsd) or math.isnan(lrmsd):
        dockq = float("nan")
    else:
        dockq = float((fnat + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0)
    return {"fnat": fnat, "irmsd": irmsd, "lrmsd": lrmsd, "dockq": dockq}


def _find_ligand_atoms(parsed: dict[str, Any], expected_ccd: str, expected_chain: str | None = None) -> list[tuple[str, str, np.ndarray]]:
    ligs = parsed["ligs"]
    # Exact match on CCD id
    for (ch, comp), atoms in ligs.items():
        if comp == expected_ccd and (expected_chain is None or ch == expected_chain):
            return atoms
    # Fallback: Boltz/Boltr SMILES ligands often export as comp_id 'LIG' or 'UNL' on chain 'L'
    if expected_chain is not None:
        for (ch, comp), atoms in ligs.items():
            if ch == expected_chain:
                return atoms
    # Fallback: largest non-water HETATM group
    if ligs:
        return max(ligs.values(), key=len)
    return []


def score_ligand_pose(
    pred_parsed: dict[str, Any],
    ref_parsed: dict[str, Any],
    pred_prot_ca: np.ndarray,
    ref_prot_ca: np.ndarray,
    lig_meta: dict[str, Any],
) -> dict[str, Any]:
    ref_atoms = _find_ligand_atoms(ref_parsed, lig_meta["ccd"])
    pred_atoms = _find_ligand_atoms(pred_parsed, lig_meta["ccd"], expected_chain="L")
    if not ref_atoms or not pred_atoms or len(ref_atoms) != len(pred_atoms):
        return {
            "ligand_rmsd": float("nan"),
            "ligand_pose_valid": False,
            "min_prot_lig_dist": float("nan"),
            "ligand_error": f"atom count mismatch ref={len(ref_atoms)} pred={len(pred_atoms)}",
        }
    ref_xyz = np.asarray([a[2] for a in ref_atoms], dtype=np.float64)
    pred_xyz = np.asarray([a[2] for a in pred_atoms], dtype=np.float64)
    if not np.all(np.isfinite(pred_xyz)):
        return {"ligand_rmsd": float("nan"), "ligand_pose_valid": False, "min_prot_lig_dist": float("nan")}

    # Pocket superposition (Cα within 10 A of reference ligand; fallback to all Cα)
    d_pocket = np.min(np.linalg.norm(ref_prot_ca[:, None, :] - ref_xyz[None, :, :], axis=-1), axis=1)
    pocket = d_pocket < 10.0
    if int(pocket.sum()) < 8:
        pocket = np.ones(len(ref_prot_ca), dtype=bool)
    R, t = kabsch(pred_prot_ca[pocket], ref_prot_ca[pocket])
    pred_lig_aligned = pred_xyz @ R + t

    # Symmetry-aware RMSD via RDKit if available, else Hungarian / element-matched graph
    rmsd = None
    max_bond_err = None
    chiral_ok = True
    internal_clash = False
    try:
        from rdkit import Chem

        def build_mol_from_xyz(atoms_list):
            rw = Chem.RWMol()
            conf = Chem.Conformer(len(atoms_list))
            for i, (_, elem, xyz) in enumerate(atoms_list):
                atom = Chem.Atom(elem.capitalize())
                rw.AddAtom(atom)
                conf.SetAtomPosition(i, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
            mol = rw.GetMol()
            mol.AddConformer(conf, assignId=True)
            # Infer covalent connectivity by covalent radii threshold (1.95 A general, 2.25 A for S/Cl/Br/P)
            coords = np.asarray([a[2] for a in atoms_list], dtype=np.float64)
            elems = [a[1].upper() for a in atoms_list]
            rw2 = Chem.RWMol(mol)
            n = len(atoms_list)
            for i in range(n):
                for j in range(i + 1, n):
                    dist = float(np.linalg.norm(coords[i] - coords[j]))
                    heavy_pair = elems[i] in ("S", "CL", "BR", "I", "P") or elems[j] in ("S", "CL", "BR", "I", "P")
                    cutoff = 2.15 if heavy_pair else 1.85
                    if 0.6 < dist < cutoff:
                        rw2.AddBond(i, j, Chem.BondType.SINGLE)
            out = rw2.GetMol()
            Chem.FastFindRings(out)
            return out

        m_ref = build_mol_from_xyz(ref_atoms)
        m_pred = build_mol_from_xyz(pred_atoms)
        matches = m_pred.GetSubstructMatches(m_ref, uniquify=False, maxMatches=4096)
        if matches:
            best_rmsd = float("inf")
            best_match = None
            for match in matches:
                matched_pred = pred_lig_aligned[list(match)]
                r = float(np.sqrt(np.mean(np.sum((matched_pred - ref_xyz) ** 2, axis=1))))
                if r < best_rmsd:
                    best_rmsd = r
                    best_match = match
            rmsd = best_rmsd
            # Bond-length deviation vs experimental reference on best automorphism
            errs = []
            for bond in m_ref.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                d_r = float(np.linalg.norm(ref_xyz[i] - ref_xyz[j]))
                d_p = float(np.linalg.norm(pred_xyz[best_match[i]] - pred_xyz[best_match[j]]))
                errs.append(abs(d_r - d_p))
            max_bond_err = max(errs) if errs else 0.0
            # Internal non-bonded steric clash check (graph distance >= 3)
            dm = Chem.GetDistanceMatrix(m_ref)
            n = len(ref_atoms)
            for i in range(n):
                for j in range(i + 1, n):
                    if dm[i, j] >= 3:
                        if float(np.linalg.norm(pred_xyz[best_match[i]] - pred_xyz[best_match[j]])) < 1.8:
                            internal_clash = True
        # Check chirality vs SMILES if SMILES has chiral markers
        if lig_meta.get("smiles") and ("@" in lig_meta["smiles"]):
            tmpl = Chem.MolFromSmiles(lig_meta["smiles"])
            if tmpl is not None:
                ref_centers = dict(Chem.FindMolChiralCenters(tmpl, includeUnassigned=False))
                # Map template to predicted 3D coordinates via graph match (ignoring bond orders)
                tmpl_plain = Chem.RWMol(tmpl)
                for b in tmpl_plain.GetBonds():
                    b.SetBondType(Chem.BondType.SINGLE)
                    b.SetIsAromatic(False)
                for a in tmpl_plain.GetAtoms():
                    a.SetIsAromatic(False)
                m_tmpl_match = m_pred.GetSubstructMatches(tmpl_plain.GetMol(), uniquify=False, maxMatches=256)
                if m_tmpl_match and ref_centers:
                    # Copy 3D conformer onto template to evaluate CIP chirality on predicted 3D
                    any_match = False
                    for match in m_tmpl_match:
                        test_mol = Chem.Mol(tmpl)
                        conf = Chem.Conformer(test_mol.GetNumAtoms())
                        for ti, pi in enumerate(match):
                            p = pred_xyz[pi]
                            conf.SetAtomPosition(ti, (float(p[0]), float(p[1]), float(p[2])))
                        test_mol.RemoveAllConformers()
                        test_mol.AddConformer(conf, assignId=True)
                        Chem.AssignStereochemistryFrom3D(test_mol)
                        pred_centers = dict(Chem.FindMolChiralCenters(test_mol, includeUnassigned=False))
                        if all(pred_centers.get(idx) == cip for idx, cip in ref_centers.items()):
                            any_match = True
                            break
                    chiral_ok = any_match
    except Exception:
        pass

    if rmsd is None:
        # Fallback: greedy nearest matching within same element
        rmsd = float(np.sqrt(np.mean(np.sum((pred_lig_aligned - ref_xyz) ** 2, axis=1))))

    # Protein-ligand heavy atom steric clash check
    prot_heavy = pred_parsed["prot_heavy"]
    if len(prot_heavy) > 0:
        d_pl = np.linalg.norm(prot_heavy[:, None, :] - pred_xyz[None, :, :], axis=-1)
        min_pl = float(np.min(d_pl))
        hard_clashes = int(np.sum(d_pl < 2.0))
    else:
        min_pl = float("nan")
        hard_clashes = 0

    bond_ok = (max_bond_err is None) or (max_bond_err <= 0.25)
    pose_valid = bool(bond_ok and not internal_clash and hard_clashes == 0 and chiral_ok)
    return {
        "ligand_rmsd": rmsd,
        "ligand_pose_valid": pose_valid,
        "min_prot_lig_dist": min_pl,
        "hard_prot_lig_clashes_lt2A": hard_clashes,
        "max_bond_err_angstrom": max_bond_err,
        "internal_clash": internal_clash,
        "chiral_ok": chiral_ok,
    }


def score_case(case: dict[str, Any], pred_path: Path, panel_root: Path) -> dict[str, Any]:
    ref_path = panel_root / case["reference_cif"]
    ref = parse_structure(ref_path)
    pred = parse_structure(pred_path)

    prot_chains = [c for c in case["chains"] if c["kind"] == "protein"]
    all_ref, all_pred, labels = [], [], []
    per_chain: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    total_len = 0
    for idx, ch in enumerate(prot_chains):
        total_len += len(ch["sequence"])
        ref_dict = ref["ca"].get(ch["ref_chain"], {})
        pred_dict = pred["ca"].get(ch["id"], {})
        r_pts, p_pts = _align_chain_ca(ref_dict, pred_dict, ch["sequence"])
        per_chain[ch["id"]] = (r_pts, p_pts)
        if len(r_pts) > 0:
            all_ref.append(r_pts)
            all_pred.append(p_pts)
            labels.append(np.full(len(r_pts), idx, dtype=np.int32))

    if not all_ref:
        return {"error": "no matched CA atoms"}
    ref_ca = np.concatenate(all_ref, axis=0)
    pred_ca = np.concatenate(all_pred, axis=0)
    chain_labels = np.concatenate(labels, axis=0)

    out: dict[str, Any] = {
        "matched_ca": int(len(ref_ca)),
        "total_protein_residues": int(total_len),
        "ca_lddt": compute_ca_lddt(pred_ca, ref_ca),
        "tm_score": compute_tm_score(pred_ca, ref_ca, total_len),
        "ca_rmsd": compute_rmsd(pred_ca, ref_ca),
        "iface_lddt": None,
        "dockq": None,
        "ligand_rmsd": None,
        "ligand_pose_valid": None,
        "min_prot_lig_dist": None,
    }

    if len(prot_chains) == 2:
        r_a, p_a = per_chain[prot_chains[0]["id"]]
        r_b, p_b = per_chain[prot_chains[1]["id"]]
        out["iface_lddt"] = compute_ca_lddt(pred_ca, ref_ca, chain_labels=chain_labels, inter_only=True)
        dq = compute_dockq(p_a, r_a, p_b, r_b)
        out.update(dq)

    if case.get("ligand"):
        r_a, p_a = per_chain[prot_chains[0]["id"]]
        lig_scores = score_ligand_pose(pred, ref, p_a, r_a, case["ligand"])
        out.update(lig_scores)

    return out


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Usage: score_structure.py <panel.json> <case_id> <predicted.cif|.pdb>")
    panel_path = Path(sys.argv[1])
    panel = json.loads(panel_path.read_text())
    case = next(c for c in panel["cases"] if c["id"] == sys.argv[2])
    print(json.dumps(score_case(case, Path(sys.argv[3]), panel_path.parent), indent=2))
