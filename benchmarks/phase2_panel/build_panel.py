#!/usr/bin/env python3
"""Build the Phase 2 multi-modality GPU benchmark panel (references, templates, YAMLs, MSAs)."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

PANEL_DIR = Path(__file__).resolve().parent
REF_DIR = PANEL_DIR / "references"
TMPL_DIR = PANEL_DIR / "templates"
MSA_DIR = PANEL_DIR / "msas"
YAML_DIR = PANEL_DIR / "inputs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def download_cif(pdb_id: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{pdb_id.lower()}.cif"
    if not out.exists():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id.upper()}.cif", out)
    return out


def fetch_entity_sequences(pdb_id: str) -> list[dict]:
    entry = get_json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}")
    n_poly = entry["rcsb_entry_info"]["polymer_entity_count_protein"]
    out = []
    for eid in range(1, n_poly + 1):
        p = get_json(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/{eid}")
        seq = p["entity_poly"]["pdbx_seq_one_letter_code_can"].replace("\n", "")
        cids = p["entity_poly"]["pdbx_strand_id"].split(",")
        out.append({"entity_id": eid, "chain_id": cids[0], "sequence": seq})
    return out


def fetch_ligand_info(pdb_id: str, comp_id: str) -> dict:
    c = get_json(f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id}")
    smiles = None
    for d in c.get("pdbx_chem_comp_descriptor", []):
        if d.get("type") == "SMILES_CANONICAL" and "OpenEye" in d.get("program", ""):
            smiles = d["descriptor"]
            break
    if not smiles:
        for d in c.get("pdbx_chem_comp_descriptor", []):
            if "SMILES" in d.get("type", ""):
                smiles = d["descriptor"]
                break
    return {
        "ccd": comp_id,
        "smiles": smiles,
        "heavy_atoms": c.get("rcsb_chem_comp_info", {}).get("atom_count_heavy"),
    }


def fetch_colabfold_a3m(sequences: dict[str, str], host: str = "https://api.colabfold.com") -> dict[str, str]:
    """Fetch unpaired ColabFold MMseqs2 A3Ms (with UniRef/env headers) for named sequences."""
    uniq: list[str] = []
    for s in sequences.values():
        if s not in uniq:
            uniq.append(s)
    query_lines = []
    for idx, seq in enumerate(uniq, start=101):
        query_lines.append(f">{idx}\n{seq}\n")
    query_body = "".join(query_lines)
    data = urllib.parse.urlencode({"q": query_body, "mode": "env"}).encode()
    headers = {"User-Agent": "boltr-benchmark/0.2"}

    # Submit ticket
    while True:
        req = urllib.request.Request(f"{host}/ticket/msa", data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            ticket = json.loads(resp.read())
        status = ticket.get("status")
        if status in ("UNKNOWN", "RATELIMIT"):
            time.sleep(6)
            continue
        if status in ("ERROR", "MAINTENANCE"):
            raise RuntimeError(f"ColabFold MSA submit failed: {ticket}")
        job_id = ticket["id"]
        break

    # Poll ticket
    while True:
        req = urllib.request.Request(f"{host}/ticket/{job_id}", headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            st = json.loads(resp.read())
        status = st.get("status")
        if status == "COMPLETE":
            break
        if status in ("ERROR", "MAINTENANCE"):
            raise RuntimeError(f"ColabFold MSA job failed: {st}")
        time.sleep(5)

    # Download tar.gz
    req = urllib.request.Request(f"{host}/result/download/{job_id}", headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        tar_bytes = resp.read()

    blocks_by_qid: dict[int, list[str]] = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.name in ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"):
                raw = tf.extractfile(member).read().decode("utf-8", errors="replace")
                for part in raw.split("\x00"):
                    part = part.strip()
                    if not part:
                        continue
                    first_line = part.splitlines()[0]
                    if first_line.startswith(">"):
                        tok = first_line[1:].split()[0]
                        if tok.isdigit():
                            qid = int(tok)
                            blocks_by_qid.setdefault(qid, []).append(part)

    # Merge uniref + env per query (removing duplicate query header on second block)
    merged: dict[str, str] = {}
    for name, seq in sequences.items():
        qid = 101 + uniq.index(seq)
        parts = blocks_by_qid.get(qid, [])
        if not parts:
            raise RuntimeError(f"Missing A3M block for {name} (qid={qid})")
        combined = [parts[0]]
        for extra in parts[1:]:
            lines = extra.splitlines()
            # Drop the repeated query (>qid + seq) at the top of the second archive
            if len(lines) >= 2 and lines[0].startswith(">"):
                combined.append("\n".join(lines[2:]))
            else:
                combined.append(extra)
        merged[name] = "\n".join(x for x in combined if x.strip()) + "\n"
    return merged


def write_yaml(path: Path, entries: list[dict], templates: list[dict] | None = None) -> None:
    lines = ["version: 1", "sequences:"]
    for item in entries:
        if item["kind"] == "protein":
            lines.append("  - protein:")
            lines.append(f"      id: {item['id']}")
            lines.append(f"      sequence: {item['sequence']}")
            if item.get("msa") is not None:
                lines.append(f"      msa: {item['msa']}")
        elif item["kind"] == "ligand":
            lines.append("  - ligand:")
            lines.append(f"      id: {item['id']}")
            lines.append(f"      smiles: '{item['smiles']}'")
    if templates:
        lines.append("templates:")
        for t in templates:
            lines.append(f"  - cif: {t['cif']}")
            if t.get("chain_id"):
                lines.append(f"    chain_id: {t['chain_id']}")
            if t.get("template_id"):
                lines.append(f"    template_id: {t['template_id']}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    TMPL_DIR.mkdir(parents=True, exist_ok=True)
    MSA_DIR.mkdir(parents=True, exist_ok=True)
    YAML_DIR.mkdir(parents=True, exist_ok=True)

    # Download experimental references and homologous template 1V0R
    pdb_ids = ["9SMT", "9WGH", "9LVN", "9SCD", "33ZJ", "9XRK", "9XJQ", "9SIN"]
    ref_paths = {pid: download_cif(pid, REF_DIR) for pid in pdb_ids}
    tmpl_1v0r = download_cif("1V0R", TMPL_DIR)

    seqs = {pid: fetch_entity_sequences(pid) for pid in pdb_ids}
    lig_9xrk = fetch_ligand_info("9XRK", "O5F")
    lig_9xjq = fetch_ligand_info("9XJQ", "A1E0I")

    # Fetch real ColabFold A3Ms once for all populated-MSA chains
    msa_requests = {
        "9smt_A": seqs["9SMT"][0]["sequence"],
        "9lvn_A": seqs["9LVN"][0]["sequence"],
        "9scd_D": seqs["9SCD"][0]["sequence"],
        "9scd_C": seqs["9SCD"][1]["sequence"],
        "33zj_C": seqs["33ZJ"][0]["sequence"],
        "33zj_B": seqs["33ZJ"][1]["sequence"],
        "9xrk_A": seqs["9XRK"][0]["sequence"],
        "9xjq_A": seqs["9XJQ"][0]["sequence"],
        "9sin_A": seqs["9SIN"][0]["sequence"],
    }
    missing = {k: v for k, v in msa_requests.items() if not (MSA_DIR / f"{k}.a3m").exists()}
    if missing:
        print(f"Fetching {len(missing)} MSAs from ColabFold MMseqs2 server...")
        fetched = fetch_colabfold_a3m(missing)
        for name, content in fetched.items():
            (MSA_DIR / f"{name}.a3m").write_text(content)
            n_rows = sum(1 for ln in content.splitlines() if ln.startswith(">"))
            print(f"  saved {name}.a3m ({n_rows} rows)")
    else:
        print("All MSAs already cached.")

    cases = [
        {
            "id": "9smt",
            "pdb_id": "9SMT",
            "modality": "monomer_empty_msa",
            "reference_cif": "references/9smt.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9SMT"]),
            "tokens": len(seqs["9SMT"][0]["sequence"]),
            "chains": [{"id": "A", "ref_chain": seqs["9SMT"][0]["chain_id"], "kind": "protein", "sequence": seqs["9SMT"][0]["sequence"], "msa": "empty"}],
        },
        {
            "id": "9wgh",
            "pdb_id": "9WGH",
            "modality": "monomer_empty_msa",
            "reference_cif": "references/9wgh.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9WGH"]),
            "tokens": len(seqs["9WGH"][0]["sequence"]),
            "chains": [{"id": "A", "ref_chain": seqs["9WGH"][0]["chain_id"], "kind": "protein", "sequence": seqs["9WGH"][0]["sequence"], "msa": "empty"}],
        },
        {
            "id": "9smt_msa",
            "pdb_id": "9SMT",
            "modality": "monomer_msa",
            "reference_cif": "references/9smt.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9SMT"]),
            "tokens": len(seqs["9SMT"][0]["sequence"]),
            "chains": [{"id": "A", "ref_chain": seqs["9SMT"][0]["chain_id"], "kind": "protein", "sequence": seqs["9SMT"][0]["sequence"], "msa": "msas/9smt_A.a3m"}],
        },
        {
            "id": "9lvn",
            "pdb_id": "9LVN",
            "modality": "long_monomer",
            "reference_cif": "references/9lvn.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9LVN"]),
            "tokens": len(seqs["9LVN"][0]["sequence"]),
            "chains": [{"id": "A", "ref_chain": seqs["9LVN"][0]["chain_id"], "kind": "protein", "sequence": seqs["9LVN"][0]["sequence"], "msa": "msas/9lvn_A.a3m"}],
        },
        {
            "id": "9lvn_tmpl",
            "pdb_id": "9LVN",
            "modality": "templated_monomer",
            "reference_cif": "references/9lvn.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9LVN"]),
            "tokens": len(seqs["9LVN"][0]["sequence"]),
            "chains": [{"id": "A", "ref_chain": seqs["9LVN"][0]["chain_id"], "kind": "protein", "sequence": seqs["9LVN"][0]["sequence"], "msa": "msas/9lvn_A.a3m"}],
            "templates": [{"cif": "templates/1v0r.cif", "chain_id": "A", "template_id": "A"}],
            "template_sha256": sha256_file(tmpl_1v0r),
        },
        {
            "id": "9scd",
            "pdb_id": "9SCD",
            "modality": "heterodimer",
            "reference_cif": "references/9scd.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9SCD"]),
            "tokens": len(seqs["9SCD"][0]["sequence"]) + len(seqs["9SCD"][1]["sequence"]),
            "chains": [
                {"id": "A", "ref_chain": seqs["9SCD"][0]["chain_id"], "kind": "protein", "sequence": seqs["9SCD"][0]["sequence"], "msa": "msas/9scd_D.a3m"},
                {"id": "B", "ref_chain": seqs["9SCD"][1]["chain_id"], "kind": "protein", "sequence": seqs["9SCD"][1]["sequence"], "msa": "msas/9scd_C.a3m"},
            ],
        },
        {
            "id": "33zj",
            "pdb_id": "33ZJ",
            "modality": "heterodimer",
            "reference_cif": "references/33zj.cif",
            "reference_cif_sha256": sha256_file(ref_paths["33ZJ"]),
            "tokens": len(seqs["33ZJ"][0]["sequence"]) + len(seqs["33ZJ"][1]["sequence"]),
            "chains": [
                {"id": "A", "ref_chain": seqs["33ZJ"][0]["chain_id"], "kind": "protein", "sequence": seqs["33ZJ"][0]["sequence"], "msa": "msas/33zj_C.a3m"},
                {"id": "B", "ref_chain": seqs["33ZJ"][1]["chain_id"], "kind": "protein", "sequence": seqs["33ZJ"][1]["sequence"], "msa": "msas/33zj_B.a3m"},
            ],
        },
        {
            "id": "9xrk",
            "pdb_id": "9XRK",
            "modality": "protein_ligand",
            "reference_cif": "references/9xrk.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9XRK"]),
            "tokens": len(seqs["9XRK"][0]["sequence"]) + lig_9xrk["heavy_atoms"],
            "ligand": lig_9xrk,
            "chains": [
                {"id": "A", "ref_chain": seqs["9XRK"][0]["chain_id"], "kind": "protein", "sequence": seqs["9XRK"][0]["sequence"], "msa": "msas/9xrk_A.a3m"},
                {"id": "L", "ref_chain": seqs["9XRK"][0]["chain_id"], "kind": "ligand", "ccd": lig_9xrk["ccd"], "smiles": lig_9xrk["smiles"]},
            ],
        },
        {
            "id": "9xjq",
            "pdb_id": "9XJQ",
            "modality": "protein_ligand",
            "reference_cif": "references/9xjq.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9XJQ"]),
            "tokens": len(seqs["9XJQ"][0]["sequence"]) + lig_9xjq["heavy_atoms"],
            "ligand": lig_9xjq,
            "chains": [
                {"id": "A", "ref_chain": seqs["9XJQ"][0]["chain_id"], "kind": "protein", "sequence": seqs["9XJQ"][0]["sequence"], "msa": "msas/9xjq_A.a3m"},
                {"id": "L", "ref_chain": seqs["9XJQ"][0]["chain_id"], "kind": "ligand", "ccd": lig_9xjq["ccd"], "smiles": lig_9xjq["smiles"]},
            ],
        },
        {
            "id": "9sin",
            "pdb_id": "9SIN",
            "modality": "scaling_long",
            "reference_cif": "references/9sin.cif",
            "reference_cif_sha256": sha256_file(ref_paths["9SIN"]),
            "tokens": len(seqs["9SIN"][0]["sequence"]),
            "chains": [{"id": "A", "ref_chain": seqs["9SIN"][0]["chain_id"], "kind": "protein", "sequence": seqs["9SIN"][0]["sequence"], "msa": "msas/9sin_A.a3m"}],
        },
    ]

    # Write manifest with relative paths; runner materializes absolute paths per workdir
    (PANEL_DIR / "panel.json").write_text(json.dumps({"schema_version": 1, "cases": cases}, indent=2) + "\n")
    print(f"Wrote panel.json with {len(cases)} cases:")
    for c in cases:
        print(f"  {c['id']:10s} ({c['modality']:18s}): {c['tokens']:4d} tokens")


if __name__ == "__main__":
    main()
