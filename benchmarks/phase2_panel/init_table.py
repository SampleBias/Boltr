#!/usr/bin/env python3
"""Create the shared Qualia comparison table for Phase 2 A100 benchmarks (run once)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import qualia

COLUMNS = [
    {"name": "engine", "type": "str", "nullable": False},
    {"name": "config", "type": "str", "nullable": False},
    {"name": "revision", "type": "str", "nullable": False},
    {"name": "target", "type": "str", "nullable": False},
    {"name": "modality", "type": "str", "nullable": False},
    {"name": "tokens", "type": "int", "nullable": False},
    {"name": "seed", "type": "int", "nullable": False},
    {"name": "diffusion_samples", "type": "int", "nullable": False},
    {"name": "run_mode", "type": "str", "nullable": False},
    {"name": "status", "type": "str", "nullable": False},
    {"name": "wall_seconds", "type": "float", "nullable": True},
    {"name": "load_seconds", "type": "float", "nullable": True},
    {"name": "verify_seconds", "type": "float", "nullable": True},
    {"name": "trunk_seconds", "type": "float", "nullable": True},
    {"name": "denoise_seconds", "type": "float", "nullable": True},
    {"name": "confidence_seconds", "type": "float", "nullable": True},
    {"name": "peak_vram_mib", "type": "float", "nullable": True},
    {"name": "ca_lddt", "type": "float", "nullable": True},
    {"name": "ca_lddt_raw", "type": "float", "nullable": True},
    {"name": "tm_score", "type": "float", "nullable": True},
    {"name": "ca_rmsd", "type": "float", "nullable": True},
    {"name": "iface_lddt", "type": "float", "nullable": True},
    {"name": "dockq", "type": "float", "nullable": True},
    {"name": "ligand_rmsd", "type": "float", "nullable": True},
    {"name": "ligand_pose_valid", "type": "bool", "nullable": True},
    {"name": "min_prot_lig_dist", "type": "float", "nullable": True},
    {"name": "confidence_score", "type": "float", "nullable": True},
    {"name": "iptm", "type": "float", "nullable": True},
    {"name": "qc_passed", "type": "bool", "nullable": True},
]


async def main() -> None:
    meta_path = Path("benchmarks/phase2_panel/table_meta.json")
    if meta_path.exists():
        print("Table already exists:", meta_path.read_text())
        return
    tbl = await qualia.Table.create(
        title="Phase 2 A100 benchmarks: Boltr vs Boltz-2",
        columns=COLUMNS,
    )
    meta = {"table_id": tbl.table_id, "columns": [c["name"] for c in COLUMNS]}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print("Created shared table:", meta["table_id"])


if __name__ == "__main__":
    asyncio.run(main())
