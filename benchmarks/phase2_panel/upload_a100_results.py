#!/usr/bin/env python3
"""Sync scored A100 benchmark JSONs into shared Qualia table C-47d44ed879e3."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import qualia

PANEL_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = PANEL_DIR / "a100_results"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--table-id", type=str, default=None)
    parser.add_argument(
        "--patch-existing",
        action="store_true",
        help="Patch existing rows whose disk JSON differs from the shared table.",
    )
    parser.add_argument(
        "--submit-final-count",
        action="store_true",
        help="Submit total row count in the shared table to declared variable benchmark_rows_written.",
    )
    args = parser.parse_args()

    meta = json.loads((PANEL_DIR / "table_meta.json").read_text())
    table_id = args.table_id or meta["table_id"]
    expected_cols = meta["columns"]

    tbl = qualia.table(table_id=table_id)
    snap = await tbl.read()
    existing_by_id: dict[str, dict[str, Any]] = {}
    for r in snap.get("rows", []):
        rid = r.get("_row_id") or r.get("row_id")
        if not rid:
            rid = f"{r['config']}:{r['run_mode']}:{r['target']}:s{r['seed']}:n{r['diffusion_samples']}"
        existing_by_id[str(rid)] = r

    new_row_ids: list[str] = []
    new_rows: list[dict[str, Any]] = []
    patch_row_ids: list[str] = []
    patch_rows: list[dict[str, Any]] = []
    for path in sorted(args.results_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if "row_id" not in payload or "row" not in payload:
            continue
        rid = str(payload["row_id"])
        row = {col: payload["row"].get(col) for col in expected_cols}
        if rid not in existing_by_id:
            new_row_ids.append(rid)
            new_rows.append(row)
        elif args.patch_existing:
            cur = {col: existing_by_id[rid].get(col) for col in expected_cols}
            if cur != row:
                patch_row_ids.append(rid)
                patch_rows.append(row)

    if new_rows:
        receipt = await tbl.write(new_rows, row_ids=new_row_ids)
        print(f"Wrote {len(new_rows)} new row(s) to {table_id}: {receipt}")
    else:
        print(f"No new rows to write (already have {len(existing_by_id)} rows in {table_id}).")

    if patch_rows:
        receipt = await tbl.write(patch_rows, mode="patch", row_ids=patch_row_ids)
        print(f"Patched {len(patch_rows)} updated row(s) in {table_id}: {receipt}")

    final_snap = await tbl.read()
    benchmark_rows_written = int(len(final_snap.get("rows", [])))
    print(f"Verified total rows in {table_id}: {benchmark_rows_written} (revision={final_snap.get('revision')})")

    if args.submit_final_count:
        sub = await qualia.submit_variable(
            variable_name="benchmark_rows_written",
            value=benchmark_rows_written,
        )
        print("submit_variable benchmark_rows_written:", sub)


if __name__ == "__main__":
    asyncio.run(main())
