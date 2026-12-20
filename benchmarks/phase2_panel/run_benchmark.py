#!/usr/bin/env python3
"""Unified GPU benchmark runner comparing Boltr vs upstream Boltz-2.2.1 on the Phase 2 panel."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import qualia

PANEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PANEL_DIR))
from score_structure import score_case  # noqa: E402


def _clean_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def materialize_yaml(case: dict[str, Any], dest: Path, panel_root: Path) -> Path:
    lines = ["version: 1", "sequences:"]
    for ch in case["chains"]:
        if ch["kind"] == "protein":
            lines.append("  - protein:")
            lines.append(f"      id: {ch['id']}")
            lines.append(f"      sequence: {ch['sequence']}")
            msa = ch.get("msa")
            if msa == "empty":
                lines.append("      msa: empty")
            elif msa:
                lines.append(f"      msa: {(panel_root / msa).resolve()}")
        elif ch["kind"] == "ligand":
            lines.append("  - ligand:")
            lines.append(f"      id: {ch['id']}")
            lines.append(f"      smiles: '{ch['smiles']}'")
    if case.get("templates"):
        lines.append("templates:")
        for t in case["templates"]:
            lines.append(f"  - cif: {(panel_root / t['cif']).resolve()}")
            if t.get("chain_id"):
                lines.append(f"    chain_id: {t['chain_id']}")
            if t.get("template_id"):
                lines.append(f"    template_id: {t['template_id']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n")
    return dest


def run_monitored(cmd: list[str], log_path: Path, env: dict[str, str], timeout: int = 3600) -> dict[str, Any]:
    """Run a command while sampling nvidia-smi peak VRAM and parsing boltr_stage_ms lines."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    peak_proc_mib = 0.0
    peak_board_mib = 0.0
    timed_out = False

    with log_path.open("wb") as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
        pids = {str(child.pid)}
        status_file = Path(f"/proc/{child.pid}/status")
        if status_file.is_file():
            for ln in status_file.read_text(errors="replace").splitlines():
                if ln.startswith("NSpid:"):
                    pids.update(ln.split()[1:])
        while True:
            rc = child.poll()
            if rc is not None:
                break
            if time.monotonic() - t0 > timeout:
                child.kill()
                child.wait()
                timed_out = True
                break
            try:
                b = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2, check=False,
                )
                for ln in b.stdout.splitlines():
                    s = ln.strip()
                    if s.isdigit():
                        peak_board_mib = max(peak_board_mib, float(s))
                p = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2, check=False,
                )
                for ln in p.stdout.splitlines():
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) == 2 and parts[0] in pids and parts[1].isdigit():
                        peak_proc_mib = max(peak_proc_mib, float(parts[1]))
            except OSError:
                pass
            time.sleep(0.15)
        exit_code = child.returncode if not timed_out else -9

    wall = time.monotonic() - t0
    text = log_path.read_text(errors="replace")
    stages: list[tuple[str, float]] = []
    for ln in text.splitlines():
        if ln.startswith("boltr_stage_ms\t"):
            parts = ln.split("\t")
            if len(parts) == 3:
                try:
                    stages.append((parts[1], float(parts[2])))
                except ValueError:
                    pass
    lower = text.lower()
    is_oom = "out of memory" in lower or "cudaerrormemoryallocation" in lower
    is_qc_fail = "all native samples failed geometry qc" in lower
    return {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "wall_seconds": wall,
        "peak_vram_mib": peak_proc_mib if peak_proc_mib > 0 else (peak_board_mib if peak_board_mib > 0 else None),
        "peak_board_vram_mib": peak_board_mib if peak_board_mib > 0 else None,
        "stages_ms": stages,
        "is_oom": is_oom,
        "is_qc_fail": is_qc_fail,
    }


def extract_stage_map(stages_ms: list[tuple[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, ms in stages_ms:
        out[name] = out.get(name, 0.0) + ms / 1000.0
    return out


def split_batch_stage_maps(stages_ms: list[tuple[str, float]], n_cases: int) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Partition a multi-record boltr_stage_ms stream into shared load timings + per-record timings."""
    shared: dict[str, float] = {}
    per_case: list[dict[str, float]] = []
    cur: dict[str, float] = {}
    for name, ms in stages_ms:
        sec = ms / 1000.0
        if name in ("checkpoint_verification", "model_construction_and_weight_load"):
            shared[name] = shared.get(name, 0.0) + sec
        else:
            if name == "features_and_collation" and cur:
                per_case.append(cur)
                cur = {}
            cur[name] = cur.get(name, 0.0) + sec
    if cur:
        per_case.append(cur)
    while len(per_case) < n_cases:
        per_case.append({})
    return shared, per_case


def find_prediction_files(engine: str, out_dir: Path, case_id: str) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    """Return (delivered_struct, raw_struct, confidence_json, qc_json)."""
    if engine == "boltr":
        rec_dir = out_dir / case_id
        # Handle both single-record out_dir/case_id and batch out_dir/case_id/case_id
        if (rec_dir / case_id).is_dir():
            rec_dir = rec_dir / case_id
        delivered = next((rec_dir / f"{case_id}_model_0.{ext}" for ext in ("cif", "pdb") if (rec_dir / f"{case_id}_model_0.{ext}").is_file()), None)
        raw = next((rec_dir / "diagnostics" / "raw" / "sample_0.pdb" for _ in [0] if (rec_dir / "diagnostics" / "raw" / "sample_0.pdb").is_file()), None)
        conf = rec_dir / f"confidence_{case_id}_model_0.json"
        qc = rec_dir / f"{case_id}_model_0.qc.json"
        return delivered, raw, conf if conf.is_file() else None, qc if qc.is_file() else None
    else:
        # Upstream boltz2: out_dir/boltz_results_<stem>/predictions/<case_id>/<case_id>_model_0.{cif,pdb}
        pred_dirs = list(out_dir.glob(f"boltz_results_*/predictions/{case_id}"))
        if not pred_dirs:
            return None, None, None, None
        rec_dir = pred_dirs[0]
        delivered = next((rec_dir / f"{case_id}_model_0.{ext}" for ext in ("cif", "pdb") if (rec_dir / f"{case_id}_model_0.{ext}").is_file()), None)
        conf = rec_dir / f"confidence_{case_id}_model_0.json"
        return delivered, None, conf if conf.is_file() else None, None


def build_row(
    args: argparse.Namespace,
    case: dict[str, Any],
    seed: int,
    run_mode: str,
    proc_info: dict[str, Any],
    stage_map: dict[str, float],
    delivered_path: Path | None,
    raw_path: Path | None,
    conf_path: Path | None,
    qc_path: Path | None,
    wall_override: float | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    row_id = f"{args.config}:{run_mode}:{case['id']}:s{seed}:n{args.diffusion_samples}"
    scores: dict[str, Any] = {}
    raw_scores: dict[str, Any] = {}
    if delivered_path is not None:
        scores = score_case(case, delivered_path, PANEL_DIR)
    if raw_path is not None:
        raw_scores = score_case(case, raw_path, PANEL_DIR)

    conf_data = json.loads(conf_path.read_text()) if conf_path else {}
    qc_data = json.loads(qc_path.read_text()) if qc_path else {}

    if proc_info["is_oom"]:
        status = "oom"
    elif proc_info["is_qc_fail"] and delivered_path is None:
        status = "qc_failed"
    elif delivered_path is not None and proc_info["exit_code"] == 0:
        status = "ok"
    elif delivered_path is not None:
        status = "ok_partial_batch"
    else:
        status = "error"

    verify_s = _clean_float(stage_map.get("checkpoint_verification"))
    model_load_s = _clean_float(stage_map.get("model_construction_and_weight_load"))
    load_s = None
    if verify_s is not None or model_load_s is not None:
        load_s = (verify_s or 0.0) + (model_load_s or 0.0)

    denoise_s = _clean_float(stage_map.get("diffusion_sampling"))
    if denoise_s is not None and stage_map.get("diffusion_conditioning") is not None:
        denoise_s = denoise_s + float(stage_map["diffusion_conditioning"])

    row = {
        "engine": args.engine,
        "config": args.config,
        "revision": args.revision,
        "target": case["id"],
        "modality": case["modality"],
        "tokens": int(case["tokens"]),
        "seed": int(seed),
        "diffusion_samples": int(args.diffusion_samples),
        "run_mode": run_mode,
        "status": status,
        "wall_seconds": _clean_float(wall_override if wall_override is not None else proc_info["wall_seconds"]),
        "load_seconds": load_s,
        "verify_seconds": verify_s,
        "trunk_seconds": _clean_float(stage_map.get("trunk")),
        "denoise_seconds": denoise_s,
        "confidence_seconds": _clean_float(stage_map.get("output_heads")),
        "peak_vram_mib": _clean_float(proc_info.get("peak_vram_mib")),
        "ca_lddt": _clean_float(scores.get("ca_lddt")),
        "ca_lddt_raw": _clean_float(raw_scores.get("ca_lddt") if raw_scores else scores.get("ca_lddt")),
        "tm_score": _clean_float(scores.get("tm_score")),
        "ca_rmsd": _clean_float(scores.get("ca_rmsd")),
        "iface_lddt": _clean_float(scores.get("iface_lddt")),
        "dockq": _clean_float(scores.get("dockq")),
        "ligand_rmsd": _clean_float(scores.get("ligand_rmsd")),
        "ligand_pose_valid": scores.get("ligand_pose_valid") if isinstance(scores.get("ligand_pose_valid"), bool) else None,
        "min_prot_lig_dist": _clean_float(scores.get("min_prot_lig_dist")),
        "confidence_score": _clean_float(conf_data.get("confidence_score")),
        "iptm": _clean_float(conf_data.get("iptm")),
        "qc_passed": qc_data.get("passed") if isinstance(qc_data.get("passed"), bool) else (True if status == "ok" and args.engine == "boltr" else (False if status == "qc_failed" else None)),
    }
    detail = {
        "row_id": row_id,
        "row": row,
        "scores": scores,
        "raw_scores": raw_scores,
        "confidence": conf_data,
        "stages_s": stage_map,
        "proc": {k: v for k, v in proc_info.items() if k != "stages_ms"},
    }
    return row_id, row, detail


def boltr_cmd(args: argparse.Namespace, input_path: Path, out_dir: Path, seed: int, preprocess_mode: str) -> list[str]:
    cmd = [
        args.boltr_bin, "predict", str(input_path),
        "--local", "--device", "cuda",
        "--checkpoint", args.checkpoint,
        "--cache-dir", args.cache_dir,
        "--output", str(out_dir),
        "--output-format", "mmcif",
        "--preprocess", preprocess_mode,
        "--recycling-steps", str(args.recycling_steps),
        "--sampling-steps", str(args.sampling_steps),
        "--diffusion-samples", str(args.diffusion_samples),
        "--max-parallel-samples", str(args.max_parallel_samples),
        "--step-scale", str(args.step_scale),
        "--seed", str(seed),
        "--max-msa-seqs", str(args.max_msa_seqs),
    ]
    if args.extra_mols_dir and preprocess_mode == "native":
        cmd += ["--extra-mols-dir", args.extra_mols_dir]
    else:
        cmd += ["--preprocess-auto-extras"]
    if args.boltz_bin:
        cmd += ["--bolt-command", args.boltz_bin]
    if args.extra_boltr_args:
        cmd += shlex.split(args.extra_boltr_args)
    return cmd


def boltz2_cmd(args: argparse.Namespace, input_path: Path, out_dir: Path, seed: int) -> list[str]:
    cmd = [
        args.boltz_bin, "predict", str(input_path),
        "--accelerator", "gpu", "--devices", "1",
        "--model", "boltz2",
        "--cache", args.cache_dir,
        "--checkpoint", args.checkpoint,
        "--out_dir", str(out_dir),
        "--output_format", "mmcif",
        "--recycling_steps", str(args.recycling_steps),
        "--sampling_steps", str(args.sampling_steps),
        "--diffusion_samples", str(args.diffusion_samples),
        "--max_parallel_samples", str(args.max_parallel_samples),
        "--step_scale", str(args.step_scale),
        "--seed", str(seed),
        "--max_msa_seqs", str(args.max_msa_seqs),
        "--num_workers", "0",
        "--preprocessing-threads", "2",
        "--override",
    ]
    if args.boltz_kernels == "off":
        cmd.append("--no_kernels")
    if args.extra_boltz_args:
        cmd += shlex.split(args.extra_boltz_args)
    return cmd


async def record_rows(table_id: str, row_ids: list[str], rows: list[dict[str, Any]]) -> None:
    tbl = qualia.table(table_id=table_id)
    receipt = await tbl.write(rows, row_ids=row_ids)
    print(f"Recorded {len(rows)} row(s) to table {table_id}: {receipt}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["boltr", "boltz2"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--boltr-bin", default="boltr")
    ap.add_argument("--boltz-bin", default="boltz")
    ap.add_argument("--extra-mols-dir", default=None)
    ap.add_argument("--boltz-kernels", choices=["on", "off"], default="off")
    ap.add_argument("--extra-boltr-args", default="")
    ap.add_argument("--extra-boltz-args", default="")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--recycling-steps", type=int, default=3)
    ap.add_argument("--sampling-steps", type=int, default=200)
    ap.add_argument("--diffusion-samples", type=int, default=1)
    ap.add_argument("--max-parallel-samples", type=int, default=1)
    ap.add_argument("--step-scale", type=float, default=1.5)
    ap.add_argument("--max-msa-seqs", type=int, default=8192)
    ap.add_argument("--run-mode", choices=["cold", "warm"], default="cold")
    ap.add_argument("--table-id", default=None)
    ap.add_argument("--skip-table", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    panel = json.loads((PANEL_DIR / "panel.json").read_text())
    all_cases = {c["id"]: c for c in panel["cases"]}
    case_ids = list(all_cases.keys()) if args.cases == "all" else [x.strip() for x in args.cases.split(",") if x.strip()]
    selected = [all_cases[cid] for cid in case_ids]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    table_id = args.table_id
    if not table_id and not args.skip_table:
        meta_file = PANEL_DIR / "table_meta.json"
        if meta_file.is_file():
            table_id = json.loads(meta_file.read_text())["table_id"]

    out_root = Path(args.out_root).resolve()
    results_dir = out_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["BOLTR_PROFILE_STAGES"] = "1"
    env["BOLTR_EVAL_RAW_SAMPLES"] = "1"
    env["BOLTR_LOCAL"] = "1"

    new_row_ids: list[str] = []
    new_rows: list[dict[str, Any]] = []

    for seed in seeds:
        if args.run_mode == "cold":
            for case in selected:
                row_id = f"{args.config}:cold:{case['id']}:s{seed}:n{args.diffusion_samples}"
                saved = results_dir / f"{row_id.replace(':', '__')}.json"
                if saved.is_file():
                    print(f"[SKIP existing] {row_id}")
                    continue
                work = out_root / "work" / f"{args.config}_cold_{case['id']}_s{seed}_n{args.diffusion_samples}"
                yaml_path = materialize_yaml(case, work / "input" / f"{case['id']}.yaml", PANEL_DIR)
                pred_out = work / "out"
                pred_out.mkdir(parents=True, exist_ok=True)
                if args.engine == "boltr":
                    prep = "native" if case["modality"] in ("monomer_empty_msa", "monomer_msa", "long_monomer", "heterodimer", "scaling_long") else "boltz"
                    cmd = boltr_cmd(args, yaml_path, pred_out, seed, prep)
                else:
                    cmd = boltz2_cmd(args, yaml_path, pred_out, seed)
                print(f"[RUN] {row_id}: {' '.join(cmd)}", flush=True)
                proc_info = run_monitored(cmd, work / "run.log", env, timeout=args.timeout)
                stage_map = extract_stage_map(proc_info["stages_ms"])
                delivered, raw, conf, qc = find_prediction_files(args.engine, pred_out, case["id"])
                rid, row, detail = build_row(args, case, seed, "cold", proc_info, stage_map, delivered, raw, conf, qc)
                saved.write_text(json.dumps(detail, indent=2) + "\n")
                print(
                    f"[DONE] {rid} status={row['status']} wall={row['wall_seconds']}s "
                    f"trunk={row['trunk_seconds']}s denoise={row['denoise_seconds']}s "
                    f"vram={row['peak_vram_mib']}MiB lddt={row['ca_lddt']} dockq={row['dockq']} lig_rmsd={row['ligand_rmsd']}",
                    flush=True,
                )
                new_row_ids.append(rid)
                new_rows.append(row)
                if table_id and not args.skip_table:
                    asyncio.run(record_rows(table_id, [rid], [row]))
        else:
            # Warm batch directory run (single process + single model load across all selected cases)
            work = out_root / "work" / f"{args.config}_warm_s{seed}_n{args.diffusion_samples}"
            batch_in = work / "inputs"
            batch_out = work / "out"
            batch_in.mkdir(parents=True, exist_ok=True)
            batch_out.mkdir(parents=True, exist_ok=True)
            ordered = sorted(selected, key=lambda c: c["id"])
            for case in ordered:
                materialize_yaml(case, batch_in / f"{case['id']}.yaml", PANEL_DIR)
            if args.engine == "boltr":
                cmd = boltr_cmd(args, batch_in, batch_out, seed, "auto")
            else:
                cmd = boltz2_cmd(args, batch_in, batch_out, seed)
            print(f"[RUN WARM BATCH] {args.config} s{seed} ({len(ordered)} cases): {' '.join(cmd)}", flush=True)
            proc_info = run_monitored(cmd, work / "run.log", env, timeout=args.timeout)
            shared_load, per_case_stages = split_batch_stage_maps(proc_info["stages_ms"], len(ordered))
            amortized_wall = proc_info["wall_seconds"] / max(len(ordered), 1)
            batch_rids, batch_rows = [], []
            for idx, case in enumerate(ordered):
                st_map = dict(per_case_stages[idx])
                if idx == 0:
                    st_map.update(shared_load)
                delivered, raw, conf, qc = find_prediction_files(args.engine, batch_out, case["id"])
                rid, row, detail = build_row(
                    args, case, seed, "warm", proc_info, st_map, delivered, raw, conf, qc, wall_override=amortized_wall
                )
                detail["batch_total_wall_seconds"] = proc_info["wall_seconds"]
                detail["batch_shared_load_s"] = shared_load
                saved = results_dir / f"{rid.replace(':', '__')}.json"
                saved.write_text(json.dumps(detail, indent=2) + "\n")
                print(
                    f"[DONE WARM] {rid} status={row['status']} amort_wall={row['wall_seconds']:.2f}s "
                    f"trunk={row['trunk_seconds']}s denoise={row['denoise_seconds']}s lddt={row['ca_lddt']}",
                    flush=True,
                )
                batch_rids.append(rid)
                batch_rows.append(row)
            if table_id and not args.skip_table and batch_rids:
                asyncio.run(record_rows(table_id, batch_rids, batch_rows))


if __name__ == "__main__":
    main()
