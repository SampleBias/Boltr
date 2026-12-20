#!/usr/bin/env python3
"""Analyze shared A100 benchmark table C-47d44ed879e3 and render consistent comparison figures."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qualia
from qualia import colors

PANEL_DIR = Path(__file__).resolve().parent
FIG_DIR = PANEL_DIR / "figures"

# Semantic, workspace-consistent palette & display labels bound to meaning (never plot order).
CONFIG_META: dict[str, dict[str, Any]] = {
    "boltz2_kernels_on": {
        "label": "Boltz-2.2.1 (cuEquiv kernels)",
        "short": "Boltz-2 (cuEquiv)",
        "color": colors.theme_gray,
        "marker": "s",
        "ls": "--",
    },
    "boltz2_no_kernels": {
        "label": "Boltz-2.2.1 (--no_kernels)",
        "short": "Boltz-2 (no kern)",
        "color": colors.theme_brown,
        "marker": "D",
        "ls": ":",
    },
    "boltr_p1_fp32": {
        "label": "Boltr Phase 1 (FP32, 7/10)",
        "short": "Boltr P1 (FP32)",
        "color": colors.theme_orange,
        "marker": "^",
        "ls": "-.",
    },
    "boltr_p2_fp32": {
        "label": "Boltr Phase 2+3 (FP32 + cache)",
        "short": "Boltr P2 (FP32)",
        "color": colors.theme_blue,
        "marker": "o",
        "ls": "-",
    },
    "boltr_p2_bf16_trunk_sdpa": {
        "label": "Boltr Phase 2+3 (BF16-trunk + SDPA)",
        "short": "Boltr P2 (BF16-trunk)",
        "color": colors.theme_green,
        "marker": "P",
        "ls": "-",
    },
    "boltr_p2_bf16_sdpa": {
        "label": "Boltr Phase 2+3 (BF16 + SDPA)",
        "short": "Boltr P2 (BF16)",
        "color": colors.theme_purple,
        "marker": "*",
        "ls": "-",
    },
    "boltr_p2_bf16_trunk_sdpa_pot": {
        "label": "Boltr P2+3 (BF16-trunk + potentials)",
        "short": "Boltr P2 (+pot)",
        "color": colors.theme_red,
        "marker": "X",
        "ls": "-",
    },
    "boltz2_kernels_on_pot": {
        "label": "Boltz-2.2.1 (+potentials)",
        "short": "Boltz-2 (+pot)",
        "color": colors.theme_pink,
        "marker": "v",
        "ls": "--",
    },
    "boltr_p2_fp32_verify": {
        "label": "Boltr P2+3 (FP32 --verify-checkpoint)",
        "short": "P2 FP32 (re-hash)",
        "color": colors.theme_cyan,
        "marker": "o",
        "ls": "-",
    },
}

CORE_CONFIGS = [
    "boltz2_kernels_on",
    "boltz2_no_kernels",
    "boltr_p1_fp32",
    "boltr_p2_fp32",
    "boltr_p2_bf16_trunk_sdpa",
    "boltr_p2_bf16_sdpa",
]

TARGET_ORDER = [
    ("9smt", 127),
    ("9smt_msa", 127),
    ("9wgh", 128),
    ("9xrk", 260),
    ("9xjq", 315),
    ("33zj", 335),
    ("9scd", 340),
    ("9lvn", 502),
    ("9lvn_tmpl", 502),
    ("9sin", 857),
]


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    qualia.style(fig)
    qualia.save_figure(fig, str(FIG_DIR / f"{stem}.svg"))
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_latency_scaling(df: pd.DataFrame) -> None:
    """Panel A: Cold per-target wall time across all 10 targets sorted by tokens.
    Panel B: Warm batch amortized wall time/target for 10-case n=1 and 4-case n=5 (3 seeds)."""
    s1c = df[
        (df["seed"] == 42)
        & (df["diffusion_samples"] == 1)
        & (df["run_mode"] == "cold")
        & (df["status"] == "ok")
    ]
    s1w = df[
        (df["seed"] == 42)
        & (df["diffusion_samples"] == 1)
        & (df["run_mode"] == "warm")
        & (df["status"] == "ok")
    ]
    s5w = df[(df["diffusion_samples"] == 5) & (df["run_mode"] == "warm") & (df["status"] == "ok")]

    fig, (ax_cold, ax_warm) = plt.subplots(
        1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True
    )

    x_idx = np.arange(len(TARGET_ORDER))
    t_names = [t for t, _ in TARGET_ORDER]
    t_labels = [f"{t}\n({tok})" for t, tok in TARGET_ORDER]

    for cfg in CORE_CONFIGS:
        meta = CONFIG_META[cfg]
        csub = s1c[s1c["config"] == cfg].set_index("target")
        # Preserve NaNs so lines break honestly at failed targets (e.g. Phase 1 on ligands/templates).
        ys = np.array(
            [float(csub.loc[t, "wall_seconds"]) if t in csub.index else np.nan for t in t_names],
            dtype=float,
        )
        ax_cold.plot(
            x_idx,
            ys,
            label=meta["label"],
            color=meta["color"],
            marker=meta["marker"],
            linestyle=meta["ls"],
            linewidth=1.8,
            markersize=6.2,
            alpha=0.92,
        )

    ax_cold.set_xticks(x_idx)
    ax_cold.set_xticklabels(t_labels, fontsize=8.4)
    ax_cold.set_xlabel("Target (tokens)")
    ax_cold.set_ylabel("Cold-start wall time (s)")
    ax_cold.set_title("A. Cold-start latency per target (seed=42, n=1)")
    ax_cold.set_ylim(0, 150)
    ax_cold.grid(True, axis="y", alpha=0.25)

    # Panel B: Warm batch amortized wall time/target (draw each group's measured configs cleanly)
    n1_cfgs = [
        "boltz2_kernels_on",
        "boltz2_no_kernels",
        "boltr_p2_fp32",
        "boltr_p2_bf16_trunk_sdpa",
        "boltr_p2_bf16_sdpa",
    ]
    n5_cfgs = [
        "boltz2_kernels_on",
        "boltr_p2_fp32",
        "boltr_p2_bf16_trunk_sdpa",
        "boltr_p2_bf16_sdpa",
    ]
    groups = ["10-target batch\n(n=1, s42)", "4-target batch\n(n=5, 3 seeds)"]
    bw = 0.145

    for idx, cfg in enumerate(n1_cfgs):
        meta = CONFIG_META[cfg]
        val = float(s1w[s1w["config"] == cfg]["wall_seconds"].mean())
        xpos = 0.0 + (idx - (len(n1_cfgs) - 1) / 2.0) * bw
        ax_warm.bar(xpos, val, width=bw * 0.86, color=meta["color"])
        ax_warm.text(xpos, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6)

    for idx, cfg in enumerate(n5_cfgs):
        meta = CONFIG_META[cfg]
        c5 = s5w[(s5w["config"] == cfg) & (s5w["target"] == "9smt")]
        val = float(c5["wall_seconds"].mean())
        err = float(c5["wall_seconds"].std()) if len(c5) > 1 else 0.0
        xpos = 1.0 + (idx - (len(n5_cfgs) - 1) / 2.0) * bw
        ax_warm.bar(xpos, val, width=bw * 0.86, yerr=err, capsize=2.5, color=meta["color"])
        ax_warm.text(xpos, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6)

    ax_warm.set_xticks([0.0, 1.0])
    ax_warm.set_xticklabels(groups, fontsize=9)
    ax_warm.set_xlim(-0.55, 1.55)
    ax_warm.set_ylabel("Amortized warm wall time (s / target)")
    ax_warm.set_title("B. Warm directory-batch throughput")
    ax_warm.set_ylim(0, 44)
    ax_warm.grid(True, axis="y", alpha=0.25)

    handles, labels = ax_cold.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle("A100 80 GB Latency: Boltr Phase 1 & Phase 2+3 vs Upstream Boltz-2.2.1")
    _save_fig(fig, "a100_latency_scaling")


def plot_stage_breakdown(df: pd.DataFrame) -> None:
    """Stacked cold-start stage breakdown across 4 representative sequence lengths."""
    s1 = df[
        (df["seed"] == 42)
        & (df["diffusion_samples"] == 1)
        & (df["run_mode"] == "cold")
        & (df["engine"] == "boltr")
        & (df["status"] == "ok")
    ]
    panels = [
        ("9smt", 127, ["boltr_p1_fp32", "boltr_p2_fp32_verify", "boltr_p2_fp32", "boltr_p2_bf16_trunk_sdpa", "boltr_p2_bf16_sdpa"]),
        ("9scd", 340, ["boltr_p1_fp32", "boltr_p2_fp32", "boltr_p2_bf16_trunk_sdpa", "boltr_p2_bf16_sdpa"]),
        ("9lvn", 502, ["boltr_p1_fp32", "boltr_p2_fp32", "boltr_p2_bf16_trunk_sdpa", "boltr_p2_bf16_sdpa"]),
        ("9sin", 857, ["boltr_p1_fp32", "boltr_p2_fp32", "boltr_p2_bf16_trunk_sdpa", "boltr_p2_bf16_sdpa"]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13.8, 4.4), constrained_layout=True)
    stage_defs = [
        ("verify_seconds", "Verify SHA-256", colors.theme_red),
        ("load_only", "Model load", colors.theme_orange),
        ("trunk_seconds", "Trunk (3 recycles)", colors.theme_blue),
        ("denoise_seconds", "Diffusion (200 steps)", colors.theme_green),
        ("confidence_seconds", "Confidence heads", colors.theme_purple),
    ]

    short_labels = {
        "boltr_p1_fp32": "P1 FP32",
        "boltr_p2_fp32_verify": "P2 FP32\n(re-hash)",
        "boltr_p2_fp32": "P2 FP32\n(cached)",
        "boltr_p2_bf16_trunk_sdpa": "P2 BF16\ntrunk",
        "boltr_p2_bf16_sdpa": "P2 BF16\nfull",
    }

    for ax, (tgt, tok, cfgs) in zip(axes, panels):
        tsub = s1[s1["target"] == tgt]
        x = np.arange(len(cfgs))
        bottom = np.zeros(len(cfgs))
        for key, lbl, col in stage_defs:
            vals = []
            for cfg in cfgs:
                row = tsub[tsub["config"] == cfg]
                if row.empty:
                    vals.append(0.0)
                elif key == "load_only":
                    tot = float(row["load_seconds"].iloc[0] or 0.0)
                    ver = float(row["verify_seconds"].iloc[0] or 0.0)
                    vals.append(max(0.0, tot - ver))
                else:
                    vals.append(float(row[key].iloc[0] or 0.0))
            vals_arr = np.array(vals)
            ax.bar(x, vals_arr, bottom=bottom, width=0.58, label=lbl, color=col)
            bottom += vals_arr

        for xi, tot in zip(x, bottom):
            ax.text(xi, tot + max(bottom) * 0.018, f"{tot:.1f}s", ha="center", va="bottom", fontsize=7.8)

        ax.set_title(f"{tgt} ({tok} tok)")
        ax.set_xticks(x)
        ax.set_xticklabels([short_labels[c] for c in cfgs], fontsize=7.5)
        ax.set_ylim(0, max(bottom) * 1.15)
        ax.grid(True, axis="y", alpha=0.25)

    axes[0].set_ylabel("Measured stage time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8.8)
    fig.suptitle("Boltr Cold-Start Stage Breakdown on A100 80 GB (Receipt Cache + BF16/SDPA Impact)")
    _save_fig(fig, "a100_stage_breakdown")


def plot_accuracy_comparison(df: pd.DataFrame) -> None:
    """Panel A: Per-target Cα-lDDT across all 10 post-cutoff targets (seed=42, n=1).
    Panel B: 3-seed n=5 multi-sample accuracy (mean ± SD) on 4 core targets + 9scd DockQ."""
    s1 = df[
        (df["seed"] == 42)
        & (df["diffusion_samples"] == 1)
        & (df["run_mode"] == "cold")
        & (df["status"] == "ok")
    ]
    s5 = df[(df["diffusion_samples"] == 5) & (df["run_mode"] == "warm") & (df["status"] == "ok")]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True
    )

    cfgs_a = [
        "boltz2_kernels_on",
        "boltr_p1_fp32",
        "boltr_p2_fp32",
        "boltr_p2_bf16_trunk_sdpa",
        "boltr_p2_bf16_sdpa",
    ]
    t_names = [t for t, _ in TARGET_ORDER]
    x = np.arange(len(t_names))
    w = 0.72 / len(cfgs_a)

    for idx, cfg in enumerate(cfgs_a):
        meta = CONFIG_META[cfg]
        csub = s1[s1["config"] == cfg].set_index("target")
        vals = [float(csub.loc[t, "ca_lddt"]) if t in csub.index else np.nan for t in t_names]
        offs = (idx - (len(cfgs_a) - 1) / 2.0) * w
        ax_a.bar(x + offs, vals, width=w * 0.88, label=meta["label"], color=meta["color"])
        if cfg == "boltr_p1_fp32":
            for xi, v in zip(x, vals):
                if not np.isfinite(v):
                    ax_a.text(
                        xi + offs,
                        0.03,
                        "×",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color=meta["color"],
                        fontweight="bold",
                    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(t_names, rotation=24, ha="right", fontsize=8.5)
    ax_a.set_ylabel("Cα-lDDT (0–1)")
    ax_a.set_ylim(0, 1.05)
    ax_a.set_title("A. Per-target Cα-lDDT across all 10 targets (s42, n=1)")
    ax_a.grid(True, axis="y", alpha=0.25)

    # Panel B: 3-seed n=5 mean ± SD on 4 targets + 9scd DockQ
    metrics_b = [
        ("9smt", "ca_lddt", "9smt\nCα-lDDT"),
        ("9wgh", "ca_lddt", "9wgh\nCα-lDDT"),
        ("9scd", "ca_lddt", "9scd\nCα-lDDT"),
        ("9scd", "dockq", "9scd\nDockQ"),
        ("9xrk", "ca_lddt", "9xrk\nCα-lDDT"),
    ]
    cfgs_b = [
        "boltz2_kernels_on",
        "boltr_p2_fp32",
        "boltr_p2_bf16_trunk_sdpa",
        "boltr_p2_bf16_sdpa",
    ]
    xb = np.arange(len(metrics_b))
    wb = 0.78 / len(cfgs_b)

    for idx, cfg in enumerate(cfgs_b):
        meta = CONFIG_META[cfg]
        means, sds = [], []
        for tgt, col, _ in metrics_b:
            sub = s5[(s5["config"] == cfg) & (s5["target"] == tgt)][col].dropna()
            means.append(float(sub.mean()) if not sub.empty else np.nan)
            sds.append(float(sub.std()) if len(sub) > 1 else 0.0)
        offs = (idx - (len(cfgs_b) - 1) / 2.0) * wb
        ax_b.bar(
            xb + offs,
            means,
            yerr=sds,
            capsize=2.5,
            width=wb * 0.88,
            color=meta["color"],
            label=meta["short"],
        )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([m[2] for m in metrics_b], fontsize=8.5)
    ax_b.set_ylabel("Score (0–1, mean ± SD over 3 seeds)")
    ax_b.set_ylim(0, 1.05)
    ax_b.set_title("B. Multi-seed accuracy (3 seeds × 5 samples, warm)")
    ax_b.grid(True, axis="y", alpha=0.25)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle("Structure & Interface Accuracy on Post-Cutoff Targets (A100 80 GB)")
    _save_fig(fig, "a100_accuracy_comparison")


def plot_vram_and_ligand(df: pd.DataFrame) -> None:
    """Panel A: Peak GPU VRAM across single-target sizes + 10-case warm batch peak.
    Panel B: Ligand heavy-atom RMSD (9xrk 3-seed n=5 & 9xjq n=1, with/without potentials)."""
    s1c = df[
        (df["seed"] == 42)
        & (df["diffusion_samples"] == 1)
        & (df["run_mode"] == "cold")
        & (df["status"] == "ok")
    ]
    s1w = df[
        (df["seed"] == 42)
        & (df["diffusion_samples"] == 1)
        & (df["run_mode"] == "warm")
        & (df["status"].isin(["ok", "ok_partial_batch"]))
    ]
    s5w = df[(df["diffusion_samples"] == 5) & (df["run_mode"] == "warm") & (df["status"] == "ok")]

    fig, (ax_vram, ax_lig) = plt.subplots(
        1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.3, 1.0]}, constrained_layout=True
    )

    # Panel A: Peak VRAM on representative sizes + 10-case warm batch peak
    vram_slots = [
        ("9smt\n(127)", "cold", "9smt"),
        ("9xjq\n(315, lig)", "cold", "9xjq"),
        ("9scd\n(340, dim)", "cold", "9scd"),
        ("9lvn\n(502)", "cold", "9lvn"),
        ("9sin\n(857)", "cold", "9sin"),
        ("10-case\nwarm batch", "warm", "9sin"),
    ]
    v_cfgs = [
        "boltz2_kernels_on",
        "boltr_p1_fp32",
        "boltr_p2_fp32",
        "boltr_p2_bf16_trunk_sdpa",
        "boltr_p2_bf16_sdpa",
    ]
    xv = np.arange(len(vram_slots))
    wv = 0.78 / len(v_cfgs)

    for idx, cfg in enumerate(v_cfgs):
        meta = CONFIG_META[cfg]
        vals = []
        for _, mode, tgt in vram_slots:
            src = s1c if mode == "cold" else s1w
            r = src[(src["config"] == cfg) & (src["target"] == tgt)]
            vals.append(float(r["peak_vram_mib"].iloc[0]) / 1024.0 if not r.empty and pd.notna(r["peak_vram_mib"].iloc[0]) else np.nan)
        offs = (idx - (len(v_cfgs) - 1) / 2.0) * wv
        ax_vram.bar(xv + offs, vals, width=wv * 0.90, label=meta["label"], color=meta["color"])

    ax_vram.set_xticks(xv)
    ax_vram.set_xticklabels([s[0] for s in vram_slots], fontsize=8.4)
    ax_vram.set_ylabel("Peak GPU memory (GiB)")
    ax_vram.set_ylim(0, 32)
    ax_vram.set_title("A. Peak A100 VRAM: single targets & 10-case warm batch")
    ax_vram.grid(True, axis="y", alpha=0.25)

    # Panel B: Ligand pose RMSD (Å) on 9xrk (3-seed n=5 mean ± SD) and 9xjq (s42 n=1)
    lig_cfgs = [
        "boltz2_kernels_on",
        "boltz2_kernels_on_pot",
        "boltr_p2_fp32",
        "boltr_p2_bf16_trunk_sdpa",
        "boltr_p2_bf16_trunk_sdpa_pot",
        "boltr_p2_bf16_sdpa",
    ]
    lig_groups = ["9xrk (O5F)\n3 seeds × n=5", "9xjq (A1E0I)\ns42, n=1"]
    xl = np.arange(len(lig_groups))
    wl = 0.80 / len(lig_cfgs)

    for idx, cfg in enumerate(lig_cfgs):
        meta = CONFIG_META[cfg]
        sub_9xrk = s5w[(s5w["config"] == cfg) & (s5w["target"] == "9xrk")]["ligand_rmsd"].dropna()
        sub_9xjq = s1c[(s1c["config"] == cfg) & (s1c["target"] == "9xjq")]["ligand_rmsd"].dropna()
        means = [
            float(sub_9xrk.mean()) if not sub_9xrk.empty else np.nan,
            float(sub_9xjq.iloc[0]) if not sub_9xjq.empty else np.nan,
        ]
        sds = [
            float(sub_9xrk.std()) if len(sub_9xrk) > 1 else 0.0,
            0.0,
        ]
        offs = (idx - (len(lig_cfgs) - 1) / 2.0) * wl
        bars = ax_lig.bar(
            xl + offs,
            means,
            yerr=sds,
            capsize=2.5,
            width=wl * 0.88,
            color=meta["color"],
            label=meta["short"],
        )
        for bar, val in zip(bars, means):
            if np.isfinite(val):
                ax_lig.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 0.14,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )

    ax_lig.axhline(2.0, color=colors.theme_gray, linestyle="--", linewidth=1.2, label="2.0 Å threshold")
    ax_lig.set_xticks(xl)
    ax_lig.set_xticklabels(lig_groups, fontsize=8.8)
    ax_lig.set_xlim(-0.55, 1.55)
    ax_lig.set_ylabel("Symmetry-aware heavy-atom RMSD (Å)")
    ax_lig.set_ylim(0, 8.6)
    ax_lig.set_title("B. Ligand pose accuracy (with & without potentials)")
    ax_lig.grid(True, axis="y", alpha=0.25)
    ax_lig.legend(loc="upper left", fontsize=7.8, frameon=True, ncol=1)

    handles, labels = ax_vram.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8.6)
    fig.suptitle("A100 80 GB Peak GPU Memory and Ligand Pose Accuracy (With & Without Potentials)")
    _save_fig(fig, "a100_vram_and_ligand")


async def main() -> None:
    meta = json.loads((PANEL_DIR / "table_meta.json").read_text())
    table_id = meta["table_id"]
    tbl = qualia.table(table_id=table_id)
    snap = await tbl.read()
    rows = snap.get("rows", [])
    print(f"Loaded {len(rows)} rows from table {table_id} (revision={snap.get('revision')})")
    if not rows:
        return

    df = pd.DataFrame(rows)
    out_csv = PANEL_DIR / "a100_results" / "benchmark_table_snapshot.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    plot_latency_scaling(df)
    plot_stage_breakdown(df)
    plot_accuracy_comparison(df)
    plot_vram_and_ligand(df)
    print(f"Saved 4 SVG+PNG figure pairs to {FIG_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
