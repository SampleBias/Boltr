"""CPU regression panel embedded in 'boltr eval'. Requires Python 3.9+ on Unix."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Keep the pilot inexpensive enough to repeat on a developer workstation.
SEED, RECYCLES, STEPS, THREADS = 42, 1, 12, 2
STEP_SCALE = 1.5
RESIDUES = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV",
))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_ca(path, sequence):
    coords = [None] * len(sequence)
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
            continue
        if line[21:22] != "A" or line[16:17] != " " or line[26:27] != " ":
            raise ValueError("unexpected chain, alternate location, or insertion code")
        idx = int(line[22:26]) - 1
        if not 0 <= idx < len(coords) or RESIDUES.get(line[17:20]) != sequence[idx]:
            raise ValueError(f"residue identity mismatch at {idx + 1}")
        pos = tuple(float(line[start:start + 8]) for start in (30, 38, 46))
        if coords[idx] is not None or not all(map(math.isfinite, pos)):
            raise ValueError(f"duplicate or nonfinite CA at {idx + 1}")
        coords[idx] = pos
    if not any(coords):
        raise ValueError("prediction contains no matching alpha carbons")
    return coords


def score_ca(reference, predicted):
    if len(reference) != len(predicted):
        raise ValueError("reference and prediction sequence lengths differ")
    pairs = hits = 0
    for i, a in enumerate(reference):
        if a is None:
            continue
        for j in range(i):
            if reference[j] is None:
                continue
            distance = math.dist(a, reference[j])
            if distance >= 15.0:
                continue
            pairs += 1
            if predicted[i] is not None and predicted[j] is not None:
                error = abs(distance - math.dist(predicted[i], predicted[j]))
                hits += sum(error < limit for limit in (0.5, 1.0, 2.0, 4.0))
    if not pairs:
        raise ValueError("reference contains no eligible local pairs")
    return {"lddt_ca": hits / (4 * pairs), "reference_pairs": pairs,
            "reference_ca": sum(x is not None for x in reference),
            "matched_ca": sum(a is not None and b is not None for a, b in zip(reference, predicted))}


def measure(command, log, env):
    start = time.monotonic()
    with log.open("wb") as stream, subprocess.Popen(command, stdout=stream, stderr=stream, env=env) as child:
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        # Linux reports KiB, macOS reports bytes.
        rss = usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024
        return {"exit_code": child.returncode, "wall_seconds": time.monotonic() - start, "peak_rss_bytes": rss}


def run_case(settings, case, root, env, checkpoint_hash):
    name = case["id"]
    work = root / name
    work.mkdir()
    yaml = work / f"{name}.yaml"
    yaml.write_text(f'version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {case["sequence"]}\n      msa: empty\n')
    output = work / "out"
    command = [settings["predictor"], "predict", str(yaml), "--checkpoint", settings["checkpoint"], "--seed", str(SEED)]
    if settings["engine"] == "native":
        command += ["--device", "cpu", "--output", str(output), "--output-format", "pdb",
                    "--preprocess", "native", "--recycling-steps", str(RECYCLES), "--sampling-steps", str(STEPS),
                    "--diffusion-samples", "1", "--max-parallel-samples", "1", "--step-scale", str(STEP_SCALE)]
        if settings["extra_mols_dir"]:
            command += ["--extra-mols-dir", settings["extra_mols_dir"]]
        model_dir = output / name
    else:
        command += ["--accelerator", "cpu", "--model", "boltz2", "--out_dir", str(output), "--output_format", "pdb",
                    "--recycling_steps", str(RECYCLES), "--sampling_steps", str(STEPS), "--diffusion_samples", "1",
                    "--max_parallel_samples", "1", "--step_scale", str(STEP_SCALE), "--num_workers", "0",
                    "--preprocessing-threads", "1", "--no_kernels"]
        model_dir = output / f"boltz_results_{name}" / "predictions" / name
    if settings["cache_dir"]:
        command += ["--cache-dir" if settings["engine"] == "native" else "--cache", settings["cache_dir"]]
    result = {"id": name, "command": command, "input_sha256": sha256(yaml),
              "reference_cif_sha256": case["source_cif_sha256"], "lddt_ca": None}
    log = work / "predict.log"
    try:
        result.update(measure(command, log, env))
        if result["exit_code"]:
            tail = log.read_text(errors="replace").strip().splitlines()[-4:]
            raise ValueError("prediction failed: " + " ".join(tail))
        if settings["engine"] == "native":
            marker = json.loads((model_dir / "boltr_predict_complete.txt").read_text())
            expected = {
                "record_id": name, "status": "predict_step_complete", "structure_source": "native_diffusion",
                "checkpoint_sha256": checkpoint_hash, "seed": SEED, "step_scale": STEP_SCALE,
                "predict_args": {"recycling_steps": RECYCLES, "sampling_steps": STEPS,
                                 "diffusion_samples": 1, "max_parallel_samples": 1},
            }
            if not isinstance(marker, dict):
                raise ValueError("invalid native prediction completion record")
            for key, value in expected.items():
                if marker.get(key) != value:
                    raise ValueError(f"prediction completion record differs from benchmark settings at {key}")
        pdb = model_dir / f"{name}_model_0.pdb"
        result.update(score_ca(case["ca"], read_ca(pdb, case["sequence"])))
        result["prediction_sha256"] = sha256(pdb)
    except (OSError, ValueError, KeyError) as exc:
        result["error"] = str(exc)
    return result


def run(config, panel):
    if not hasattr(os, "wait4") or sys.platform not in ("linux", "darwin"):
        raise ValueError("per-prediction peak RSS measurement requires Linux or macOS")
    for key in ("checkpoint", "predictor", "extra_mols_dir", "cache_dir"):
        if config[key]:
            path = Path(config[key]).absolute()
            if not path.exists():
                raise ValueError(f"{key} does not exist: {path}")
            config[key] = str(path)
    checkpoint_hash = sha256(Path(config["checkpoint"]))
    if config["engine"] == "boltz" and config["extra_mols_dir"]:
        raise ValueError("--extra-mols-dir applies to native inference")
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    report = {"schema_version": 1, "engine": config["engine"], "device": "cpu", "cpu": cpu,
              "panel_members": [case["id"] for case in panel],
              "platform": platform.platform(), "seed": SEED, "threads": THREADS, "sampling_steps": STEPS,
              "recycling_steps": RECYCLES, "diffusion_samples": 1, "step_scale": STEP_SCALE,
              "checkpoint_sha256": checkpoint_hash,
              "predictor_sha256": sha256(Path(config["predictor"])), "cases": []}
    if config["engine"] == "native":
        manifest = Path(config["checkpoint"]).with_suffix(".manifest.json")
        if manifest.is_file():
            report["checkpoint_manifest_sha256"] = sha256(manifest)
    if config["extra_mols_dir"]:
        report["chemistry_sha256"] = {p.name: sha256(p) for p in sorted(Path(config["extra_mols_dir"]).glob("*.json"))}
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS),
               OPENBLAS_NUM_THREADS=str(THREADS), BOLTR_DEVICE="cpu", CUDA_VISIBLE_DEVICES="")
    root = Path(config["output"]).absolute()
    root.mkdir(parents=True, exist_ok=False)
    for case in panel:
        result = run_case(config, case, root, env, checkpoint_hash)
        report["cases"].append(result)
        print(case["id"], result.get("error") or f'lDDT-CA {result["lddt_ca"]:.4f}', flush=True)
        pending = root / "report.tmp"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(root / "report.json")
    return all("error" not in r for r in report["cases"])


if __name__ == "__main__":
    try:
        sys.exit(0 if run(json.loads(sys.argv[1]), json.loads(sys.argv[2])) else 1)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
