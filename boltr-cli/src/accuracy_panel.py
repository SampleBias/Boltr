"""Run the two-case CUDA smoke panel on the worker or rescore its saved structures."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Low-cost smoke settings shared with the historical pilot.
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


def score_raw(case, folder):
    debug = folder / f'{case["id"]}_native_predict_debug.json'
    if not debug.is_file():
        return []
    samples = []
    seen = set()
    for row in json.loads(debug.read_text())["samples"]:
        idx = row["sample"]
        relative = f"diagnostics/raw/sample_{idx}.pdb"
        if type(idx) is not int or idx < 0 or idx in seen or row.get("raw_pdb") != relative:
            raise ValueError("invalid or missing raw sample linkage")
        seen.add(idx)
        pdb = folder / relative
        samples.append({
            "sample": idx, "raw_pdb": relative, "prediction_sha256": sha256(pdb),
            **score_ca(case["ca"], read_ca(pdb, case["sequence"])),
            **{field: row[field] for field in ("ranking_score", "qc_passed_before_relax",
               "qc_passed_after_relax", "relaxation_attempted", "relaxation_max_displacement_angstrom")},
        })
    return samples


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
        peak_gpu_mib, peak_board_mib = {}, {}
        if env.get("BOLTR_PROFILE_STAGES") == "1":
            # NVML can expose host PIDs in a container. Compare namespace aliases when available.
            pids = {str(child.pid)}
            status_path = Path(f"/proc/{child.pid}/status")
            if status_path.is_file():
                for line in status_path.read_text().splitlines():
                    if line.startswith("NSpid:"):
                        pids.update(line.split()[1:])
            while True:
                done, status, usage = os.wait4(child.pid, os.WNOHANG)
                if done:
                    break
                try:
                    board = subprocess.run(
                        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=3, check=True)
                    for line in board.stdout.splitlines():
                        fields = [v.strip() for v in line.split(",")]
                        if len(fields) == 2 and fields[1].isdigit():
                            peak_board_mib[fields[0]] = max(peak_board_mib.get(fields[0], 0), int(fields[1]))
                    probe = subprocess.run(
                        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=3, check=True)
                    for line in probe.stdout.splitlines():
                        fields = [v.strip() for v in line.split(",")]
                        if len(fields) == 3 and fields[0] in pids and fields[2].isdigit():
                            peak_gpu_mib[fields[1]] = max(peak_gpu_mib.get(fields[1], 0), int(fields[2]))
                except (OSError, subprocess.SubprocessError):
                    pass
                time.sleep(0.2)
        else:
            _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        # Linux reports KiB, macOS reports bytes.
        rss = usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024
        result = {"exit_code": child.returncode, "wall_seconds": time.monotonic() - start, "peak_rss_bytes": rss}
        if env.get("BOLTR_PROFILE_STAGES") == "1":
            result["sampled_process_peak_gpu_mib"] = peak_gpu_mib or None
            result["sampled_device_peak_gpu_mib"] = peak_board_mib or None
            result["stage_times_ms"] = [
                {"stage": fields[1], "ms": float(fields[2])}
                for line in log.read_text(errors="replace").splitlines()
                if (fields := line.split("\t"))[0] == "boltr_stage_ms" and len(fields) == 3
            ]
        return result


def run_case(settings, case, root, env, checkpoint_hash):
    recycles, steps = settings["recycling_steps"], settings["sampling_steps"]
    name = case["id"]
    work = root / name
    work.mkdir()
    yaml = work / f"{name}.yaml"
    yaml.write_text(f'version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {case["sequence"]}\n      msa: empty\n')
    output = work / "out"
    command = [settings["predictor"], "predict", str(yaml), "--checkpoint", settings["checkpoint"], "--seed", str(SEED)]
    if settings["engine"] == "native":
        command += ["--device", "cuda", "--output", str(output), "--output-format", "pdb",
                    "--preprocess", "native", "--recycling-steps", str(recycles), "--sampling-steps", str(steps),
                    "--diffusion-samples", "1", "--max-parallel-samples", "1", "--step-scale", str(STEP_SCALE)]
        if settings["extra_mols_dir"]:
            command += ["--extra-mols-dir", settings["extra_mols_dir"]]
        model_dir = output / name
    else:
        command += ["--accelerator", "gpu", "--devices", "1", "--model", "boltz2", "--out_dir", str(output), "--output_format", "pdb",
                    "--recycling_steps", str(recycles), "--sampling_steps", str(steps), "--diffusion_samples", "1",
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
        if settings["engine"] == "native":
            result["raw_samples"] = score_raw(case, model_dir)
            if [s["sample"] for s in result["raw_samples"]] != [0]:
                result["raw_evidence_error"] = "expected the pre-relaxation coordinates for sample 0"
        if result["exit_code"]:
            tail = log.read_text(errors="replace").strip().splitlines()[-4:]
            raise ValueError("prediction failed: " + " ".join(tail))
        if settings["engine"] == "native":
            marker = json.loads((model_dir / "boltr_predict_complete.txt").read_text())
            expected = {
                "record_id": name, "status": "predict_step_complete", "engine": "native", "structure_source": "native_diffusion",
                "checkpoint_sha256": checkpoint_hash, "seed": SEED, "step_scale": STEP_SCALE,
                "predict_args": {"recycling_steps": recycles, "sampling_steps": steps,
                                 "diffusion_samples": 1, "max_parallel_samples": 1},
            }
            if not isinstance(marker, dict):
                raise ValueError("invalid native prediction completion record")
            for key, value in expected.items():
                if marker.get(key) != value:
                    raise ValueError(f"prediction completion record differs from benchmark settings at {key}")
            if not str(marker.get("device", "")).startswith("cuda:"):
                raise ValueError("native completion record does not identify the CUDA device")
        elif "GPU available: True (cuda), used: True" not in log.read_text(errors="replace"):
            raise ValueError("upstream log does not confirm CUDA execution")
        pdb = model_dir / f"{name}_model_0.pdb"
        result.update(score_ca(case["ca"], read_ca(pdb, case["sequence"])))
        result["prediction_sha256"] = sha256(pdb)
    except (OSError, ValueError, KeyError) as exc:
        result["error"] = str(exc)
    return result


def gpu_inventory():
    if not (os.environ.get("RUNPOD_POD_ID") or os.environ.get("BOLTR_RUNPOD_WORKER") == "1"):
        raise ValueError("run the CUDA panel on the configured Runpod worker")
    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15, check=True,
    )
    rows = probe.stdout.strip().splitlines()
    if not rows:
        raise ValueError("the worker reported no GPUs")
    return rows


def runner_identity(engine, path):
    with path.open("rb") as stream:
        header = stream.read(256)
    result = {"launcher": str(path), "launcher_sha256": sha256(path)}
    if header.startswith(b"\x7fELF"):
        result["native_executable_sha256"] = result["launcher_sha256"]
    elif engine == "boltz":
        shebang = header.split(b"\n", 1)[0]
        if shebang.startswith(b"#!"):
            interpreter = Path(os.fsdecode(shebang[2:]))
            if interpreter.is_absolute() and interpreter.name.startswith("python") and interpreter.is_file():
                query = ("import importlib.metadata as m,json,sys;"
                         "print(json.dumps(dict(python=sys.version,boltz=m.version('boltz'),"
                         "torch=m.version('torch'),lightning=m.version('pytorch-lightning'))))")
                result["environment"] = json.loads(subprocess.check_output([str(interpreter), "-c", query], text=True, timeout=30))
    return result


def rescore(root, panel):
    """Read original artifacts only, including the failure denominator."""
    report = json.loads((root / "report.json").read_text())
    if report["engine"] not in ("boltz", "native"):
        raise ValueError("unknown panel engine")
    rows = report["cases"]
    if [r["id"] for r in rows] != [c["id"] for c in panel]:
        raise ValueError("incomplete or incompatible panel")
    scores = []
    for case, row in zip(panel, rows):
        name = case["id"]
        if row.get("reference_cif_sha256") != case["source_cif_sha256"]:
            raise ValueError(f"{name}: different experimental reference")
        if sha256(root / name / f"{name}.yaml") != row["input_sha256"]:
            raise ValueError(f"{name}: saved input differs from the run receipt")
        raw = []
        if row.get("raw_samples"):
            raw = score_raw(case, root / name / "out" / name)
            if raw != row["raw_samples"]:
                raise ValueError(f"{name}: raw samples differ from run receipt")
        evidence = {"raw_evidence_error": row["raw_evidence_error"]} if "raw_evidence_error" in row else {}
        if "error" in row:
            scores.append({"id": name, "error": row["error"], "lddt_ca": None, "raw_samples": raw, **evidence})
            continue
        folder = root / name / "out"
        if report["engine"] == "boltz":
            folder = folder / f"boltz_results_{name}" / "predictions"
        pdb = folder / name / f"{name}_model_0.pdb"
        if sha256(pdb) != row["prediction_sha256"]:
            raise ValueError(f"{name}: saved prediction differs from the run receipt")
        scores.append({"id": name, **score_ca(case["ca"], read_ca(pdb, case["sequence"])), "raw_samples": raw, **evidence})
    print(json.dumps(scores, indent=2, allow_nan=False))
    return all("error" not in s for s in scores) and not any("raw_evidence_error" in row for row in rows)


def run(config, panel):
    if config.get("score_existing"):
        return rescore(Path(config["output"]), panel)
    inventory = gpu_inventory()
    profile = config.get("profile", "smoke")
    config["recycling_steps"], config["sampling_steps"] = {"smoke": (RECYCLES, STEPS), "production": (3, 200)}[profile]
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
    runner = runner_identity(config["engine"], Path(config["predictor"]))
    report = {"schema_version": 3, "engine": config["engine"], "device": "cuda", "gpus": inventory, "cpu": cpu,
              "panel_members": [case["id"] for case in panel],
              "platform": platform.platform(), "seed": SEED, "threads": THREADS, "profile": profile,
              "sampling_steps": config["sampling_steps"], "recycling_steps": config["recycling_steps"],
              "diffusion_samples": 1, "step_scale": STEP_SCALE,
              "checkpoint_sha256": checkpoint_hash,
              "predictor_sha256": runner["launcher_sha256"], "runner": runner, "cases": []}
    if config["engine"] == "native":
        manifest = Path(config["checkpoint"]).with_suffix(".manifest.json")
        if manifest.is_file():
            report["checkpoint_manifest_sha256"] = sha256(manifest)
    if config["extra_mols_dir"]:
        report["chemistry_sha256"] = {p.name: sha256(p) for p in sorted(Path(config["extra_mols_dir"]).glob("*.json"))}
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS),
               OPENBLAS_NUM_THREADS=str(THREADS), BOLTR_DEVICE="cuda", BOLTR_EVAL_RAW_SAMPLES="1")
    root = Path(config["output"]).absolute()
    root.mkdir(parents=True, exist_ok=False)
    for case in panel:
        result = run_case(config, case, root, env, checkpoint_hash)
        report["cases"].append(result)
        print(case["id"], result.get("error") or f'lDDT-CA {result["lddt_ca"]:.4f}', flush=True)
        pending = root / "report.tmp"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(root / "report.json")
    return all("error" not in r and "raw_evidence_error" not in r for r in report["cases"])


if __name__ == "__main__":
    try:
        sys.exit(0 if run(json.loads(sys.argv[1]), json.loads(sys.argv[2])) else 1)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
