#!/usr/bin/env python3
"""Export a Lightning Boltz `.ckpt` state dict to Safetensors for Rust (`boltr-backend-tch`) loading.

Requires: `pip install torch safetensors numpy` (Lightning `.ckpt` unpickling also needs `omegaconf`).

Only export trusted local checkpoints: torch.load(weights_only=False) may execute
pickle code. The output hashes bind files; they do not authenticate the publisher.

Example:
  python scripts/export_checkpoint_to_safetensors.py \\
    ~/.cache/boltz/boltz2_conf.ckpt \\
    ~/.cache/boltr/boltz2_conf.safetensors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path


def normalize_hparams(value):
    """Lossless JSON-compatible tree, including OmegaConf nested inside plain dicts."""
    try:
        from omegaconf import OmegaConf
    except ImportError:
        OmegaConf = None

    def visit(node, path):
        if OmegaConf is not None and OmegaConf.is_config(node):
            node = OmegaConf.to_container(node, resolve=True)
        if node is None or isinstance(node, (str, bool, int)):
            return node
        if isinstance(node, float):
            if not math.isfinite(node):
                raise ValueError(f"{path}: nonfinite hyperparameter")
            return node
        if isinstance(node, Mapping):
            result = {}
            for key, item in node.items():
                if not isinstance(key, str):
                    raise ValueError(f"{path}: hyperparameter keys must be strings")
                result[key] = visit(item, f"{path}.{key}")
            return result
        if isinstance(node, (list, tuple)):
            return [visit(item, f"{path}[{i}]") for i, item in enumerate(node)]
        raise ValueError(f"{path}: unsupported hyperparameter type {type(node).__name__}")

    result = visit(value, "hyper_parameters")
    if not isinstance(result, dict) or not result:
        raise ValueError("hyper_parameters must be a nonempty mapping")
    for key in ("pairformer_args", "embedder_args", "msa_args", "score_model_args",
                "diffusion_process_args", "confidence_model_args", "template_args"):
        if key in result and result[key] is not None and not isinstance(result[key], dict):
            raise ValueError(f"{key} must be a mapping; refusing stringified architecture")
    return result


def remap_tensor_keys(names, prefix):
    """Refuse prefix-stripping collisions before writing any checkpoint file."""
    source_for_key = {}
    output_for_source = {}
    for name in names:
        if not isinstance(name, str):
            raise ValueError("tensor names must be strings")
        output = name[len(prefix):] if prefix and name.startswith(prefix) else name
        if not output:
            raise ValueError(f"empty tensor name after stripping {prefix!r}")
        if output in source_for_key:
            raise ValueError(f"tensor name collision: {name!r} and {source_for_key[output]!r} -> {output!r}")
        source_for_key[output] = name
        output_for_source[name] = output
    if not output_for_source:
        raise ValueError("checkpoint contains no tensors")
    return output_for_source


def digest_file(file):
    checksum = hashlib.sha256()
    for block in iter(lambda: file.read(1 << 20), b""):
        checksum.update(block)
    return checksum.hexdigest()


def digest(path):
    with path.open("rb") as file:
        return digest_file(file)


def valid_export(out, source_sha, prefix):
    hp = out.with_suffix(".hparams.json")
    try:
        manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        return (isinstance(manifest, dict) and manifest.get("schema_version") == 1
                and manifest.get("source_checkpoint_sha256") == source_sha
                and manifest.get("strip_prefix") == prefix
                and manifest.get("hparams_file") == hp.name
                and manifest.get("hparams_sha256") == digest(hp)
                and manifest.get("checkpoint_sha256") == digest(out))
    except (FileNotFoundError, ValueError, UnicodeError):
        return False


def write_export(source, out, prefix):
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError:
        raise RuntimeError("the checkpoint exporter requires torch and safetensors")

    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters") if isinstance(ckpt, dict) else None
    if not hparams:
        raise ValueError("source checkpoint requires nonempty hyper_parameters")
    # Do not turn unknown architecture objects into strings: that hides lost settings.
    hparams_json = json.dumps(normalize_hparams(hparams), indent=2, sort_keys=True, allow_nan=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt

    if not isinstance(sd, dict):
        raise ValueError("unexpected checkpoint format")

    tensors = [(k, v) for k, v in sd.items() if isinstance(v, torch.Tensor)]
    key_map = remap_tensor_keys([k for k, _ in tensors], prefix)
    out_sd = {}
    for name, v in tensors:
        k = key_map[name]
        if v.dtype in (torch.bfloat16, torch.float16):
            v = v.float()
        # Boltz/Lightning state dicts may register the same storage under two names
        # (e.g. output_projection.0.weight vs output_projection_linear.weight). safetensors
        # rejects shared storage; detach+clone gives each key its own buffer.
        out_sd[k] = v.detach().clone().contiguous()

    save_file(out_sd, str(out))
    out.with_suffix(".hparams.json").write_text(hparams_json, encoding="utf-8")
    return len(out_sd), torch.__version__


def lock_exclusively(file):
    if sys.platform == "win32":
        from msvcrt import locking, LK_NBLCK
        from time import sleep
        import errno
        while True:
            try:
                locking(file.fileno(), LK_NBLCK, 1)
                return
            except OSError as exc:
                if exc.errno != errno.EACCES:
                    raise
                sleep(0.2)
    else:
        from fcntl import flock, LOCK_EX
        flock(file, LOCK_EX)


def export_bundle(ckpt, out, prefix="", expected_source_sha=None):
    from contextlib import ExitStack

    out.parent.mkdir(parents=True, exist_ok=True)
    hp = out.with_suffix(".hparams.json")
    manifest = out.with_suffix(".manifest.json")
    if len({ckpt.resolve(), out.resolve(), hp.resolve(), manifest.resolve()}) != 4:
        raise ValueError("checkpoint source and export paths must be distinct")
    with (out.parent / f".{out.name}.lock").open("a+b") as lock:
        lock.seek(0)
        lock_exclusively(lock)
        with ckpt.open("rb") as source:
            sha = digest_file(source)
            if expected_source_sha is not None and sha != expected_source_sha:
                raise ValueError(f"source checkpoint SHA-256 mismatch for {ckpt}")
            if valid_export(out, sha, prefix):
                print(f"Reused verified export {out}")
                return
            source.seek(0)
            stage = out.parent / f".{out.name}.export-stage"
            stage.mkdir(exist_ok=True)
            with ExitStack() as cleanup:
                cleanup.callback(stage.rmdir)
                tmp_out, tmp_hp, tmp_manifest = (stage / p.name for p in (out, hp, manifest))
                for file in (tmp_out, tmp_hp, tmp_manifest):
                    cleanup.callback(file.unlink, missing_ok=True)
                count, torch_version = write_export(source, tmp_out, prefix)
                receipt = {"schema_version": 1, "checkpoint_sha256": digest(tmp_out),
                           "hparams_sha256": digest(tmp_hp), "hparams_file": hp.name,
                           "source_checkpoint_sha256": sha, "export_torch_version": torch_version,
                           "strip_prefix": prefix}
                tmp_manifest.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
                # The receipt commits the two verified files. Interrupted publication is retried.
                tmp_out.replace(out)
                tmp_hp.replace(hp)
                tmp_manifest.replace(manifest)
                print(f"Wrote {count} tensors to {out}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt", type=Path, help="Path to boltz*.ckpt")
    p.add_argument("out", type=Path, help="Output .safetensors path")
    p.add_argument(
        "--strip-prefix",
        default="",
        help="Prefix to remove from keys (e.g. 'model.')",
    )
    p.add_argument("--expected-source-sha256", help="Published SHA-256 for the trusted source checkpoint")
    args = p.parse_args()
    export_bundle(args.ckpt, args.out, args.strip_prefix, args.expected_source_sha256)
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
