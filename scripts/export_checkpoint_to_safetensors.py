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
import sys
import math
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


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt", type=Path, help="Path to boltz*.ckpt")
    p.add_argument("out", type=Path, help="Output .safetensors path")
    p.add_argument(
        "--strip-prefix",
        default="",
        help="Prefix to remove from keys (e.g. 'model.')",
    )
    args = p.parse_args()

    try:
        import torch
        from safetensors.torch import save_file
    except ImportError:
        print("Install safetensors: pip install safetensors", file=sys.stderr)
        return 1

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters") if isinstance(ckpt, dict) else None
    if not hparams:
        print("Checkpoint has no hyper_parameters; refusing an architecture-unbound production export", file=sys.stderr)
        return 1
    # Do not turn unknown architecture objects into strings: that hides lost settings.
    hparams_json = json.dumps(normalize_hparams(hparams), indent=2, sort_keys=True, allow_nan=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt

    if not isinstance(sd, dict):
        print("Unexpected checkpoint format", file=sys.stderr)
        return 1

    prefix = args.strip_prefix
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(args.out))
    hp_path = args.out.with_suffix(".hparams.json")
    hp_path.write_text(hparams_json, encoding="utf-8")
    def digest(path):
        checksum = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1 << 20), b""):
                checksum.update(block)
        return checksum.hexdigest()
    manifest = {"schema_version": 1, "checkpoint_sha256": digest(args.out),
                "hparams_sha256": digest(hp_path), "hparams_file": hp_path.name,
                "source_checkpoint_sha256": digest(args.ckpt),
                "export_torch_version": torch.__version__, "strip_prefix": prefix}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(out_sd)} tensors to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
