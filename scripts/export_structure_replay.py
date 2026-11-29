"""Capture one pinned Boltz-2 CUDA forward for replay with released Rust weights."""
import argparse
from contextlib import ExitStack
import inspect
import sys
from unittest.mock import patch
from importlib.metadata import version
import os
from pathlib import Path

import torch
from safetensors.torch import save_file
from boltz import main as upstream
from boltz.model.models.boltz2 import Boltz2


def capture_diffusion_and_confidence(model, store, stack):
    sampler = model.structure_module
    original = sampler.sample
    lines, first = inspect.getsourcelines(original)
    # Inspect live upstream sampler state without reimplementing its update or drawing extra noise.
    def line_number(statement):
        matches = [first + i for i, line in enumerate(lines) if line.strip() == statement]
        if len(matches) != 1:
            raise RuntimeError(f"cannot locate pinned sampler statement {statement!r}")
        return matches[0]

    begin = line_number("random_R, random_tr = compute_random_augmentation(")
    noisy = line_number("atom_coords_denoised = torch.zeros_like(atom_coords_noisy)")
    advance = line_number("atom_coords = atom_coords_next")
    observed_steps = set()

    def step_trace(frame, event, arg):
        if event == "line" and frame.f_lineno in (begin, noisy, advance):
            state = frame.f_locals
            i = state["step_idx"]
            prefix = f"step_{i}."
            if frame.f_lineno == begin:
                store(prefix + "start", state["atom_coords"])
            elif frame.f_lineno == noisy:
                for key in ("random_R", "random_tr", "eps", "atom_coords_noisy"):
                    store(prefix + key, state[key])
                store(prefix + "t_hat", state["atom_coords"].new_full((1,), state["t_hat"]))
            else:
                if not torch.equal(state["atom_coords_denoised_chunk"], state["atom_coords_denoised"]):
                    raise RuntimeError("release replay requires an unsteered single-sample denoising step")
                store(prefix + "aligned_noisy", state["atom_coords_noisy"])
                store(prefix + "denoised", state["atom_coords_denoised"])
                store(prefix + "next", state["atom_coords_next"])
                observed_steps.add(i)
        return step_trace

    def trace(frame, event, arg):
        return step_trace if frame.f_code is original.__func__.__code__ else None

    def observed_sample(*args, **kwargs):
        if sys.gettrace() is not None:
            raise RuntimeError("capture requires an untraced sampler process")
        original_randn = torch.randn

        def observed_randn(*values, **kw):
            result = original_randn(*values, **kw)
            caller = sys._getframe(1)
            if caller.f_code is original.__func__.__code__:
                i = caller.f_locals.get("step_idx")
                store("initial_noise" if i is None else f"step_{i}.noise", result)
            return result

        with patch.object(torch, "randn", observed_randn):
            sys.settrace(trace)
            try:
                outputs = original(*args, **kwargs)
            finally:
                sys.settrace(None)
        if observed_steps != set(range(kwargs["num_sampling_steps"])):
            raise RuntimeError(f"incomplete diffusion capture {observed_steps}")
        return outputs

    stack.enter_context(patch.object(sampler, "sample", observed_sample))

    def conditioning(module, args, output):
        q, c, keys, enc, dec, token = output
        for name, value in (("q", q), ("c", c), ("indexing_matrix", keys.keywords["indexing_matrix"]),
                            ("atom_enc_bias", enc), ("atom_dec_bias", dec), ("token_trans_bias", token)):
            store("condition." + name, value)

    def confidence(module, args, kwargs, output):
        store("confidence.coords", kwargs["x_pred"])
        store("confidence.distogram", kwargs["pred_distogram_logits"])
        for key in ("pae_logits", "pde_logits", "plddt_logits", "resolved_logits", "pae",
                    "pde", "plddt", "complex_plddt", "complex_iplddt", "complex_pde",
                    "complex_ipde", "ptm", "iptm", "ligand_iptm", "protein_iptm"):
            store("confidence." + key, output[key])
        for chain, pairs in output["pair_chains_iptm"].items():
            for partner, value in pairs.items():
                store(f"confidence.chain_iptm.{chain}.{partner}", value)

    stack.callback(model.diffusion_conditioning.register_forward_hook(conditioning).remove)
    stack.callback(model.confidence_module.register_forward_hook(confidence, with_kwargs=True).remove)
    stack.callback(model.confidence_module.pairformer_stack.register_forward_pre_hook(
        lambda module, args, kwargs: capture_stack_input(args, kwargs, store),
        with_kwargs=True).remove)


def capture_stack_input(args, kwargs, store):
    for i, name in enumerate(("s", "z")):
        store("confidence.stack_" + name, kwargs[name] if name in kwargs else args[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not (os.environ.get("RUNPOD_POD_ID") or os.environ.get("BOLTR_RUNPOD_WORKER") == "1"):
        parser.error("run on the Runpod GPU worker")
    if version("boltz") != "2.2.1" or not torch.cuda.is_available():
        parser.error("requires boltz==2.2.1 and CUDA")
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = {}
    original = Boltz2.forward
    trainer = upstream.Trainer

    def full_precision_trainer(*values, **kwargs):
        kwargs["precision"] = "32-true"
        return trainer(*values, **kwargs)

    def store(key, tensor):
        if not tensor.is_cuda:
            raise ValueError(f"{key}: expected CUDA, observed {tensor.device}")
        fixture[key] = tensor.detach().cpu().contiguous().clone()

    def forward(model, *values, **kwargs):
        feats = kwargs["feats"] if "feats" in kwargs else values[0]
        for key, tensor in feats.items():
            if torch.is_tensor(tensor) and tensor.is_cuda:
                store("input." + key, tensor)
        handles = []
        recycle = 0

        def save_pair(module, inputs, outputs):
            nonlocal recycle
            store(f"recycle_{recycle}.s", outputs[0])
            store(f"recycle_{recycle}.z", outputs[1])
            recycle += 1

        for name in ("input_embedder", "s_init", "rel_pos"):
            handles.append(getattr(model, name).register_forward_hook(
                lambda module, inputs, output, key=name: store(key, output)))
        handles.append(model.pairformer_module.register_forward_hook(save_pair))
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            with ExitStack() as capture:
                capture_diffusion_and_confidence(model, store, capture)
                return original(model, *values, **kwargs)
        finally:
            for handle in handles:
                handle.remove()

    with patch.object(Boltz2, "forward", forward), patch.object(upstream, "Trainer", full_precision_trainer):
        upstream.predict.main(args=[
            str(args.input), "--cache", str(args.cache), "--checkpoint", str(args.checkpoint),
            "--out_dir", str(args.output), "--output_format", "pdb", "--seed", "42",
            "--accelerator", "gpu", "--devices", "1", "--model", "boltz2", "--no_kernels",
            "--num_workers", "0", "--preprocessing-threads", "1", "--recycling_steps", "1",
            "--diffusion_samples", "1", "--sampling_steps", "12", "--step_scale", "1.5",
        ], standalone_mode=False)
    required = {"input_embedder", "s_init", "rel_pos", "recycle_0.s", "recycle_1.z"}
    required.update({"initial_noise", "condition.q", "condition.indexing_matrix", "step_11.next",
                     "confidence.coords", "confidence.stack_z", "confidence.ptm"})
    if not required.issubset(fixture):
        raise RuntimeError(f"missing reference activations: {required - fixture.keys()}")
    save_file(fixture, str(args.output / "structure_replay.safetensors"),
              metadata={"boltz": version("boltz"), "precision": "float32", "device": "cuda"})
    for name, tensor in fixture.items():
        print(name, tuple(tensor.shape), tensor.dtype)


if __name__ == "__main__":
    main()
