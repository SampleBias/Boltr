"""Generate small CPU reference tensors using the vendored Boltz modules."""
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn.functional import one_hot

from boltz.data import const
from boltz.model.modules.diffusionv2 import AtomDiffusion
from boltz.model.modules.encodersv2 import get_indexing_matrix, single_to_keys
from boltz.model.modules.trunkv2 import TemplateV2Module

FIXTURES = Path(__file__).resolve().parents[1] / "boltr-backend-tch/tests/fixtures"


def activate_residuals(model):
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.weight.count_nonzero() == 0:
            torch.nn.init.xavier_uniform_(module.weight, gain=0.5)


def save(relative_path, model, tensors):
    data = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    data.update({f"golden.{k}": v.clone().contiguous() for k, v in tensors.items()})
    path = FIXTURES / relative_path
    path.parent.mkdir(exist_ok=True)
    save_file(data, str(path))


def template():
    model = TemplateV2Module(16, 8, 1, dropout=0, pairwise_head_width=4, pairwise_num_heads=2).eval()
    activate_residuals(model)
    shape = (1, 3, 5)
    xyz = torch.randn(*shape, 3) * 8
    mask = torch.tensor([[[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [0, 0, 0, 0, 0]]]).float()
    f = dict(template_restype=one_hot(torch.randint(const.num_tokens, shape), const.num_tokens).float(),
             template_frame_rot=torch.linalg.qr(torch.randn(*shape, 3, 3)).Q,
             template_frame_t=xyz.clone(), template_ca=xyz, template_cb=xyz + torch.randn_like(xyz),
             template_mask_frame=mask, template_mask_cb=mask.roll(1, -1), template_mask=mask,
             visibility_ids=torch.tensor([[[0, 0, 1, 1, 2]]]).expand(shape))
    z = torch.randn(1, 5, 5, 16)
    pad = torch.tensor([[1, 1, 1, 1, 0]]).float()
    pair = pad[:, :, None] * pad[:, None, :]
    bias = model(z, f, pair)
    assert bias.abs().max() > 0.01
    save("template_golden/template_module_golden.safetensors", model, dict(f, z=z, pair=pair, bias=bias))


def diffusion():
    model = AtomDiffusion(dict(token_s=16, atom_s=16, atoms_per_window_queries=4,
                               atoms_per_window_keys=8, dim_fourier=8, atom_encoder_depth=1,
                               atom_encoder_heads=2, token_transformer_depth=1, token_transformer_heads=2,
                               atom_decoder_depth=1, atom_decoder_heads=2, conditioning_transition_layers=1)).eval()
    activate_residuals(model)
    index = get_indexing_matrix(2, 4, 8, "cpu")
    cond = dict(q=torch.randn(1, 8, 16), c=torch.randn(1, 8, 16),
                atom_enc_bias=torch.randn(1, 2, 4, 8, 2), atom_dec_bias=torch.randn(1, 2, 4, 8, 2),
                token_trans_bias=torch.randn(1, 3, 3, 2))
    feats = dict(ref_pos=torch.zeros(1, 8, 3), token_pad_mask=torch.tensor([[1., 1., 0.]]),
                 atom_pad_mask=torch.tensor([[1., 1., 1., 1., 1., 1., 0., 0.]]),
                 atom_to_token=one_hot(torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2]]), 3).float())
    inputs, trunk = torch.randn(1, 3, 16), torch.randn(1, 3, 16)
    conditioning = dict(cond, to_keys=partial(single_to_keys, indexing_matrix=index, W=4, H=8))
    network = dict(s_inputs=inputs, s_trunk=trunk, diffusion_conditioning=conditioning, feats=feats)
    # Run one interior sampler step, retaining the augmented, noisy input for replay in Rust.
    sigmas = torch.tensor([2.5, 1.75])
    with patch.object(model, "sample_schedule", return_value=sigmas), patch.object(
        model, "preconditioned_network_forward", wraps=model.preconditioned_network_forward
    ) as forward:
        sample = model.sample(feats["atom_pad_mask"], num_sampling_steps=1,
                              steering_args=dict(fk_steering=False, physical_guidance_update=False,
                                                 contact_guidance_update=False), **network)
    forward.assert_called_once()
    xyz, t_hat = forward.call_args.args
    sigma = torch.tensor([t_hat])
    expected = model.preconditioned_network_forward(xyz, sigma, network)
    next_coords = sample["sample_atom_coords"]
    assert (expected - model.c_skip(sigma) * xyz).abs().max() > 0.01
    assert not torch.allclose(next_coords, expected)
    save("diffusion_golden/diffusion_step_golden.safetensors", model,
         dict(cond, **feats, indexing_matrix=index, coords=xyz, sigma=sigma, inputs=inputs, trunk=trunk,
              denoised=expected, next_sigma=sigmas[1], next_coords=next_coords))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        np.random.seed(122)  # SciPy initializes the reference model's truncated-normal weights.
        torch.manual_seed(122)
        template()
        np.random.seed(123)
        torch.manual_seed(123)
        diffusion()
