"""Pure export contract checks; no pickle deserialization or Torch dependency."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from export_checkpoint_to_safetensors import normalize_hparams, remap_tensor_keys


class CheckpointExportTests(unittest.TestCase):
    def test_prefix_remap_preserves_unprefixed_keys_and_rejects_collisions(self):
        self.assertEqual(remap_tensor_keys(["model.a", "b"], "model."), {"model.a": "a", "b": "b"})
        for names in (["model.a", "a"], ["model."], [], [1]):
            with self.assertRaises(ValueError):
                remap_tensor_keys(names, "model.")

    def test_nested_values_remain_typed(self):
        value = {"score_model_args": {"depth": 3, "flag": True}, "training": {"schedule": (1, 2), "optional": None}}
        result = normalize_hparams(value)
        self.assertEqual(result["score_model_args"], value["score_model_args"])
        self.assertEqual(result["training"]["schedule"], [1, 2])

    def test_rejects_lossy_or_nonfinite_architecture(self):
        for value in ({}, [], {"x": object()}, {1: "value"}, {"x": float("nan")},
                      {"x": float("inf")}, {"msa_args": "{'msa_s': 64}"}):
            with self.assertRaises(ValueError):
                normalize_hparams(value)

    def test_omegaconf_nested_inside_plain_dict_is_resolved(self):
        # Test the conversion protocol, without pretending this is a real checkpoint.
        sentinel = object()
        omega = SimpleNamespace(is_config=lambda v: v is sentinel,
                                to_container=lambda v, resolve: {"num_heads": 8})
        with patch.dict("sys.modules", {"omegaconf": SimpleNamespace(OmegaConf=omega)}):
            self.assertEqual(normalize_hparams({"score_model_args": sentinel}),
                             {"score_model_args": {"num_heads": 8}})


if __name__ == "__main__":
    unittest.main()
