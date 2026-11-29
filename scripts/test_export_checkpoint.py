"""Pure export contract checks; no pickle deserialization or Torch dependency."""
import unittest
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from export_checkpoint_to_safetensors import digest, export_bundle, normalize_hparams, remap_tensor_keys, valid_export


class CheckpointExportTests(unittest.TestCase):
    def test_prefix_remap_preserves_unprefixed_keys_and_rejects_collisions(self):
        self.assertEqual(remap_tensor_keys(["model.a", "b"], "model."), {"model.a": "a", "b": "b"})
        for names in (["model.a", "a"], ["model."], [], [1]):
            with self.assertRaises(ValueError):
                remap_tensor_keys(names, "model.")

    def test_concurrent_first_export_reuse_corruption_and_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "released.ckpt"
            source.write_bytes(b"trusted test source")
            out = source.with_suffix(".safetensors")
            hp = out.with_suffix(".hparams.json")
            sha = digest(source)

            def writer(ckpt, stage, prefix):
                stage.write_bytes(ckpt.read() + prefix.encode())
                stage.with_suffix(".hparams.json").write_text('{"depth":1}')
                return 1, "test"

            with patch("export_checkpoint_to_safetensors.write_export", side_effect=writer) as export:
                with ThreadPoolExecutor(2) as pool:
                    list(pool.map(lambda _: export_bundle(source, out, "", sha), range(2)))
                self.assertEqual(export.call_count, 1)
                self.assertTrue(valid_export(out, sha, ""))
                export_bundle(source, out, "", sha)
                self.assertEqual(export.call_count, 1)
                hp.write_text("corrupt")
                export_bundle(source, out, "", sha)
                self.assertEqual(export.call_count, 2)
                out.with_suffix(".manifest.json").unlink()
                export_bundle(source, out, "", sha)
                self.assertEqual(export.call_count, 3)
                original = out.read_bytes()
                export.side_effect = RuntimeError("interrupted writer")
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    export_bundle(source, out, "different", sha)
                self.assertEqual(out.read_bytes(), original)
                self.assertTrue(valid_export(out, sha, ""))
                with self.assertRaisesRegex(ValueError, "source checkpoint"):
                    export_bundle(source, out, "", "mismatched")
                self.assertEqual(export.call_count, 4)
                export.side_effect = writer
                export_bundle(source, out, "different", sha)
                self.assertTrue(valid_export(out, sha, "different"))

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
