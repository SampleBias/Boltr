import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

source = Path(__file__).resolve().parents[1] / "boltr-cli/src/accuracy_panel.py"
spec = importlib.util.spec_from_file_location("accuracy_panel", source)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


class PanelTests(unittest.TestCase):
    def test_distance_thresholds_and_missing_residues(self):
        reference = [(0, 0, 0), (3, 0, 0)]
        self.assertEqual(panel.score_ca(reference, [(2, 1, 9), (2, 4, 9)])["lddt_ca"], 1)
        for diff, expected in [(0.5, 0.75), (1., 0.5), (2., 0.25), (4., 0)]:
            actual = panel.score_ca(reference, [(0, 0, 0), (3 + diff, 0, 0)])
            self.assertEqual(actual["lddt_ca"], expected)
        result = panel.score_ca([*reference, (6, 0, 0)], [*reference, None])
        self.assertEqual((result["reference_pairs"], result["lddt_ca"]), (3, 1 / 3))
        with self.assertRaises(ValueError):
            panel.score_ca([(0, 0, 0), (15, 0, 0)], reference)

    def test_rejects_mismatched_residue_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            pdb = Path(directory) / "test.pdb"
            pdb.write_text("ATOM      1  CA  GLY A   1       9.000   8.000   7.000\n")
            self.assertEqual(panel.read_ca(pdb, "GA"), [(9., 8., 7.), None])
            with self.assertRaisesRegex(ValueError, "identity"):
                panel.read_ca(pdb, "AA")

    @unittest.skipUnless(hasattr(panel.os, "wait4") and panel.sys.platform in ("linux", "darwin"), "requires per-child RSS")
    def test_panel_retains_failed_cases_and_only_scores_completed_predictions(self):
        import json
        import sys

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "weights"
            weights.write_bytes(b"fixture")
            predictor = root / "predict"
            predictor.write_text(f"#!{sys.executable}\n" + """
import hashlib, json, pathlib, sys
name = pathlib.Path(sys.argv[2]).stem
if name == 'failed':
    sys.exit(17)
output = pathlib.Path(sys.argv[sys.argv.index('--output') + 1]) / name
output.mkdir(parents=True)
weights = pathlib.Path(sys.argv[sys.argv.index('--checkpoint') + 1])
assert sys.argv[sys.argv.index('--device') + 1] == 'cuda'
receipt = dict(engine='native', device='cuda:0', record_id=name, status='predict_step_complete', seed=42, structure_source='native_diffusion',
               checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), step_scale=1.5,
               predict_args=dict(recycling_steps=1, sampling_steps=12, diffusion_samples=1, max_parallel_samples=1))
if name == 'wrong_steps':
    receipt['predict_args']['sampling_steps'] = 2
(output / 'boltr_predict_complete.txt').write_text(json.dumps(receipt))
(output / f'{name}_model_0.pdb').write_text('ATOM      1  CA  GLY A   1       0.000   0.000   0.000\\n'
                                            'ATOM      2  CA  ALA A   2       3.000   0.000   0.000\\n')
""")
            predictor.chmod(0o755)
            cases = [dict(id=name, sequence="GA", ca=[[0, 0, 0], [3, 0, 0]], source_cif_sha256="test")
                     for name in ("failed", "wrong_steps", "good")]
            output = root / "run"
            settings = dict(engine="native", output=str(output), checkpoint=str(weights),
                            predictor=str(predictor), extra_mols_dir=None, cache_dir=None)
            with patch.object(panel, "gpu_inventory", return_value=["mock A40"]):
                self.assertFalse(panel.run(settings, cases))
            failed, wrong_steps, good = json.loads((output / "report.json").read_text())["cases"]
            self.assertEqual(failed["exit_code"], 17)
            self.assertIsNone(failed["lddt_ca"])
            self.assertEqual(wrong_steps["exit_code"], 0)
            self.assertIsNone(wrong_steps["lddt_ca"])
            self.assertIn("predict_args", wrong_steps["error"])
            self.assertEqual(good["lddt_ca"], 1)
            self.assertGreater(good["peak_rss_bytes"], 0)
            self.assertGreater(good["wall_seconds"], 0)
            self.assertIn("raw_evidence_error", good)
            # The score remains independently verifiable even when the mock has no raw evidence.
            with patch.object(panel, "gpu_inventory", side_effect=AssertionError):
                self.assertFalse(panel.rescore(output, cases))
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    panel.rescore(output, cases[:-1])
                (output / "good/out/good/good_model_0.pdb").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "differs"):
                    panel.rescore(output, cases)

    def test_workstation_cannot_launch_gpu_panel(self):
        with patch.dict(panel.os.environ, {}, clear=True), patch.object(panel.subprocess, "run", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Runpod worker"):
                panel.gpu_inventory()
