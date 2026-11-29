import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("comparator", Path(__file__).with_name("regression_compare_outputs.py"))
comparator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparator)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.left = Path(self.tmp.name) / "boltz"
        self.right = Path(self.tmp.name) / "boltr"
        for path in (self.left, self.right):
            path.mkdir()

    def fixture(self):
        for path in (self.left, self.right):
            (path / "case_model_0.pdb").write_text("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 80.00           C\n")
            (path / "confidence_case_model_0.json").write_text(json.dumps(dict.fromkeys(comparator.CONFIDENCE_KEYS, 0.8)))
        (self.right / "boltr_predict_complete.txt").write_text(json.dumps({"record_id": "case", "status": "predict_step_complete", "engine": "native", "structure_source": "native_diffusion"}))

    def compare(self, *args):
        return comparator.main([str(self.left), str(self.right), *args])

    def test_empty_outputs_fail(self):
        self.assertEqual(self.compare(), 1)

    def test_unrelated_npz_is_not_a_prediction(self):
        for p in (self.left, self.right):
            np.savez(p / "msa.npz", x=np.ones(3))
        self.assertEqual(self.compare(), 1)

    def test_matching_outputs_pass(self):
        self.fixture()
        self.assertEqual(self.compare(), 0)

    def test_single_proper_rigid_transform_for_entire_complex(self):
        xyz = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [2, 1, 3], [2, 2, 3], [2, 1, 4]])
        moving = xyz[:, [1, 2, 0]] + [5, 2, -3]
        self.assertTrue(np.allclose(*comparator.align_complex(xyz, moving)))
        moving[3:] += [2, 0, 0]
        self.assertFalse(np.allclose(*comparator.align_complex(xyz, moving)))
        self.assertFalse(np.allclose(*comparator.align_complex(xyz, xyz * [-1, 1, 1])))

    def test_missing_confidence_fails(self):
        self.fixture()
        (self.right / "confidence_case_model_0.json").unlink()
        self.assertEqual(self.compare(), 1)

    def test_confidence_mismatch_and_nonfinite_fail(self):
        self.fixture()
        path = self.right / "confidence_case_model_0.json"
        for value in (0.1, float("nan")):
            path.write_text(json.dumps(dict.fromkeys(comparator.CONFIDENCE_KEYS, value)))
            self.assertEqual(self.compare(), 1)

    def test_fallback_result_fails(self):
        self.fixture()
        path = self.right / "boltr_predict_complete.txt"
        value = json.loads(path.read_text())
        value["structure_source"] = "upstream_boltz"
        path.write_text(json.dumps(value))
        self.assertEqual(self.compare(), 1)

    def test_missing_or_ambiguous_sample_fails(self):
        self.fixture()
        (self.left / "case_model_1.pdb").write_text((self.left / "case_model_0.pdb").read_text())
        self.assertEqual(self.compare(), 1)
        nested = self.right / "old"
        nested.mkdir()
        (nested / "case_model_0.pdb").write_text((self.right / "case_model_0.pdb").read_text())
        self.assertEqual(self.compare(), 1)

    def test_required_matrix_missing_shape_and_nonfinite_fail(self):
        self.fixture()
        self.assertEqual(self.compare("--require-matrix", "pae"), 1)
        np.savez(self.left / "pae_case_model_0.npz", pae=np.ones((2, 2)))
        for array in (np.ones((3, 3)), np.full((2, 2), np.nan), np.zeros((0,))):
            np.savez(self.right / "pae_case_model_0.npz", pae=array)
            self.assertEqual(self.compare("--require-matrix", "pae"), 1)
        np.savez(self.right / "pae_case_model_0.npz", pae=np.ones((2, 2)))
        self.assertEqual(self.compare("--require-matrix", "pae"), 0)


if __name__ == "__main__":
    unittest.main()
