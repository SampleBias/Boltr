"""Serialization-contract tests; these do not certify a real RDKit asset distribution."""
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location("chemistry", Path(__file__).with_name("export_reference_chemistry.py"))
chemistry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chemistry)


class ChemistryExportTests(unittest.TestCase):
    def fixture(self, conformer_ids=(4,)):
        atoms = []
        for index, (name, number, charge, chiral) in enumerate([
            ("O1", 8, -1, "CHI_UNSPECIFIED"),
            ("H1", 1, 0, "CHI_UNSPECIFIED"),
            ("C1", 6, 0, "CHI_TETRAHEDRAL_CW"),
        ]):
            atoms.append(Mock(GetIdx=Mock(return_value=index), GetProp=Mock(return_value=name),
                              HasProp=Mock(return_value=False), GetAtomicNum=Mock(return_value=number),
                              GetFormalCharge=Mock(return_value=charge), GetChiralTag=Mock(return_value=chiral)))
        conformers = [Mock(GetId=Mock(return_value=i), GetAtomPosition=Mock(
            side_effect=lambda j: SimpleNamespace(x=float(j), y=1.0, z=2.0))) for i in conformer_ids]
        bonds = [Mock(GetBeginAtomIdx=Mock(return_value=0), GetEndAtomIdx=Mock(return_value=j),
                      GetBondType=Mock(return_value="SINGLE")) for j in (1, 2)]
        return Mock(GetAtoms=Mock(return_value=atoms), GetConformers=Mock(return_value=conformers),
                    GetConformer=Mock(side_effect=lambda i: conformers[conformer_ids.index(i)]),
                    GetBonds=Mock(return_value=bonds))

    def test_names_charge_chirality_and_heavy_atom_bond_remapping(self):
        data, conformer = chemistry.export_molecule("TEST", self.fixture())
        self.assertEqual(conformer, 4)
        self.assertEqual([a["name"] for a in data["atoms"]], ["O1", "C1"])
        self.assertEqual(data["atoms"][0]["formal_charge"], -1)
        self.assertEqual(data["atoms"][1]["chirality_tag"], "CHI_TETRAHEDRAL_CW")
        self.assertEqual(data["atoms"][1]["conformer_coords"], [2.0, 1.0, 2.0])
        self.assertEqual(data["bonds"], [{"atom_idx_1": 0, "atom_idx_2": 1, "bond_type": "SINGLE"}])

    def test_multiconformer_requires_explicit_policy(self):
        mol = self.fixture((4, 8))
        with self.assertRaisesRegex(ValueError, "multiple conformers"):
            chemistry.export_molecule("TEST", mol)
        self.assertEqual(chemistry.export_molecule("TEST", mol, 8)[1], 8)
        with self.assertRaisesRegex(ValueError, "unknown conformer"):
            chemistry.export_molecule("TEST", mol, 0)

    def test_rejects_duplicate_identity_and_nonfinite_geometry(self):
        mol = self.fixture()
        mol.GetAtoms()[2].GetProp.return_value = "O1"
        with self.assertRaisesRegex(ValueError, "duplicated"):
            chemistry.export_molecule("TEST", mol)
        mol = self.fixture()
        conf = mol.GetConformer(4)
        conf.GetAtomPosition.side_effect = None
        conf.GetAtomPosition.return_value = SimpleNamespace(x=float("nan"), y=0, z=0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            chemistry.export_molecule("TEST", mol)


if __name__ == "__main__":
    unittest.main()
