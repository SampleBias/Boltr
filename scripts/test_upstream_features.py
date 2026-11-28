import importlib.util
import io
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


source = Path(__file__).resolve().parents[1] / "boltr-cli/src/upstream_features.py"
spec = importlib.util.spec_from_file_location("upstream_features", source)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class UpstreamFeaturesTests(unittest.TestCase):
    def write_archive(self, path, name="mols/ALA.pkl", kind=tarfile.REGTYPE):
        with tarfile.open(path, "w") as tar:
            tar.addfile(tarfile.TarInfo("mols/GLY.pkl"), io.BytesIO(b""))
            member = tarfile.TarInfo(name)
            member.type = kind
            if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                member.linkname = "../outside"
            data = b"fixture" if kind == tarfile.REGTYPE else b""
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))

    def test_cached_archive_needs_no_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            self.write_archive(cache / "mols.tar")
            with patch.object(adapter.urllib.request, "urlretrieve") as download:
                adapter.ensure_mols(cache, "unused")
            download.assert_not_called()
            self.assertEqual((cache / "mols/ALA.pkl").read_bytes(), b"fixture")

    def test_concurrent_first_runs_share_one_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "fixture.tar"
            self.write_archive(source)
            cache = root / "cache"
            cache.mkdir()
            with patch.object(adapter.urllib.request, "urlretrieve",
                              wraps=adapter.urllib.request.urlretrieve) as download:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(lambda _: adapter.ensure_mols(cache, source.as_uri()), range(4)))
            self.assertEqual(download.call_count, 1)
            self.assertEqual((cache / "mols.tar").read_bytes(), source.read_bytes())
            self.assertEqual((cache / "mols/ALA.pkl").read_bytes(), b"fixture")

    def test_invalid_members_never_publish_partial_cache(self):
        for name, kind in (("mols/../escape", tarfile.REGTYPE), ("/mols/f", tarfile.REGTYPE),
                           ("other/f", tarfile.REGTYPE), ("mols/symlink", tarfile.SYMTYPE),
                           ("mols/hardlink", tarfile.LNKTYPE), ("mols/pipe", tarfile.FIFOTYPE)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "fixture.tar"
                self.write_archive(source, name, kind)
                cache = root / "cache"
                cache.mkdir()
                with self.assertRaises(ValueError):
                    adapter.ensure_mols(cache, source.as_uri())
                self.assertFalse((cache / "mols").exists())
                self.assertFalse((cache / "mols.tar").exists())
                self.assertFalse((cache / "escape").exists())

    def test_cached_features_use_effective_msa_options_without_running_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            (cache / "mols").mkdir(parents=True)
            yaml = root / "case.yaml"
            cap = root / "msa_cap.json"
            args = [str(yaml), "--max_msa_seqs", "42"]
            options = {
                "data": str(yaml), "out_dir": tmp, "cache": str(cache), "model": "boltz2",
                "seed": 7, "max_msa_seqs": 42, "preprocessing_threads": 3,
                "use_msa_server": True, "msa_server_url": "https://msa.example",
                "msa_pairing_strategy": "complete", "msa_server_username": "user",
                "msa_server_password": None, "api_key_header": None, "api_key_value": None,
            }
            upstream = Mock()
            upstream.predict.make_context.return_value = nullcontext(SimpleNamespace(params=options))
            upstream.check_inputs.return_value = [yaml]
            env = {key: secrets.token_hex(8) for key in ("BOLTZ_MSA_USERNAME", "BOLTZ_MSA_PASSWORD")}
            with patch.dict(os.environ, env, clear=True), patch.dict(
                sys.modules, {"boltz": SimpleNamespace(main=upstream)}
            ):
                adapter.prepare(cap, args)
                with self.assertRaises(FileExistsError):
                    adapter.prepare(cap, args)

            upstream.predict.make_context.assert_called_with("predict", args)
            upstream.predict.assert_not_called()
            upstream.predict.callback.assert_not_called()
            upstream.download_boltz2.assert_not_called()
            upstream.seed_everything.assert_called_once_with(7)
            upstream.process_inputs.assert_called_once_with(
                data=[yaml], out_dir=root / "boltz_results_case",
                ccd_path=cache / "ccd.pkl", mol_dir=cache / "mols", boltz2=True,
                preprocessing_threads=3, max_msa_seqs=42, use_msa_server=True,
                msa_server_url="https://msa.example", msa_pairing_strategy="complete",
                msa_server_username="user", msa_server_password=env["BOLTZ_MSA_PASSWORD"],
                api_key_header=None, api_key_value=None,
            )
            self.assertEqual(json.loads(cap.read_text()), 42)


if __name__ == "__main__":
    unittest.main()
