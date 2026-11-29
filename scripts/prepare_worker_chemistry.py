#!/usr/bin/env python3
"""Build reusable canonical protein CCD JSON from the pinned Boltz2 molecule archive."""
import argparse
import fcntl
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from export_reference_chemistry import digest, main as export_molecules

ARCHIVE_SHA256 = "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7"
CODES = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()


def valid_chemistry(directory):
    try:
        receipt = json.loads((directory / "chemistry.manifest").read_text())
        molecules = receipt["molecules"]
        return (receipt["schema_version"] == 1 and receipt["conformer_policy"] == "explicit_fixed"
                and receipt["archive_sha256"] == ARCHIVE_SHA256 and set(molecules) == set(CODES)
                and {p.stem for p in directory.glob("*.json")} == set(CODES)
                and all(molecules[c]["conformer_id"] == 0 and
                        molecules[c]["json_sha256"] == digest(directory / f"{c}.json") for c in CODES))
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def prepare(cache):
    output = cache / "canonical-chemistry"
    with (cache / ".boltr-canonical-chemistry.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if valid_chemistry(output):
            print(f"Reused verified canonical chemistry {output}")
            return
        if output.exists() and any(p.stem not in CODES for p in output.glob("*.json")):
            raise ValueError(f"unmanaged CCD JSON in {output}; reserve this directory for canonical chemistry")
        archive = cache / "mols.tar"
        with archive.open("rb") as source, tempfile.TemporaryDirectory(dir=cache, prefix=".boltr-chemistry-") as tmp:
            from export_checkpoint_to_safetensors import digest_file
            if digest_file(source) != ARCHIVE_SHA256:
                raise ValueError(f"published chemistry archive digest mismatch: {archive}")
            source.seek(0)
            tmp = Path(tmp)
            members = {f"mols/{code}.pkl" for code in CODES}
            with tarfile.open(fileobj=source) as tar:
                for entry in tar:
                    if entry.isfile() and entry.name in members:
                        with (tmp / Path(entry.name).name).open("xb") as dest:
                            shutil.copyfileobj(tar.extractfile(entry), dest)
            stage = tmp / "json"
            export_molecules([str(tmp), str(stage), "--trust-local-pickles", "--conformer-id", "0", "--codes", *CODES])
            receipt = json.loads((stage / "chemistry.manifest").read_text())
            receipt["archive_sha256"] = ARCHIVE_SHA256
            (stage / "chemistry.manifest").write_text(json.dumps(receipt, indent=2))
            if not valid_chemistry(stage):
                raise ValueError("incomplete canonical chemistry export")
            if not output.exists():
                stage.rename(output)
            else:
                for code in CODES:
                    (stage / f"{code}.json").replace(output / f"{code}.json")
                (stage / "chemistry.manifest").replace(output / "chemistry.manifest")
            print(f"Verified canonical chemistry {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache)
