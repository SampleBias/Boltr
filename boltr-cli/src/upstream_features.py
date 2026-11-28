"""Prepare a Boltz 2.2.1 feature bundle using the installed upstream CLI defaults."""
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import tarfile
import tempfile
import urllib.request


def extract_mols(archive, temporary):
    # The cache can outlive the process. Only publish it after all files are extracted.
    files = 0
    with tarfile.open(archive, mode="r|*") as members:
        for member in members:
            name = PurePosixPath(member.name)
            if (not name.parts or name.parts[0] != "mols" or ".." in name.parts
                    or "\\" in member.name or ":" in member.name
                    or (os.name == "nt" and any(
                        p.endswith((".", " ")) or PureWindowsPath(p).is_reserved() for p in name.parts
                    ))):
                raise ValueError(f"invalid chemistry archive path: {member.name!r}")
            target = temporary.joinpath(*name.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and len(name.parts) > 1:
                target.parent.mkdir(parents=True, exist_ok=True)
                with members.extractfile(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                files += 1
            else:
                raise ValueError(f"unsupported chemistry archive member: {member.name!r}")
    if not files:
        raise ValueError("chemistry archive contains no molecule files")


def ensure_mols(cache, url):
    mols = cache / "mols"
    if mols.is_dir():
        return
    # OS file locks are released when the descriptor closes, including after a crash.
    with (cache / ".boltr_mols.lock").open("a+b") as lock:
        if os.name == "nt":
            import errno
            import msvcrt
            import time
            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.2)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        if mols.is_dir():
            return
        cached = cache / "mols.tar"
        with tempfile.TemporaryDirectory(prefix=".boltr_mols_", dir=cache) as dirname:
            temporary = Path(dirname)
            archive = cached
            if not cached.is_file():
                archive = temporary / "mols.tar"
                urllib.request.urlretrieve(url, archive)
            extract_mols(archive, temporary)
            if archive != cached:
                archive.replace(cached)
            (temporary / "mols").rename(mols)


def prepare(receipt, argv):
    from boltz import main as boltz

    # Parse forwarded flags with the selected installation (including its cache default).
    # Invoking the predict callback would also construct a Trainer and run diffusion.
    with boltz.predict.make_context("predict", argv) as ctx:
        opts = ctx.params
        if opts["model"] != "boltz2":
            raise ValueError("native Boltr predictions require --model boltz2")
        staging = Path(opts["out_dir"]).expanduser()
        if staging.resolve() != receipt.parent.resolve():
            raise ValueError("the upstream --out_dir is managed by Boltr")
        source = Path(opts["data"]).expanduser()
        out_dir = staging / f"boltz_results_{source.stem}"
        # Upstream skips already processed records. Reserve a fresh directory even on retries.
        out_dir.mkdir()
        cache = Path(opts["cache"]).expanduser()
        cache.mkdir(parents=True, exist_ok=True)
        ensure_mols(cache, boltz.MOL_URL)

        # Match the initialization performed before process_inputs in upstream predict.
        boltz.Chem.SetDefaultPickleProperties(boltz.Chem.PropertyPickleOptions.AllProps)
        if opts["seed"] is not None:
            boltz.seed_everything(opts["seed"])
        def msa_credential(option, environment):
            value = opts[option]
            return os.getenv(environment) if value is None and opts["use_msa_server"] else value

        boltz.process_inputs(
            data=boltz.check_inputs(source), out_dir=out_dir, ccd_path=cache / "ccd.pkl",
            mol_dir=cache / "mols", boltz2=True, preprocessing_threads=opts["preprocessing_threads"],
            max_msa_seqs=opts["max_msa_seqs"], use_msa_server=opts["use_msa_server"],
            msa_server_url=opts["msa_server_url"], msa_pairing_strategy=opts["msa_pairing_strategy"],
            msa_server_username=msa_credential("msa_server_username", "BOLTZ_MSA_USERNAME"),
            msa_server_password=msa_credential("msa_server_password", "BOLTZ_MSA_PASSWORD"),
            api_key_header=opts["api_key_header"],
            api_key_value=msa_credential("api_key_value", "MSA_API_KEY_VALUE"),
        )
        receipt.write_text(json.dumps(opts["max_msa_seqs"]))


if __name__ == "__main__":
    try:
        prepare(Path(sys.argv[1]), sys.argv[2:])
    except (ImportError, AttributeError, KeyError, TypeError) as exc:
        sys.exit(f"Boltz feature preparation requires the Boltz 2.2.1 Python API: {exc}")
