"""Fetch or copy the exact inputs used in the paper and verify their checksums."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


DATA = Path(__file__).resolve().parent
MANIFEST = DATA / "manifest.json"


def verify(path, entry):
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Unexpected file size: {path}")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    if sha.hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def prepare(entry, args):
    dest = args.data_dir / entry["path"]
    if dest.is_file() or args.check:
        verify(dest, entry)
        return

    if args.from_dir:
        names = (dest.name, entry["upstream_name"])
        candidates = (folder / name for folder in args.from_dir for name in names)
        source = next((p for p in candidates if p.is_file()), None)
        if source is None:
            raise FileNotFoundError(f"Input not found: {dest.name} ({entry['upstream_name']})")

    dest.parent.mkdir(parents=True, exist_ok=True)
    # Only publish a complete file. An interrupted transfer can be retried.
    with NamedTemporaryFile(dir=dest.parent, prefix=dest.name + ".", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        if args.download:
            req = Request(entry["url"], headers={"User-Agent": "OffTargetRank-GBM/1"})
            with urlopen(req, timeout=90) as stream, staging.open("wb") as out:
                shutil.copyfileobj(stream, out, length=1024 * 1024)
        else:
            shutil.copyfile(source, staging)
        verify(staging, entry)
        staging.replace(dest)
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="Fetch missing files from the pinned sources")
    mode.add_argument("--from-dir", type=Path, action="append", help="Search a local folder; repeat for multiple folders")
    mode.add_argument("--check", action="store_true", help="Verify existing inputs without network access")
    parser.add_argument("--with-mbtf", action="store_true", help="Include the DeepCRISPR checkpoint")
    parser.add_argument("--with-guide-seq", action="store_true", help="Include the cross-source test data")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Root directory for raw/ and external/")
    args = parser.parse_args()
    groups = {"main"}
    if args.with_mbtf:
        groups.add("mbtf")
    if args.with_guide_seq:
        groups.add("guide-seq")
    for entry in json.loads(MANIFEST.read_text(encoding="utf-8")):
        if entry["group"] in groups:
            try:
                prepare(entry, args)
            except (OSError, ValueError) as exc:
                sys.exit(f"{entry['path']}: {exc}")
            print(f"SHA-256 OK  {entry['path']}")


if __name__ == "__main__":
    main()
