"""Fetch only the baseline files in the pinned source manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import Request, urlopen

from paths import ASSETS, BASELINES, sha256

SOURCES = json.loads((BASELINES / "sources.json").read_text())


def prepare(model, check_only=False):
    info = SOURCES[model]
    for item in info["files"]:
        target = ASSETS / item["path"]
        if target.is_file() and sha256(target) == item["sha256"]:
            continue
        if target.exists():
            raise ValueError(f"Source checksum mismatch: {target}")
        if check_only:
            raise FileNotFoundError(
                f"Missing {item['path']}. Run python baselines/prepare_sources.py {model}"
            )
        url = f"https://raw.githubusercontent.com/{info['repository']}/{info['commit']}/{quote(item['source'])}"
        request = Request(url, headers={"User-Agent": "OffTargetRank-GBM"})
        with urlopen(request, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError(
                f"Downloaded source differs from the frozen copy: {item['source']}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as staged:
            staged.write(content)
        Path(staged.name).replace(target)
    print(f"{model}: {len(info['files'])} upstream files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Defaults to all models")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    selected = args.models or list(SOURCES)
    for model in selected:
        if model not in SOURCES:
            parser.error(f"Unknown {model}. Choose: {', '.join(SOURCES)}")
        prepare(model, args.check_only)
