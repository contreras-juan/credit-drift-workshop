"""Download the public Lending Club 'granting model' dataset from Zenodo and verify it.

Source : https://zenodo.org/records/11295916  (CC-BY-4.0, ~167 MB)
Target : data/raw/LC_loans_granting_model_dataset.csv

If the download fails (network block, proxy, etc.) this script does NOT try other
sources. It tells you which file to place manually and exits non-zero.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import requests

URL = "https://zenodo.org/records/11295916/files/LC_loans_granting_model_dataset.csv?download=1"
FILENAME = "LC_loans_granting_model_dataset.csv"
MD5 = "b019384d6bc65bf2a3e839362e4ff502"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / FILENAME


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if DEST.exists() and md5sum(DEST) == MD5:
        print(f"OK: {DEST} already present and verified.")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".part")
    try:
        with requests.get(URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    except requests.RequestException as e:
        tmp.unlink(missing_ok=True)
        print(f"DOWNLOAD FAILED: {e}", file=sys.stderr)
        print(
            "\nManual step required. Download this file in a browser:\n"
            "  https://zenodo.org/records/11295916  ->  " + FILENAME + "\n"
            f"and place it at:\n  {DEST}\n"
            f"Expected md5: {MD5}\n"
            "(In Colab: upload it to data/raw/ using the Files panel.)",
            file=sys.stderr,
        )
        return 1
    if md5sum(tmp) != MD5:
        tmp.unlink(missing_ok=True)
        print("CHECKSUM MISMATCH: downloaded file does not match the expected md5.", file=sys.stderr)
        return 2
    tmp.replace(DEST)
    print(f"OK: downloaded and verified {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
