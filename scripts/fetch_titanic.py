"""Fetch and verify the pinned real Titanic CSV.

The experiment itself runs offline against data/raw/titanic.csv.  This helper
is only needed when reconstructing the artifact from a clean checkout.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/a29a0141d20e156043ec257a64c8de3b3a03fd6e/titanic.csv"
SHA256 = "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/raw/titanic.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = urlopen(URL, timeout=30).read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"SHA-256 mismatch: expected {SHA256}, got {digest}")
    args.output.write_bytes(payload)
    print(f"Wrote {args.output} ({len(payload)} bytes), SHA-256={digest}")


if __name__ == "__main__":
    main()
