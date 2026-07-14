"""Download the Hillstrom MineThatData E-Mail Analytics dataset.

Source: Kevin Hillstrom's MineThatData blog (2008 MineThatData E-Mail Analytics
and Data Mining Challenge). ~64,000 customers from a real, three-arm randomized
controlled trial (no e-mail / men's e-mail / women's e-mail).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

DATA_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
OUT_PATH = Path(__file__).parent / "raw" / "hillstrom.csv"
EXPECTED_ROWS = 64000


def download(force: bool = False) -> Path:
    if OUT_PATH.exists() and not force:
        print(f"Already present: {OUT_PATH}")
        return OUT_PATH

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL} -> {OUT_PATH}")
    urllib.request.urlretrieve(DATA_URL, OUT_PATH)

    with open(OUT_PATH) as f:
        n_rows = sum(1 for _ in f) - 1  # minus header
    if n_rows != EXPECTED_ROWS:
        print(
            f"WARNING: expected {EXPECTED_ROWS} rows, got {n_rows}. "
            "Source file may have changed; proceed with caution.",
            file=sys.stderr,
        )
    else:
        print(f"OK: {n_rows} rows downloaded.")
    return OUT_PATH


if __name__ == "__main__":
    download(force="--force" in sys.argv)
