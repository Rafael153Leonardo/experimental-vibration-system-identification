from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vibration_id.synthetic import damped_oscillator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic damped oscillator CSV.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "generated" / "synthetic_damped_oscillator.csv",
        help="Output CSV (default: data/generated/synthetic_damped_oscillator.csv).",
    )
    return parser.parse_args()


def main() -> None:
    out = parse_args().out
    out.parent.mkdir(parents=True, exist_ok=True)
    t, x = damped_oscillator()
    pd.DataFrame({"time_s": t, "signal": x}).to_csv(out, index=False, lineterminator="\n")
    print(out)


if __name__ == "__main__":
    main()
