"""Run the whole project end to end (all data are SYNTHETIC and generated here).

    python run_all.py            # generate data, CV + shift evaluation, calibration, tiers, export, page
    python run_all.py --no-site  # skip rebuilding docs/index.html
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from btc import pipeline  # noqa: E402


def build_site():
    # loaded by path: a module called "site" would clash with Python's own `site`
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "site" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"   wrote {mod.build()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-site", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    print("== generate synthetic data, evaluate models, calibrate, build tiers, export")
    pipeline.run()
    if not args.no_site:
        print("== build docs/index.html")
        build_site()
    print(f"== all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
