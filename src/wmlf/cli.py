"""Command line: ``wmlf run`` (full study) or ``wmlf run --quick`` (smoke test)."""
from __future__ import annotations

import argparse
import logging
import pickle
from dataclasses import replace
from pathlib import Path

from .config import Config
from . import experiment, report

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="wmlf", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the walk-forward study and write reports/")
    run.add_argument("--quick", action="store_true", help="one asset, two test years")
    run.add_argument("--out", type=Path, default=ROOT / "reports")
    run.add_argument("--cost-bps", type=float)
    run.add_argument("--execution-lag", type=int)
    rep = sub.add_parser("report", help="re-render reports/ from the cached last run")
    rep.add_argument("--out", type=Path, default=ROOT / "reports")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.cmd == "report":
        with open(args.out / "run_cache.pkl", "rb") as fh:
            results, cfg = pickle.load(fh)
        report.write(results, args.out, cfg)
        logging.info("wrote %s", args.out)
        return

    cfg = Config()
    if args.quick:
        cfg = replace(cfg, assets=("sp500",), first_test_year=2017, last_test_year=2018, bootstrap_reps=200)
    if args.cost_bps is not None:
        cfg = replace(cfg, cost_bps=args.cost_bps)
    if args.execution_lag is not None:
        cfg = replace(cfg, execution_lag=args.execution_lag)

    results = experiment.run(cfg)
    if args.quick:
        logging.info("quick run finished in %.0fs (reports not written)", results["runtime_sec"])
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "run_cache.pkl", "wb") as fh:
        pickle.dump((results, cfg), fh)
    report.write(results, args.out, cfg)
    logging.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
