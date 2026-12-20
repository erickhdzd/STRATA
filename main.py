"""STRATA: cross-layer attack detection for Proof-of-Work blockchains.

Run from PyCharm (right-click > Run 'main') or from a terminal:

    python main.py --profile smoke      # 1-2 minutes, checks the installation
    python main.py --profile fast       # reduced study (5 seeds), CPU friendly
    python main.py --profile review     # full study reported in the article (15 seeds)

Stages (``--stages``, comma separated; default: all of them)
    validate   simulator against closed-form results
    data       simulate and cache the dataset
    main       every model, General and Early tasks, all seeds
    ablation   components of STRATA and telemetry views
    zeroday    leave-one-attack-out with memory updates
    real       header-only detector on simulated and real chains (data_real/)
    report     figures/, tables/ and incident reports

Outputs are written next to this file: ``figures/``, ``tables/`` and ``csv/``.
Finished runs are skipped on restart; use ``--force`` to recompute.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ALL_STAGES = ("validate", "data", "main", "ablation", "zeroday", "real", "report")


def parse_args(argv=None) -> argparse.Namespace:
    from config import ALL_MODELS, PROFILES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="review", choices=sorted(PROFILES))
    ap.add_argument("--stages", default=",".join(ALL_STAGES), help="comma-separated stages")
    ap.add_argument("--models", default=",".join(ALL_MODELS), help="comma-separated model names")
    ap.add_argument("--seeds", type=int, default=None, help="number of training seeds (default: profile)")
    ap.add_argument("--epochs", type=int, default=None, help="maximum epochs (default: profile)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--workers", type=int, default=0, help="processes for the simulator (0 = automatic)")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on CUDA")
    ap.add_argument("--compile", action="store_true", help="try torch.compile")
    ap.add_argument("--force", action="store_true", help="recompute cached data and results")
    ap.add_argument("--llm-endpoint", default="", help="OpenAI-compatible base URL for report generation")
    ap.add_argument("--llm-model", default="", help="model name served by --llm-endpoint")
    return ap.parse_args(argv)


def torch_environment() -> None:
    """Settings that must exist before PyTorch initializes CUDA or MPS (PyTorch is imported later)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # deterministic cuBLAS
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")         # unsupported MPS ops fall back to CPU


def main(argv=None) -> int:
    torch_environment()
    args = parse_args(argv)
    import pandas as pd

    import config as cf
    import data as dt

    cf.ensure_dirs()
    profile = cf.get_profile(args.profile, n_seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size)
    if profile.n_seeds > len(cf.TRAIN_SEEDS):
        raise SystemExit(f"at most {len(cf.TRAIN_SEEDS)} seeds are defined in config.TRAIN_SEEDS")
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        raise SystemExit(f"unknown stage(s): {sorted(unknown)}")
    rc = cf.RunConfig(profile=profile, device=args.device, workers=args.workers, stages=stages,
                      models=tuple(m.strip() for m in args.models.split(",") if m.strip()),
                      amp=not args.no_amp, compile=args.compile, force=args.force,
                      llm_endpoint=args.llm_endpoint, llm_model=args.llm_model)
    suffix = "" if stages == ALL_STAGES else "_partial_" + "_".join(stages)
    log_path = cf.CSV_DIR / f"run_log_{profile.name}{suffix}.txt"
    t_start = time.time()

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.0f}s] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh_:
            fh_.write(line + "\n")

    import engine as eg

    env = eg.environment_report()
    env.update(profile=profile.name, seeds=profile.seeds(), data_seed=cf.DATA_SEED, stages=list(stages))
    with open(cf.CSV_DIR / f"environment_{profile.name}{suffix}.json", "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=1)

    has_torch: bool = getattr(eg, "HAS_TORCH", False)
    device_name = eg.pick_device(args.device) if has_torch else "none"

    log(f"profile={profile.name} seeds={profile.n_seeds} python={env['python']} torch={env['torch']} "
        f"device={device_name}")
    if not has_torch:
        log("PyTorch is not installed: neural models are skipped; classical models, the real-data "
            "study and the reports still run.")
    timing: dict[str, float] = {}

    # ---------------------------------------------------------------- validate
    if "validate" in stages:
        t0 = time.time()
        path = cf.CSV_DIR / f"simulator_validation_{profile.name}.csv"
        if args.force or not path.exists():
            from simulator import validate
            hz = {"smoke": (500, 800, 1), "fast": (2000, 3000, 2)}.get(profile.name, (3000, 6000, 4))
            rows = validate(horizon_sm=hz[0], horizon_ds=hz[1], n_rep=hz[2])
            pd.DataFrame(rows).to_csv(path, index=False)
        log("simulator validation written")
        timing["validate"] = time.time() - t0

    # -------------------------------------------------------------------- data
    need_data = any(s in stages for s in ("data", "main", "ablation", "zeroday", "report"))
    splits = scaler = None
    if need_data:
        t0 = time.time()
        splits, scaler = dt.build_dataset(profile, args.workers, args.force and "data" in stages, log)
        pd.DataFrame(dt.summary_rows(splits)).to_csv(cf.CSV_DIR / f"dataset_summary_{profile.name}.csv", index=False)
        meta = [dict(m, split=name) for name, s in splits.items() for m in s.meta]
        pd.DataFrame(meta).to_csv(cf.CSV_DIR / f"scenario_meta_{profile.name}.csv", index=False)
        n_ep = {n: len(s.ep_y) for n, s in splits.items()}
        log(f"dataset ready: {sum(s.n_sims for s in splits.values())} simulations, endpoints {n_ep}")
        timing["data"] = time.time() - t0

    # ------------------------------------------------------------- experiments
    exp = None
    if any(s in stages for s in ("main", "ablation", "zeroday", "report")):
        assert splits is not None and scaler is not None
        exp = eg.Experiment(rc, splits, scaler, log)

    for stage in ("main", "ablation", "zeroday"):
        if stage in stages and exp is not None:
            t0 = time.time()
            getattr(exp, f"stage_{stage}")()
            timing[stage] = time.time() - t0
            log(f"stage '{stage}' finished in {timing[stage]:.0f}s")

    # --------------------------------------------------------------- real data
    if "real" in stages:
        t0 = time.time()
        import realdata
        realdata.run_study(profile, dt.n_workers(args.workers), args.force, log)
        timing["real"] = time.time() - t0

    # ------------------------------------------------------------------ report
    if "report" in stages:
        t0 = time.time()
        import report
        reports = exp.stage_reports() if exp is not None else []
        report.build_all(profile, splits or {}, exp.kb if exp is not None else None, reports, log)
        timing["report"] = time.time() - t0

    timing["total"] = time.time() - t_start
    with open(cf.CSV_DIR / f"timing_{profile.name}{suffix}.json", "w", encoding="utf-8") as fh:
        json.dump({k: round(float(v), 2) for k, v in timing.items()}, fh, indent=1)
    log(f"done in {timing['total']:.0f}s. Outputs: figures/, tables/, csv/")
    return 0


if __name__ == "__main__":       # required on Windows and macOS (process spawning)
    sys.exit(main())
