"""Run the ten-seed B-factor experiment locally or on a compute server."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/k50/ten_seeds"
STAGES = ("prepare", "task1", "train", "audit", "plot", "report", "all")


def execute(module, args=()):
    print("Running", module, *args, flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", "-m", module, *args], cwd=ROOT, check=True)


def run_stage(stage, *, workers=4, protocols=None, aggregate_only=False, force_retrain=False,
              seeds=None, extra=None):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    if extra is None:
        extra = []
        if stage in ("prepare", "train", "all"):
            extra += ["--workers", str(workers)]
        if stage in ("train", "audit") and protocols is not None:
            extra += ["--protocols", *protocols]
        if stage == "train":
            if seeds is not None:
                extra += ["--seeds", *map(str, seeds)]
            if aggregate_only:
                extra.append("--aggregate-only")
            if force_retrain:
                extra.append("--force-retrain")
    if stage == "prepare":
        execute("matched_alpha.prepare", extra)
    elif stage == "all":
        # Fold shards use the train stage, then a single audit/plot after joining.
        p = argparse.ArgumentParser(description="Full unsharded ten-seed recalculation")
        p.add_argument("--workers", type=int, default=4)
        n = p.parse_args(extra).workers
        if n < 1:
            p.error("workers must be positive")
        execute("pipeline.repeated_task2", ["--workers", str(n)])
        execute("pipeline.repeated_audit")
        execute("pipeline.seed_plots")
    elif stage == "report":
        execute("pipeline.repeated_audit", extra)
        execute("pipeline.seed_plots")
    else:
        if stage == "task1" and not extra:
            execute("matched_alpha.task1")
        module = {"task1": "pipeline.repeated_task1", "train": "pipeline.train",
                  "audit": "pipeline.repeated_audit", "plot": "pipeline.seed_plots"}[stage]
        execute(module, extra)
    print("Results:", OUTPUT, flush=True)
    return OUTPUT


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        return run_stage("report", extra=["--allow-partial"])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    opts = p.parse_args(args[:1])
    return run_stage(opts.stage, extra=args[1:])


if __name__ == "__main__":
    results_directory = main()
