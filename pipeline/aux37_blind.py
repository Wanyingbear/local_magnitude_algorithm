"""Run auxiliary-only blind prediction for any of the three protocols with seeds 0–9."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime
import os
import sqlite3

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import common as c
from . import repeated as r
from .repeated_task2 import Experiment, Fold, checkpoint


def run(workers=2, report_only=False, protocol="protein_cv"):
    if workers < 1:
        raise ValueError("workers must be positive")
    if protocol not in r.PROTOCOLS:
        raise ValueError(f"Unsupported auxiliary-only protocol: {protocol}")
    base = c.RESULTS / "aux37_ten_seeds"
    dest = base if protocol == "protein_cv" else base / protocol
    dest.mkdir(parents=True, exist_ok=True)
    # The OS releases the database lock after a crash. Other experiments have their own outputs.
    with closing(sqlite3.connect(dest / "writer.sqlite", timeout=1)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError(f"Another auxiliary-only run is active. See {dest / 'progress.json'}") from exc
        execute(dest, base / "checkpoints", protocol, workers, report_only)


def execute(dest, checkpoint_root, protocol, workers, report_only):
    ctx = Experiment(cases=[r.AUX_ONLY], checkpoint_root=checkpoint_root)
    seeds = c.settings()["seeds"]
    if seeds != list(range(10)) or set(ctx.features) != {r.AUX_ONLY} or ctx.features[r.AUX_ONLY].shape[1] != 37:
        raise ValueError("Expected exactly 37 input columns and seeds 0 through 9")
    groups = [(protocol, model, seed) for seed in seeds for model in r.MODELS]
    expected = {key: ctx.nfolds(key[0]) for key in groups}
    verified = dict.fromkeys(groups, 0)
    pending, records = {}, []

    def progress(state, **extra):
        body = dict(state=state, protocol=protocol, updated=datetime.now().astimezone().isoformat(timespec="seconds"),
                    pid=os.getpid(), features=37, seeds=seeds, trees=c.settings()["trees"], workers=workers,
                    rows=len(ctx.y), proteins=len(ctx.proteins), verified_folds=sum(verified.values()),
                    expected_folds=sum(expected.values()), completed_seed_scores=len(records),
                    expected_seed_scores=len(groups), **extra)
        body["runs"] = [dict(protocol=p, model=m, seed=s, verified_folds=verified[p,m,s],
                            expected_folds=expected[p,m,s]) for p,m,s in groups]
        c.save_json(dest / "progress.json", body)

    def score(key):
        protocol, model, seed = key
        yhat = np.full(len(ctx.y), np.nan)
        for fold in range(expected[key]):
            job = Fold(seed, protocol, model, r.AUX_ONLY, fold)
            idx, pred, _, _ = ctx.read(job, check_environment=True)
            if np.isfinite(yhat[idx]).any():
                raise ValueError(f"Overlapping held-out rows for {job}")
            yhat[idx] = pred
        metrics, _, _ = r.score_predictions(ctx.y, yhat, ctx.folds(protocol, seed), ctx.proteins, protocol)
        if not np.isfinite(metrics["primary_pcc"]):
            raise ValueError(f"Undefined primary PCC for {key}")
        records.append(dict(protocol=protocol, model=model, seed=seed, primary_pcc=metrics["primary_pcc"]))

    def publish():
        scores = pd.DataFrame(records, columns=["protocol", "model", "seed", "primary_pcc"])
        r.write_csv(scores, dest / "pcc_by_seed.csv")
        summary = r.mean_sd(scores, ["protocol", "model"], ["primary_pcc"], seeds)
        r.write_csv(summary, dest / "pcc_ten_seeds.csv")

    try:
        for key in groups:
            protocol, model, seed = key
            pending[key] = []
            for fold in range(expected[key]):
                job = Fold(seed, protocol, model, r.AUX_ONLY, fold)
                path = checkpoint(job, ctx.checkpoint_root)
                if path.is_file():
                    ctx.read(job, check_environment=True)
                elif checkpoint(job, r.CHECKPOINTS).is_file():
                    _, pred, _, meta = ctx.read(job, check_environment=True, source_root=r.CHECKPOINTS)
                    ctx.save(job, pred, "verified_aux37_checkpoint", meta.get("fit_seconds"))
                else:
                    pending[key].append(job)
                    continue
                verified[key] += 1
            if not pending[key]:
                score(key)
        publish()
        print(f"Verified {sum(verified.values())}/{sum(expected.values())} auxiliary-only folds.", flush=True)
        if report_only:
            progress("complete" if len(records) == len(groups) else "partial")
            return
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            for key, missing in pending.items():
                if not missing:
                    continue
                protocol, model, seed = key
                active = dict(protocol=protocol, model=model, seed=seed)
                checkpoint(missing[0], ctx.checkpoint_root).parent.mkdir(parents=True, exist_ok=True)
                progress("running", active=active)
                print(f"{active}: {len(missing)} remaining folds", flush=True)
                futures = [pool.submit(ctx.fit, job) for job in missing]
                try:
                    for future in as_completed(futures):
                        future.result()
                        verified[key] += 1
                        progress("running", active=active)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
                score(key)
                publish()
                print(f"{active}: held-out PCC {records[-1]['primary_pcc']:.6f}", flush=True)
        if len(records) != len(groups) or verified != expected:
            raise RuntimeError("Incomplete auxiliary-only coverage")
        progress("complete")
    except BaseException as exc:
        progress("interrupted", error=str(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=r.PROTOCOLS, default="protein_cv")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report-only", action="store_true", help="Verify existing folds and rebuild PCC tables")
    run(**vars(parser.parse_args()))
