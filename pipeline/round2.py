"""Matched-scale, ten-seed, whole-protein prediction experiments for round two."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from filelock import FileLock
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from matched_alpha.prepare import BANKS, LOW, save_array
from . import common as c
from . import repeated as r
from .repeated_task2 import Experiment, Fold, checkpoint


DEST = c.ROOT / "results" / "round2_protein_cv"
CHECKPOINTS = DEST / "checkpoints"
NEW = ("global49", "global12", "local12")
CASES = (r.AUX_ONLY, "global12", "local12", "global49", r.LOCAL)
MODELS = ("RF", "GBDT")
PROTOCOL = "protein_cv"


def matched_global(xyz, alphas):
    if len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("Nonunique coordinates in global solve")
    distance = cdist(xyz, xyz)
    ones = np.ones(len(xyz))
    values = np.empty((len(xyz), 2 * len(alphas)))
    max_residual = 0.0
    for block, exponent in enumerate((1, 2)):
        if exponent == 2:
            np.square(distance, out=distance)
        for j, alpha in enumerate(alphas):
            kernel = np.exp(-alpha * distance)
            weights = cho_solve(cho_factor(kernel, lower=True, check_finite=False),
                                ones, check_finite=False)
            residual = np.max(np.abs(kernel @ weights - 1.0))
            if not np.isfinite(residual) or residual > 1e-10:
                raise ValueError(f"Global kernel solve failed at p={exponent}, alpha={alpha}")
            values[:, block * len(alphas) + j] = weights
            max_residual = max(max_residual, float(residual))
    return values, max_residual


def prepare_global(ctx):
    bank_path = DEST / "global12.npy"
    meta_path = DEST / "global12.json"
    alphas = BANKS[LOW]
    expected = dict(alphas=list(alphas), powers=[1, 2], local_k=c.settings()["k"],
                    xyz_hash=c.array_hash(ctx.data["xyz"]), groups_hash=c.array_hash(ctx.groups),
                    row_hash=c.array_hash(ctx.data["source_rows"]),
                    local49_hash=ctx.inputs[r.LOCAL]["features_float32"])
    DEST.mkdir(parents=True, exist_ok=True)
    with FileLock(str(bank_path) + ".lock"):
        if bank_path.exists() and meta_path.exists():
            meta = c.read_json(meta_path)
            if all(meta.get(k) == v for k, v in expected.items()) and c.sha(bank_path) == meta["file_hash"]:
                return np.load(bank_path, allow_pickle=False)
        bank = np.full((len(ctx.y), 12), np.nan, dtype=np.float32)
        full = 0
        worst_short_difference = worst_residual = 0.0
        # One protein at a time bounds memory even for the 3,912-row structure.
        with threadpool_limits(limits=3):
            for indices in ctx.proteins.values():
                values, residual = matched_global(ctx.data["xyz"][indices], alphas)
                bank[indices] = values
                worst_residual = max(worst_residual, residual)
                if len(indices) <= expected["local_k"]:
                    local = ctx.features[r.LOCAL][indices, :12]
                    np.testing.assert_allclose(values, local, rtol=1e-6, atol=1e-7)
                    worst_short_difference = max(worst_short_difference, float(np.max(np.abs(values - local))))
                    full += 1
        if not np.isfinite(bank).all() or not full:
            raise ValueError("Incomplete global bank or missing full-neighborhood control")
        save_array(bank_path, bank)
        c.save_json(meta_path, dict(**expected, file_hash=c.sha(bank_path), rows=len(bank),
                                    proteins=len(ctx.proteins), full_neighborhood_proteins=full,
                                    max_short_difference_vs_float32_local=worst_short_difference,
                                    max_absolute_solve_residual=worst_residual))
        print(f"Global bank verified: {len(bank)} rows, {full} full-neighborhood proteins.", flush=True)
        return bank


class MatchedExperiment(Experiment):
    def __init__(self):
        super().__init__(cases=[r.LOCAL, r.AUX_ONLY], checkpoint_root=CHECKPOINTS)
        global_bank = prepare_global(self)
        self.features["global12"] = global_bank
        self.features["local12"] = np.ascontiguousarray(self.features[r.LOCAL][:, :12])
        self.features["global49"] = np.column_stack((global_bank, self.features[r.AUX_ONLY]))
        for case in NEW:
            self.inputs[case] = c.feature_signature(self.features[case], self.data)
        for seed in c.settings()["seeds"]:
            self.folds(PROTOCOL, seed)

    def identity(self, job):
        result = super().identity(job)
        if job.case in NEW:
            method = "local" if job.case == "local12" else "global"
            result.update(bank=LOW, method=method, alphas=list(BANKS[LOW]))
        return result


def train(ctx, workers, seeds, cases, models, shard, shards):
    all_jobs = [Fold(seed, PROTOCOL, model, case, fold)
                for seed in seeds for fold in range(10) for case in cases for model in models]
    if workers < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid workers or shard")
    jobs = all_jobs[shard::shards]
    started = time.monotonic()
    pending = []
    for job in jobs:
        if checkpoint(job, CHECKPOINTS).is_file():
            ctx.read(job, check_environment=True)
        else:
            pending.append(job)
    print(f"{len(jobs) - len(pending)}/{len(jobs)} folds already verified; "
          f"fitting {len(pending)} with {workers} workers.", flush=True)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(ctx.fit, job) for job in pending]
        for n, future in enumerate(as_completed(futures), 1):
            job = future.result()
            print(f"{n + len(jobs) - len(pending)}/{len(jobs)} verified | seed {job.seed} | "
                  f"fold {job.number} | {job.case} | {job.model} | {time.monotonic()-started:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=NEW)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    ctx = MatchedExperiment()
    if args.action == "train":
        train(ctx, args.workers, r.selection(args.seeds, c.settings()["seeds"]),
              r.selection(args.cases, CASES), r.selection(args.models, MODELS), args.shard, args.shards)


if __name__ == "__main__":
    main()
