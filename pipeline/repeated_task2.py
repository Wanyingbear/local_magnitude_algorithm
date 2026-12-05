"""Resumable, seed- and fold-specific RF/GBDT training for the three Task 2 protocols."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import json
import sqlite3
import platform
import time
from typing import NamedTuple
from zipfile import BadZipFile

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits

from . import common as c
from . import repeated as r


class Fold(NamedTuple):
    seed: int
    protocol: str
    model: str
    case: str
    number: int


def checkpoint(job, root=None):
    if root is None:
        root = c.RESULTS / "aux37_ten_seeds/checkpoints" if job.case == r.AUX_ONLY else r.CHECKPOINTS
    return (root / f"seed_{job.seed:02d}" / job.protocol / job.model / job.case
            / f"fold_{job.number:03d}.npz")


def auxiliary_writer_active(protocol):
    base = c.RESULTS / "aux37_ten_seeds"
    folder = base if protocol == "protein_cv" else base / protocol
    database = folder / "writer.sqlite"
    if not database.is_file():
        return False
    with closing(sqlite3.connect(database, timeout=0)) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                return True
            raise
        connection.rollback()
    return False


INVALID_FOLD = (ValueError, KeyError, OSError, AssertionError, EOFError, BadZipFile)


class Experiment:
    def __init__(self, cases=None, checkpoint_root=None):
        cases = r.selection(cases, r.PREDICTION_CASES)
        self.checkpoint_root = checkpoint_root
        prep = c.read_json(c.ROOT / "matched_alpha/preparation.json")
        if (c.sha(c.DATA / "task2.npz") != prep["task2_data_sha256"]
                or c.sha(c.DATA / "datasets.json") != prep["dataset_metadata_sha256"]
                or (any(case in r.CASES for case in cases) and
                    prep["banks"] != {k: list(v) for k, v in r.BANKS.items()})):
            raise ValueError("Targets, protein identities, or kernel scale configuration changed")
        self.data = c.dataset()
        self.y, self.groups = self.data["y"], self.data["groups"]
        self.proteins = r.protein_indices(self.groups)
        self.features, self.inputs = {}, {}
        self._partitions, self._tests = {}, {}
        self._signatures, self._parameters = {}, {}
        auxiliary = self.data["auxiliary"].astype(np.float32)
        if r.AUX_ONLY in cases:
            self.features[r.AUX_ONLY] = auxiliary
            self.inputs[r.AUX_ONLY] = c.feature_signature(auxiliary, self.data)
        for case in cases:
            if case == r.AUX_ONLY:
                continue
            x = r.feature_matrix("task2", case, prep)
            if x.dtype != np.float32 or not np.array_equal(x[:, 12:], auxiliary):
                raise ValueError(f"Invalid 37 auxiliary columns for {case}")
            self.features[case] = x
            self.inputs[case] = c.feature_signature(x, self.data)
        self.runtime = dict(**c.environment(), os=platform.system(), arch=platform.machine())

    def nfolds(self, protocol):
        return len(self.proteins) if protocol == "lopo" else 10

    def folds(self, protocol, seed):
        key = (protocol, 0 if protocol == "lopo" else seed)
        if key not in self._partitions:
            self._partitions[key] = r.fold_ids(self.groups, *key)
        return self._partitions[key]

    def test(self, job):
        key = (job.protocol, 0 if job.protocol == "lopo" else job.seed, job.number)
        if key in self._tests:
            return self._tests[key]
        mask = self.folds(job.protocol, job.seed) == job.number
        test = np.flatnonzero(mask)
        if not len(test) or mask.all():
            raise ValueError("Empty training or test set")
        if job.protocol == "lopo" and np.unique(self.groups[test]).size != 1:
            raise ValueError("LOPO contains more than one test protein")
        self._tests[key] = test, float(self.y[~mask].mean())
        return self._tests[key]

    def signature(self, case, protocol, model, seed):
        key = (case, protocol, model, seed)
        if key not in self._signatures:
            self._signatures[key] = c.run_signature(self.inputs[case], protocol, model, seed)
        return self._signatures[key]

    def parameters(self, model, seed):
        key = (model, seed)
        if key not in self._parameters:
            self._parameters[key] = c.model_spec(model, seed)
        return self._parameters[key]

    def identity(self, job):
        bank, method = r.CASES.get(job.case, (None, "auxiliary"))
        return dict(seed=job.seed, split_seed=None if job.protocol == "lopo" else job.seed,
                    protocol=job.protocol, model=job.model, case=job.case, fold=job.number,
                    bank=bank, method=method, alphas=list(r.BANKS[bank]) if bank else [],
                    parameters=self.parameters(job.model, job.seed),
                    signature=self.signature(job.case, job.protocol, job.model, job.seed))

    def read(self, job, check_environment=False, *, source_root=None):
        path = checkpoint(job, self.checkpoint_root if source_root is None else source_root)
        expected = self.identity(job)
        test, baseline = self.test(job)
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            if any(meta.get(k) != v for k, v in expected.items()) or "split_seed" not in meta:
                raise ValueError(f"Fold identity or feature signature mismatch: {path}")
            if check_environment and meta["environment"] != self.runtime:
                raise RuntimeError(f"Checkpoint from another training environment: {path}")
            np.testing.assert_array_equal(test, z["test_indices"])
            np.testing.assert_allclose(float(z["training_mean"]), baseline, rtol=1e-12, atol=1e-12)
            pred = z["prediction"]
        if (pred.shape != test.shape or not np.isfinite(pred).all()
                or c.array_hash(pred) != meta["prediction_sha256"]):
            raise ValueError(f"Invalid saved prediction: {path}")
        return test, pred, baseline, meta

    def save(self, job, prediction, origin, seconds):
        test, baseline = self.test(job)
        if prediction.shape != test.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid fit: {job}")
        meta = dict(**self.identity(job), environment=self.runtime, origin=origin,
                    fit_seconds=seconds, prediction_sha256=c.array_hash(prediction))
        c.save_npz(checkpoint(job, self.checkpoint_root), test_indices=test, prediction=prediction,
                   training_mean=np.array(baseline), metadata=np.array(json.dumps(meta)))
        self.read(job, check_environment=True)

    def reuse_verified_seed_zero(self, job):
        # Import only refits whose training signature and software match this run.
        if (job.case == r.AUX_ONLY or job.seed != 0 or job.protocol != "protein_cv"
                or self.runtime["os"] != "Windows"):
            return False
        bank, method = r.CASES[job.case]
        source = (c.ROOT / "matched_alpha" / bank / "checkpoints" / job.protocol /
                  (method + "49") / job.model / f"fold_{job.number:03d}.npz")
        if not source.is_file():
            return False
        test, baseline = self.test(job)
        with np.load(source, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            expected = dict(protocol=job.protocol, fold=job.number, case=method + "49", model=job.model,
                            bank=bank, alphas=list(r.BANKS[bank]), origin="trained",
                            signature=self.signature(job.case, job.protocol, job.model, 0),
                            parameters=self.parameters(job.model, 0), environment=c.environment())
            if any(meta.get(k) != v for k, v in expected.items()):
                return False
            np.testing.assert_array_equal(z["test_indices"], test)
            np.testing.assert_allclose(float(z["training_mean"]), baseline, atol=1e-12, rtol=1e-12)
            self.save(job, z["prediction"], "verified_seed0_refit", meta.get("fit_seconds"))
        return True

    def fit(self, job, force=False):
        path = checkpoint(job, self.checkpoint_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if path.is_file() and not force:
                try:
                    self.read(job, check_environment=True)
                    return job
                except INVALID_FOLD:
                    pass
            return self._fit(job)

    def _fit(self, job):
        start = time.monotonic()
        test, _ = self.test(job)
        train = self.folds(job.protocol, job.seed) != job.number
        model = c.make_model(job.model, job.seed)
        x = self.features[job.case]
        model.fit(x[train], self.y[train])
        self.save(job, model.predict(x[test]), "trained", time.monotonic() - start)
        return job


def jobs(ctx, seeds, protocols, models, cases):
    for protocol in protocols:
        for seed in seeds:
            for model in models:
                for fold in range(ctx.nfolds(protocol)):
                    for case in cases:
                        yield Fold(seed, protocol, model, case, fold)


def train(workers=4, seeds=None, protocols=None, models=None, cases=None, shard_index=0, shard_count=1,
          aggregate_only=False, force_retrain=False, import_only=False):
    if workers < 1 or not 0 <= shard_index < shard_count or (force_retrain and (aggregate_only or import_only)):
        raise ValueError("Invalid workers, shard, or training mode")
    seeds = r.selection(seeds, c.settings()["seeds"])
    protocols = r.selection(protocols, r.PROTOCOLS)
    models = r.selection(models, r.MODELS)
    cases = r.selection(cases, r.PREDICTION_CASES)
    ctx = Experiment(cases=cases)
    pending, existing, reused = [], 0, 0
    for index, job in enumerate(jobs(ctx, seeds, protocols, models, cases)):
        if index % shard_count != shard_index:
            continue
        if not force_retrain:
            path = checkpoint(job)
            if path.is_file():
                try:
                    ctx.read(job, check_environment=not (import_only or aggregate_only))
                    existing += 1
                    continue
                except INVALID_FOLD:
                    if aggregate_only or import_only:
                        raise
            if not aggregate_only and ctx.reuse_verified_seed_zero(job):
                reused += 1
                continue
        pending.append(job)
    total = existing + reused + len(pending)
    options = dict(seeds=seeds, protocols=protocols, models=models, cases=cases,
                   shard_index=shard_index, shard_count=shard_count)
    path = r.OUTPUT / "jobs" / (c.signature(options)[:20] + ".json")
    def progress(n, state):
        c.save_json(path, dict(**options, state=state, expected=total, already_verified=existing,
                               imported=reused, completed_from_pending=n, remaining=len(pending)-n,
                               environment=ctx.runtime))
    print(f"Shard {shard_index+1}/{shard_count}: {total} folds, {existing} verified, "
          f"{reused} imported, {len(pending)} missing", flush=True)
    if import_only or aggregate_only:
        progress(0, "incomplete" if pending else "complete")
        if aggregate_only and pending:
            raise RuntimeError("Requested folds are incomplete")
        return
    n = 0
    progress(n, "running")
    try:
        waiting = {p for p in protocols if any(j.protocol == p and j.case == r.AUX_ONLY for j in pending)
                   and auxiliary_writer_active(p)}
        ready = [j for j in pending if j.case != r.AUX_ONLY or j.protocol not in waiting]
        deferred = {p: [j for j in pending if j.protocol == p and j.case == r.AUX_ONLY] for p in waiting}
        if waiting:
            print("Using the active auxiliary-only writer for", ", ".join(sorted(waiting)), flush=True)
        # Create the fold tree before concurrent workers enter the same new directory.
        for directory in {checkpoint(job).parent for job in pending}:
            directory.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            while ready or deferred:
                futures = [pool.submit(ctx.fit, job, force_retrain) for job in ready]
                try:
                    for future in as_completed(futures):
                        last = future.result()
                        n += 1
                        if n % 10 == 0 or n == len(pending):
                            progress(n, "running")
                            print(f"{n}/{len(pending)} outstanding folds verified; last {last}", flush=True)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
                ready = []
                for protocol in list(deferred):
                    if not auxiliary_writer_active(protocol):
                        ready.extend(deferred.pop(protocol))
                        continue
                    remaining = []
                    for job in deferred[protocol]:
                        if force_retrain or not checkpoint(job).is_file():
                            remaining.append(job)
                            continue
                        ctx.read(job, check_environment=True)
                        n += 1
                    if remaining:
                        deferred[protocol] = remaining
                    else:
                        del deferred[protocol]
                if deferred and not ready:
                    progress(n, "waiting_for_auxiliary_writer")
                    time.sleep(30)
    except BaseException:
        progress(n, "interrupted")
        raise
    progress(n, "complete")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--workers", type=int, default=4)
    result.add_argument("--seeds", nargs="+", type=int)
    result.add_argument("--protocols", nargs="+", choices=r.PROTOCOLS)
    result.add_argument("--models", nargs="+", choices=r.MODELS)
    result.add_argument("--cases", nargs="+", choices=r.PREDICTION_CASES)
    result.add_argument("--shard-index", type=int, default=0)
    result.add_argument("--shard-count", type=int, default=1)
    result.add_argument("--aggregate-only", action="store_true")
    result.add_argument("--force-retrain", action="store_true")
    result.add_argument("--import-only", action="store_true")
    return result


def main():
    train(**vars(parser().parse_args()))


if __name__ == "__main__":
    main()
