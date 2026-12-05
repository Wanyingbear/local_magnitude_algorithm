"""Prepare the two Local Magnitude scale banks used by the within-protein fits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
if str(OUT.parent) not in sys.path:
    sys.path.insert(0, str(OUT.parent))
from algorithms import local_ca_regular
from pipeline import common as c

LOW = "alpha_0.1_0.6"
HIGH = "alpha_0.3_0.8"
BANKS = {LOW: (.1,.2,.3,.4,.5,.6), HIGH: (.3,.4,.5,.6,.7,.8)}


def feature_path(bank, task, method="local"):
    if bank not in BANKS or method != "local" or task not in ("task1", "task2"):
        raise ValueError("Unknown local feature bank")
    if task == "task2" and bank == LOW:
        return c.CACHE / "features/local49.npy"
    return OUT / bank / "features" / f"{task}_local.npy"


def save_array(path, values):
    import os
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        np.save(stream, values, allow_pickle=False)
    os.replace(stream.name, path)


def prepare(workers=4):
    if workers < 1:
        raise ValueError("workers must be positive")
    settings = c.settings()
    if tuple(settings["local_alphas"]) != BANKS[LOW]:
        raise ValueError("The blind model uses alpha 0.1 through 0.6")
    meta = c.read_json(c.DATA / "datasets.json")
    task1, input_hashes = {}, {}
    for protein in meta["task1_proteins"]:
        source = c.DATA / "task1" / f"{protein}.npz"
        input_hashes[protein] = c.sha(source)
        with np.load(source, allow_pickle=False) as z:
            task1[protein] = (z["xyz"], z["y"], z["source_rows"])
    groups = np.concatenate([np.repeat(p, len(x)) for p, (x, _, _) in task1.items()])
    y1 = np.concatenate([values[1] for values in task1.values()])
    c.save_npz(OUT / "task1_rows.npz", groups=groups, y=y1,
               source_rows=np.concatenate([values[2] for values in task1.values()]))

    data = c.dataset()
    rows1 = pd.DataFrame({"protein": groups}).groupby("protein", sort=False).indices
    rows2 = pd.DataFrame({"protein": data["groups"]}).groupby("protein", sort=False).indices
    jobs = []
    for protein in dict.fromkeys([*task1, *rows2]):
        first, second = rows1.get(protein), rows2.get(protein)
        if first is not None:
            xyz = task1[protein][0]
            if second is not None and np.array_equal(xyz, data["xyz"][second]):
                jobs.append((xyz, first, second))
                continue
            jobs.append((xyz, first, None))
        if second is not None:
            jobs.append((data["xyz"][second], None, second))
    jobs.sort(key=lambda job: -len(job[0]))

    results = []
    hashes = {}
    c.RESULTS.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        for bank, alphas in BANKS.items():
            def geometry(xyz):
                return local_ca_regular(xyz, k=settings["k"], alphas=alphas)
            t1 = np.empty((len(y1), 12))
            t2 = np.empty((len(data["y"]), 12))
            computed = pool.map(geometry, (job[0] for job in jobs))
            for (_, first, second), values in zip(jobs, computed):
                if first is not None:
                    t1[first] = values
                if second is not None:
                    t2[second] = values
            if bank == LOW:
                for protein, indices in rows1.items():
                    prediction, score = c.fit_linear(t1[indices], y1[indices])
                    c.save_npz(c.CACHE / "task1" / f"{protein}.npz", local_features=t1[indices],
                               local_prediction=prediction)
                    results.append(dict(protein=protein, method="local12", **score))
                diagnostics = []
                for column, (power, alpha) in enumerate((p, a) for p in settings["powers"] for a in alphas):
                    values = t2[:, column]
                    diagnostics.append(dict(power=power, alpha=alpha, minimum=values.min(),
                                            maximum=values.max(), std=values.std()))
                pd.DataFrame(diagnostics).to_csv(c.RESULTS / "feature_diagnostics.csv", index=False)
            x = np.column_stack([t2, data["auxiliary"]]).astype(np.float32)
            for task, values in (("task1", t1), ("task2", x)):
                path = feature_path(bank, task)
                save_array(path, values)
                hashes[f"{bank}/{task}/local"] = c.sha(path)

    scores = pd.DataFrame(results)
    scores.to_csv(c.RESULTS / "task1_metrics.csv", index=False)
    summary = []
    for name, members in meta["task1_subsets"].items():
        sample = scores[scores.protein.isin(members)]
        if len(sample):
            summary.append(dict(subset=name, method="local12", proteins=len(sample), mean_pcc=sample.pcc.mean(),
                                rmse=np.sqrt(np.average(sample.rmse**2, weights=sample.n)),
                                mae=np.average(sample.mae, weights=sample.n)))
    pd.DataFrame(summary).to_csv(c.RESULTS / "task1_summary.csv", index=False)
    data_hashes = dict(task2_data_sha256=c.sha(c.DATA / "task2.npz"),
                       dataset_metadata_sha256=c.sha(c.DATA / "datasets.json"))
    c.save_json(c.CACHE / "preparation.json", dict(status="recomputed", settings=settings, **data_hashes,
                task1_data_sha256=input_hashes, feature_hashes={"local49": hashes[f"{LOW}/task2/local"]},
                environment=c.environment()))
    c.save_json(OUT / "preparation.json", dict(banks=BANKS, k=settings["k"], powers=settings["powers"],
                feature_hashes=hashes, task1_rows=len(y1), task2_rows=len(data["y"]),
                task1_proteins=len(task1), task2_proteins=len(rows2), distinct_coordinate_sets=len(jobs),
                task1_rows_sha256=c.sha(OUT / "task1_rows.npz"), **data_hashes))
    print("Prepared local features for both cohorts.", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    prepare(parser.parse_args().workers)
