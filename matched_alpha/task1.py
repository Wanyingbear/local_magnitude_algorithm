"""Compare within-protein Task 1 fits using the two matched alpha ranges."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from matched_alpha.prepare import BANKS
from pipeline import common as c, repeated as r
from pipeline.repeated_task1 import evaluate


def within_protein_pcc():
    prep = c.read_json(OUT / "preparation.json")
    row_file = OUT / "task1_rows.npz"
    if c.sha(row_file) != prep["task1_rows_sha256"]:
        raise ValueError("Task 1 row identities or targets have changed")
    with np.load(row_file, allow_pickle=False) as data:
        y = data["y"]
        proteins = r.protein_indices(data["groups"])
    records = []
    for bank, alphas in BANKS.items():
        row = dict(alpha_range=f"{alphas[0]:.1f}–{alphas[-1]:.1f}",
                   proteins=len(proteins), residues=len(y))
        case = "local_low" if bank == r.LOW else "local_high"
        features = r.feature_matrix("task1", case, prep)
        scores = [c.fit_linear(features[ix], y[ix])[1]["pcc"] for ix in proteins.values()]
        if not np.isfinite(np.asarray(scores, dtype=float)).all():
            raise ValueError(f"Undefined within-protein PCC for {case}")
        row["local_pcc"] = float(np.mean(scores))
        records.append(row)
    return pd.DataFrame(records)


def draw_comparison(table):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
        levels = np.arange(len(table))
        ax.scatter(table.local_pcc, levels, color="#CB503B", marker="s", zorder=3)
        for level, value in zip(levels, table.local_pcc):
            ax.annotate(f"{value:.3f}", (value, level), xytext=(0, 9),
                        textcoords="offset points", ha="center")
        ax.set_yticks(levels, table.alpha_range)
        ax.set(ylabel="Local α range", xlabel="Mean within-protein PCC",
               ylim=(len(table) - .65, -.50))
        ax.margins(x=.18)
        ax.grid(axis="x", color="#DFE5E9", linewidth=.7)
        fig.savefig(OUT / "task1_fitting_pcc.png", dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-out", action="store_true",
                        help="reproduce the separate protein ten-fold and LOPO experiment")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.held_out:
            return evaluate()
        summary = within_protein_pcc()
    r.write_csv(summary, OUT / "task1_fitting_pcc.csv")
    draw_comparison(summary)
    print(summary.to_string(index=False, float_format="{:.6f}".format))
    return summary


if __name__ == "__main__":
    main()
