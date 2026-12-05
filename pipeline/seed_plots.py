"""Draw paired PCCs for complete ten-seed blind evaluations and report coverage."""
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import common as c, repeated as r

PROTOCOL = {"protein_cv": "Protein ten-fold", "atom_cv": "Atom ten-fold", "lopo": "LOPO"}


def paired_figure(pairs, summary, path, seeds):
    panels = list(summary[["protocol", "model"]].itertuples(index=False, name=None))
    fig, ax = plt.subplots(figsize=(7.6, max(2.7, 1.1 + .63 * len(panels))), layout="constrained")
    colors = ("#30689C", "#B34532")
    for i, (protocol, model) in enumerate(panels):
        data = pairs[(pairs.protocol == protocol) & (pairs.model == model)].sort_values("seed")
        if sorted(data.seed.tolist()) != sorted(seeds):
            raise ValueError(f"Incomplete or duplicate seed scores for {protocol}, {model}")
        a, b = data.aux37_primary_pcc.to_numpy(), data.local49_primary_pcc.to_numpy()
        offsets = i + np.linspace(-.22, .22, len(seeds))
        ax.hlines(offsets, a, b, linewidth=.8, color="#C1C8CE")
        for values, color, label in zip((a, b), colors, ("Auxiliary (37)", "Local + auxiliary (49)")):
            ax.scatter(values, offsets, color=color, alpha=.48, s=12, linewidths=0)
            ax.scatter(values.mean(), i, marker="D", color=color, s=56, zorder=3,
                       edgecolor="white", linewidth=.8, label=label if i == 0 else None)
    ax.set_yticks(range(len(panels)), [f"{PROTOCOL[p]}   {m}" for p, m in panels])
    ax.set_ylim(len(panels) - .55, -.55)
    ax.set_xlabel("Held-out PCC")
    ax.set_title("Paired seeds and ten-seed means (diamonds)", loc="left", fontsize=11, pad=32)
    ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", linewidth=.5, alpha=.35)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_all():
    dest = r.OUTPUT / "task2"
    status = c.read_json(dest / "validation.json")
    if status.get("status") not in ("partial", "complete"):
        raise ValueError("Run the fold audit before rendering the report")
    table = pd.read_csv(dest / "comparison_mean_sd.csv")
    pairs = pd.read_csv(dest / "paired_by_seed.csv")
    inputs = pd.read_csv(dest / "metrics_mean_sd.csv").set_index(["protocol", "model", "case"])
    order = {(p, m): i for i, (p, m) in enumerate((p, m) for p in r.PROTOCOLS for m in ("RF", "GBDT"))}
    table = table.loc[sorted(table.index, key=lambda i: order[(table.at[i, "protocol"], table.at[i, "model"])])]
    figure = dest / "paired_pcc_ten_seeds.png"
    full_figure = dest / "figure5_blind_prediction.png"
    report = ["# Task 2 盲测", "",
              f"{status['proteins']} 个蛋白，{status['rows']:,} 个 Cα 观测。已核验 "
              f"{status['verified_folds']:,}/{status['expected_folds']:,} 个测试折，"
              f"{len(table)}/{len(order)} 项模型与划分组合已完成两组输入的十种子配对。", "",
              "49 维输入为 12 个 Local Magnitude 特征（k=50，p=1、2，α=0.1–0.6）和 37 个辅助特征。"
              "两组输入使用相同的 37 列、种子和测试行。两个十折方案的主 PCC 为十折 PCC 的算术平均，"
              "LOPO 的主 PCC 为各留出蛋白 PCC 的算术平均。RMSE 和 MAE 按每个种子的全部折外预测计算，再对十个种子取平均。", "",
              "| 划分 | 模型 | PCC 49维 | PCC 37维 | RMSE 49维 | RMSE 37维 | MAE 49维 | MAE 37维 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for protocol, model in order:
        scores = []
        for metric in ("primary_pcc", "rmse", "mae"):
            for case in (r.LOCAL, r.AUX_ONLY):
                key = (protocol, model, case)
                scores.append(f"{inputs.at[key, metric+'_mean']:.3f}" if key in inputs.index else "—")
        report.append("| " + " | ".join([PROTOCOL[protocol], model, *scores]) + " |")
    report.extend(["", "— 表示该项输入尚未完成十个种子。PCC 图和配对差值只纳入两组输入均已完成的组合。", "",
                   "[各组输入的十种子指标](task2/metrics_mean_sd.csv) · [逐种子配对](task2/paired_by_seed.csv) · [均值、样本标准差及配对差值](task2/comparison_mean_sd.csv)"
                   " · [逐折完成情况](task2/progress.csv)", ""])
    if len(table):
        paired_figure(pairs, table, figure, status["seeds"])
        report.extend(["[已完成组合的 PCC 图](task2/paired_pcc_ten_seeds.png)", ""])
    else:
        figure.unlink(missing_ok=True)
    if status["complete"]:
        shutil.copyfile(figure, full_figure)
    else:
        full_figure.unlink(missing_ok=True)
    (r.OUTPUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    return [p for p in (figure, full_figure) if p.is_file()]


if __name__ == "__main__":
    plot_all()
