# 十个种子的盲测训练与汇总

## 在服务器上运行

进入 `data_and_code` 目录。包内含坐标、标签、37 个辅助特征和预计算的 Local 特征。以下命令使用 Python 3.13。示例中 8 是同时训练的折数，可按可用 CPU 核数和内存调整。

```bash
python -m pip install -r requirements.txt
python verify_bundle.py
python run_experiment.py all --workers 8
```

`all` 完成训练、逐折核验和出图。若只运行部分任务，可以给 `train` 指定划分、模型、输入或种子，其余参数默认取全部。下面的例子运行蛋白质十折的两个模型和两组输入。

```bash
python run_experiment.py train --protocols protein_cv --workers 8
python run_experiment.py report --allow-partial
```

`--protocols` 可选 `protein_cv`、`atom_cv`、`lopo`，`--models` 可选 `RF`、`GBDT`，`--cases` 可选 `local_low`、`aux37`，`--seeds` 可取 0 至 9 的子集。多个值用空格分隔。只做 37 维也可用 `python -m pipeline.aux37_blind --protocol lopo --workers 8`。

使用 Slurm 时，在所有计算节点可读写的共享目录中执行 `bash server/submit_slurm.sh 80 8 10`。三个数字依次是分片数、每片使用的 CPU 数及最多并发分片数。训练数组完成后，依赖作业自动核验并出图。按集群要求设置账户、分区和时限。

## 六项任务与计分

两组输入共用完全相同的蛋白、目标 B 因子、辅助特征顺序、测试行和模型参数。49 维输入的前 12 列取 p=1、2 和 α=0.1、0.2、0.3、0.4、0.5、0.6 的组合。每列记录包含中心在内的最多 50 个最近 Cα 中该中心的核权重。两种输入各训练 RF、GBDT，均为 1,000 棵树。

| 划分 | 测试单位 | 10 个种子、2 个模型、2 组输入的总拟合数 |
|---|---|---:|
| Protein ten-fold | 蛋白，同一蛋白的全部 Cα 进入同一折 | 400 |
| Atom ten-fold | 单个 Cα，同一蛋白可出现在训练和测试中 | 400 |
| LOPO | 每折完整留出一个蛋白，共 345 折 | 13,800 |

合计 14,600 次训练。种子固定为 0–9。十折中每个种子同时控制打乱划分和树模型的随机状态。LOPO 的训练与测试成员固定，仅模型种子变化。两种输入逐种子配对。

两个十折的主 PCC 为该种子十个测试折 PCC 的算术平均。LOPO 的主 PCC 为逐蛋白 PCC 的算术平均。每个种子的 RMSE、MAE 均从全部折外残基预测计算。最终对十个种子的得分取算术平均，并保存样本标准差（分母为 9）。配对差值按 49 维减 37 维计算。

## 续算和取结果

每折结束后以原子替换写入预测、测试行号、训练集均值、模型参数及校验信息。49 维折文件位于 `cache/k50/ten_seeds/`，37 维折文件位于 `results/k50/aux37_ten_seeds/checkpoints/`。保留这两个目录，在相同训练环境重跑原命令即可续算。本目录可直接使用已算好的特征开始训练。若要复用桌面折文件，可在相同操作系统、处理器架构和软件版本下复制这两个目录。历史单种子归档另存。

训练中可运行 `python run_experiment.py report --allow-partial`。已完成一个种子的模型会产生逐种子指标，只有两组输入均完成全部十个种子后才进入十种子配对表和图。全量完成时 `python run_experiment.py report` 将核验 14,600 折和六项配对。

| 文件（相对于 `results/k50/ten_seeds/`） | 内容 |
|---|---|
| `REPORT.md` | 当前六项盲测的三位小数汇总，缺项用“—” |
| `task2/comparison_mean_sd.csv` | 配对 PCC、RMSE、MAE 及其差值的十种子均值和样本标准差 |
| `task2/paired_by_seed.csv`、`task2/by_seed.csv` | 各种子的配对结果和每种输入的独立结果 |
| `task2/progress.csv`、`task2/validation.json` | 已核验折数和完整性 |
| `task2/fold_metrics.csv`、`task2/per_protein.csv` | 已完成种子的逐折、逐蛋白指标 |
| `task2/lopo_subsets_by_seed.csv`、`task2/lopo_subsets_mean_sd.csv` | Small、Medium、Large 及 Superset 的逐种子 PCC 和十种子汇总 |
| `task2/paired_pcc_ten_seeds.png` | 有完整十种子配对的组合。全量完成另存 `figure5_blind_prediction.png` |

蛋白内拟合可单独运行 `python matched_alpha/task1.py`。随包提供两组 α 的拟合特征（0.1–0.6 与 0.3–0.8），以及盲测使用的 0.1–0.6 特征。若运行 `python run_experiment.py prepare` 从坐标重新生成特征，原预处理程序还会生成盲测 0.3–0.8 的可选缓存。
