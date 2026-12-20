# Training and weight export · 训练与权重

[返回首页](../README.md) · [Engine overview](../README.en.md)

The optional training path accepts your own JSONL positions and exports a C++ header. The included demo generates random late positions and labels them with the engine. Its purpose is to check the data, training and export interfaces. Keep the bundled competition weights for normal play.

## 运行最小示例

在仓库根目录完成引擎构建后，使用独立的 Python 环境。下面的命令在 Windows 上可直接运行，Linux 上可将 `python` 换成 `python3`。

```sh
python -m pip install -r training/requirements.txt
python -m training.demo
python -m training.train build/demo/train.jsonl build/demo/validation.jsonl --device cpu --steps 2 --batch 8
python -m training.export_weights build/training/s64f.pt build/demo_weights.hpp
```

示例根据 7–11 条空边的随机棋盘与分数生成 64 个训练样本和 16 个验证样本。示例位置用于跑通流程，实际比赛网络主要工作在更早的阶段。新权重写入 build 目录，不会覆盖比赛参数。部署自训结果时，将导出的头文件替换到 `weights/transformer_weights.hpp` 后重新编译。

## 数据格式

每行一条记录。以下为已画 59 条边、双方各得 12 分的局面。

```json
{"mask":"1152921504606846974","own":12,"other":12,"value":1,"move":0,"winning":[0]}
```

| 字段 | 用途 |
| --- | --- |
| `mask`、`own`、`other` | 同[局面协议](../docs/protocol.md)，使用尚未分出胜负的 5×5 局面 |
| `value` | 当前行棋方最终获胜为 1，否则为 0。连续得分时保留同一视角 |
| `move` | 可选的教师走法。无标签时省略或填 -1 |
| `winning` | 可选的完整保胜边集合。局面尚未全部求解时请省略 |

请按对局或开局族划分训练和验证集。脚本会拒绝两侧完全相同或旋转镜像等价的局面。验证集应同时有正负样本。它用于选择检查点和校准概率。报告泛化性能时应另留测试集。

## 模型与范围

- [network.py](network.py) 保存 s64f 的网络结构。[features.py](features.py) 构造结构特征、链长和环标志。
- [train.py](train.py) 对棋盘和标签同步做八种对称变换，联合优化胜负、教师走法和保胜边集合的总概率。所有训练和验证张量保存在选定设备内存中，适合中小型自有数据集。
- [export_weights.py](export_weights.py) 读取检查点及同名 JSON 中的 Platt 参数。导出只支持 86 token、宽度 64、4 层、4 头的配置。
- 随附的比赛权重由历史精确求解标签、裁定局面和强手棋谱训练得到。这里保留核心结构和训练目标，改为从自有样本直接训练。历史采集、分阶段抽样、原始对局和轻量网络的完整训练流程未随仓库发布。示例不能复现比赛权重或用于推断比赛胜率。

## Bundled parameters

| File | Contents |
| --- | --- |
| [early_weights.hpp](../weights/early_weights.hpp) | Structural value and action networks, opening residual |
| [transformer_weights.hpp](../weights/transformer_weights.hpp) | s64f weights, geometry, normalization and Platt calibration |

Use only data you can lawfully use and distribute. Do not commit private games, account information or local checkpoints.
