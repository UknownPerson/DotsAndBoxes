# DotsAndBoxes · 点格棋

**[English](README.en.md)** · [输入输出](docs/protocol.md) · [搜索算法](docs/engine.md) · [训练与权重](training/README.md) · [MIT](LICENSE)

一个面向 **5×5 格（6×6 点）** 的 C++17 点格棋引擎。可以在终端对弈、分析任意合法局面，也可以对小棋盘和残局计算最优分差。

本仓库从比赛版本 **v36c** 整理而来。结构特征网络、开局网络、s64f Transformer 和棋钟策略表全部编译进可执行文件。对弈和求解只用 CPU，无需下载模型或安装 PyTorch。

## 快速开始

目标平台为 x86-64，CPU 需支持 POPCNT。建议使用 GCC 12 或更高版本、GNU Make 和 Python 3.10+。Python 仅用于构建辅助、终端界面和测试。缺少 AVX2 或 FMA 时，引擎自动使用轻量网络。

**Linux**

```sh
make
python3 -m game.play --ms 150
make test
```

**Windows PowerShell**（MSYS2 UCRT64，确保 `g++`、`mingw32-make`、`python` 在 PATH 中）

```powershell
mingw32-make
python -m game.play --ms 150
mingw32-make test
```

终端棋盘会显示每条空边的编号。输入编号落子，输入 `q` 退出。加 `--second` 执后，或加 `--self-play` 观看电脑自弈。每封闭一个方格得一分并继续落子，先得 13 分的一方获胜。

只需要引擎时，可在仓库根目录直接编译。

```sh
g++ -std=gnu++17 -O2 -mpopcnt -pthread src/main.cpp -o dots
```

## 让程序分析一手棋

每行输入一个 JSON 对象。以下示例均使用 Make 构建的程序。

```sh
build/dots --analyze < examples/analyze.jsonl
build/dots --solve --proof-extension mixed < examples/solve.jsonl
```

```powershell
Get-Content examples/analyze.jsonl | .\build\dots.exe --analyze
Get-Content examples/solve.jsonl | .\build\dots.exe --solve --proof-extension mixed
```

例如，1×1 棋盘已画 0、1、2 三条边，十进制掩码为 7。

```json
{"w":1,"h":1,"mask":"7","own":0,"other":0}
```

`--solve` 的关键返回字段如下。补上 3 号边即可得一分。

```json
{"exact":true,"margin":1,"optimal":[3],"winning":[3]}
```

## 搜索如何决定走法

- **估值和排序**　把全盘、60 条边和 25 个格子表示为 86 个 token。已画 8–25 条边时，17.7 万参数的 Transformer 与小网络共同评价局面。
- **树搜索**　PUCT 使用策略先验分配访问次数。得分后继续行动，回传时保留当前一方的视角。
- **精确求解**　Alpha-Beta 搜索、对称归一化、链环化简和共享置换表共同判断胜负。有保胜证明时优先采用对应边。时间用尽但未证明的结果保持未知。
- **累计棋钟**　比赛模式按资源选择策略。双核赛事配置使用离线动态规划生成的时间表，按已画边数与剩余时间分配预算。

详见[算法与适用边界](docs/engine.md)。本仓库没有宣称从 5×5 空棋盘出发总能在时限内求出最优解。

## 代码导航

| 路径 | 内容 |
| --- | --- |
| [src/main.cpp](src/main.cpp) | 引擎入口、比赛配置与 JSON 协议 |
| [src/game](src/game) | 位棋盘、规则、对称变换与特征 |
| [src/model](src/model) · [weights](weights) | C++ 前向推理与内嵌参数 |
| [src/search](src/search) | MCTS、精确求解、链环和时间管理 |
| [game](game) | Python 规则、穷举参考和终端对弈 |
| [training](training) | 可选的 PyTorch 训练与权重导出 |
| [tools](tools) | 时间策略表生成器及拟合后的输入模型 |
| [tests](tests) · [examples](examples) | 自动化测试和可直接输入的示例 |

## 许可与致谢

项目原创代码及随附模型参数采用 [MIT 许可证](LICENSE)。随附的 [nlohmann/json 3.12.0](third_party/nlohmann) 保留上游版权和[许可证](third_party/nlohmann/LICENSE.MIT)。开发过程中使用了 OpenAI Codex 辅助编程。训练使用过的比赛棋谱与平台资源未随仓库分发。
