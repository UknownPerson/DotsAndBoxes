# 从局面到走法

[返回首页](../README.md) · [协议](protocol.md) · [模型训练](../training/README.md)

## 1. 分数视角

[State](../src/game/state.hpp) 用一个 64 位整数保存 60 条边，另存当前行棋方和对方的得分。搜索只需求未来的净得分。设子局面的未来净得分为 v，本手得 q 格。

- 得分时仍然轮到自己，当前着法价值为 q + v。
- 未得分时换对方行棋，当前着法价值为 −v。

这一视角允许同一占边结构在不同比分下复用未来格差的上下界。独立的 [Python 穷举器](../game/reference.py) 使用相同规则核对 C++ 结果。

## 2. 混合评价

[轻量网络](../src/model/early/evaluator.hpp) 使用 32 项结构特征和候选边信息。前 16 条边另有开局棋盘评分。已画 8–25 条边，且 CPU 支持 AVX2 和 FMA 时，[混合评价器](../src/model/transformer/hybrid.hpp) 加入 Transformer。

| 项目 | 随附 s64f 配置 |
| --- | --- |
| 输入 | 全局 token 1 个，边 60 条，方格 25 个 |
| 网络 | 4 层，宽度 64，4 个注意力头，相对位置偏置 |
| 混合 | 价值按 Transformer 90%、小网络 10% 混合。合法边的策略概率各占 50% |
| 推理 | 单精度 C++ 前向计算。AVX-512 路径先做一致性自检 |

输入特征包括边的方向、相邻格度数、链长、是否成环和比分。只在最后一层省略不需要读出的查询，所有 token 仍然提供键和值。

## 3. 从搜索到证明

[树搜索](../src/search/mcts.hpp) 使用 PUCT 分配访问。先验影响检查顺序。已证明的胜负与未证实的估值分别保存。根节点可使用上一轮证明留下的上下界，排除已证负边。

[精确求解器](../src/search/exact.hpp) 用 Alpha-Beta 搜索、八种几何对称和角落等价边缩小搜索空间。[混合链化简](../src/search/mixed_chain.hpp) 检查吃完和留给对方 2 格或 4 格的方案。无法确认独立性或留格走法时回到常规搜索。纯链环局面按链长和环长的组合缓存求值。

双核比赛配置中，主线程按先验顺序证明候选边，辅助线程先判断整个局面的胜负，再按错开一位的顺序检查着法。两路共享置换表。己方已确保获胜时，剩余时间还可用于优化净胜格数。

## 4. 棋钟调度

[资源探测](../src/platform/resources.hpp) 读取 Linux CPU 亲和性与 cgroup 限额。可用 CPU 配额达到约 2 核且检测到至少 1700 MiB 内存时，默认 900 秒比赛配置可使用双核和查表计时。无法确认可用内存时采用保守配置。Windows 默认走保守配置。

[拟合输入](../tools/time_model.json) 保存实测求解时间分布、选边误差估计和局面转移参数。动态规划按已画边数和剩余时间选择搜索预算，生成 40 × 178 个表项。使用以下命令可以重新生成并核对查找表。请先运行 Make 创建 build 目录。

```sh
python3 tools/fit_time_policy.py --output build/policy.json --header build/time_policy_data.hpp
python3 -m unittest discover -s tests -v
```

测试会重新计算策略并与源码中的表比较。Windows 上将 `python3` 换成 `python`。该策略针对原比赛环境拟合，搜索速度、资源限制和对局分布都会影响适用性。进入证明阶段并不保证能在本手预算内证明胜负。

## 验证与参考资料

测试覆盖 1×1、1×2、2×2 棋盘的 4240 个占边状态和固定种子生成的 16 个 5×5 残局。小棋盘检验未来分差和最优边集合，5×5 还检查二元判定和保胜边。测试不构成对所有 5×5 局面的证明。

- Barker 与 Korf 的 [Solving Dots-And-Boxes](https://content.jbarker.net/papers/Barker_Korf_Dots_And_Boxes.pdf) 介绍 Alpha-Beta 和点格棋专用化简。
- [BoxesZero](https://www.mdpi.com/1099-4300/27/3/285) 讨论逆向训练、树搜索和短链残局。
- [Dotsformer](https://www.mdpi.com/2076-3417/16/7/3395) 探索利用注意力机制建模链环结构。

这些文献供理解算法背景使用。本仓库未附带与上述程序的同条件对战结果。
