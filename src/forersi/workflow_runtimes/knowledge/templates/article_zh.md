<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 用命题式标题写明去单机硬编码的参数化核心机制与验证收益

在标题下方用一到两句平实语言概括解决的问题、跨平台核心机制与三层适用前提，供 `rebuild_knowledge_index()` 在一毫秒内自动提取生成 `index.md`（仅当整张卡片专讲单一厂商专属缺陷时，才在标题中点明该厂商型号）。

## 动机

说明该子问题在真实任务中的耗时或损失占比、既有直观做法卡在哪里，以及理论可挖掘的收益空间。

## 适用场景

按三层写明适用范围：第一层点明跨厂商硬件、跨框架或同构系统领域普遍成立的核心数学、算法或系统不变量；第二层列出迁移到异构硬件或不同数据规模时需用 15 秒内本地探针重标定的关键参数（如线程束或波前宽度、计算单元数、片上缓存容量、Roofline 拐点、并发槽位或批次规模）；第三层单独框出真正属于特定厂商驱动、编译器或内核版本的专属约束，以及会导致负迁移的反例工况。

## 原理与分析

先用两到四句平实语言建立整体心智模型再给出核心数学公式，主动把普适不变量与单场硬件常数剥离为显式符号参数，所有数学符号与张量维度在首次出现时于紧邻正文中点明物理或代数含义，并在用到特定文献定理、基线数据或上游源码机制处自然标注 [1]。

## 方法与实现

写明模块接入边界、硬正确性不变量与 60 至 80 行以内的核心接口骨架（将硬件或负载规模常数暴露为显式可调函数参数而非写死单机字面量），不在主文档内混塞几百行业务源码或长串文件路径表。当前有效的精炼代码定位与版本坐标放入独立配套文件 `./<slug>/code_refs.md`（保持 8 KiB 以内，更新时原位重写并清理过期试探节点，绝不按节点编号无限追加流水账）：公开包记录固定 commit、仓内相对路径与核心符号，私有包与场内知识记录项目或工作区相对路径、版本摘要与函数符号。多模块参考实现、算子内核或 15 秒以内的可运行探针 `./<slug>/verify_probe.py` 放入同名目录 `./<slug>/`（公开源码开头带 Apache-2.0 SPDX 许可证头，不硬凑空壳脚本，也不建操作系统软链接）。公开卡片需关联私有本地代码时，直接将本地配套文件放入 Git 忽略的 `local/knowledge/<pkg>/<category>/<slug>/` 叠加目录即可。

```python
def tiled_prefix_sum(values: list[float], tile_size: int) -> list[float]:
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    running = 0.0
    out: list[float] = []
    for start in range(0, len(values), tile_size):
        for item in values[start : start + tile_size]:
            running += item
            out.append(running)
    return out


def verify_invariants() -> None:
    sample = [1.5, -0.5, 2.25, 0.75, -1.0]
    assert tiled_prefix_sum(sample, tile_size=2) == [1.5, 1.0, 3.25, 4.0, 3.0]
    assert tiled_prefix_sum([], tile_size=4) == []
    try:
        tiled_prefix_sum(sample, tile_size=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on non-positive tile_size")


if __name__ == "__main__":
    verify_invariants()
```

## 实验环境与任务设定

受限且如实地记录测出该组实验数值的具体出处（任务目标、数据集或负载分布、问题规模、具体软硬件型号与版本、以及强对比基线设定 [1, 2]），绝不编造未测平台数据，也不写节点编号时间流水账。

## 效果与边界

给出对照强基线的定量指标变化（如实区分本场实验数据与上游文献或基准报告数据 [1]）、额外代价、跨硬件或跨规模迁移时的参数重标定关系，以及收益衰减或反转的定量边界。

## 常见坑与排查

记录复现与跨场景迁移中最易踩的隐蔽工程坑 [2]、边界保护细节，以及已证伪相近死路的具体物理死因。

## 相关工作与知识关联

横向对比外部相近技术路线的取舍关系 [1, 2]，并用相对链接 `../<category>/<slug>.md` 显式串联同知识包内上下游、正交或互斥的关联卡片。

## 参考资料

- [1] 作者名，论文或技术规范标题，会议或期刊年份，第 3.2 节公式 4，[arXiv:2401.00001](https://arxiv.org/abs/2401.00001)。
- [2] 上游开源实现（`src/module.py` 中的 `compute_step`），[org/repo@abc1234 (src/module.py)](https://github.com/org/repo/blob/abc1234/src/module.py)。
