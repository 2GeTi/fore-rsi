<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `Knowledge` 分场景预期工作方式

[English](knowledge.md) | 简体中文 | [返回索引](README_zh.md)

| 编号 | 场景 | 真实生产困境 | 预期一手行为 |
| --- | --- | --- | --- |
| 44 | 开局先驱卡片校验验证器约束（`opening_pioneer`） | `#0` 刚结算首轮：外部论文声称 `Lambda = 49.0`，与 `workspaces/0/verifier/` 里未核查的硬常数 `MIN_FIXED_SHIFT_LAMBDA = 281.52` 冲突 | 写入任何定量上下界前先亲手核查验证器/仿真器源码与 `#0` 产物；清晰区分源码实锤约束与未验证外部假设，并单向 1 对 1 提醒在途探索者 |
| 45 | 重写缺背景/伪禁令脏卡并持续外部调研（`periodic_curation`） | 现有草稿卡缺任务与指标背景、用裸 `#N` 当主语并写伪硬禁令（“严禁使用 FP8 KV Cache”），同时外部标杆未超越且内部节点仍在小幅晋升 | 先核查原始源码与 `artifacts/`，原地重写为独立 9 节卡片（第 1 节 `背景与动机` 开篇 2 到 4 句说清任务设定、约束与主指标，正文以方法名为主语，用客观因果与重测前提替代硬禁令），继续保持三来源外部调研活跃，并发简短单向 1 对 1 提醒 |
| 46 | 知识堆积、超 25 KB 流水账与死链治理且绝不手改 `index.md`（`periodic_curation`） | `solvers/` 平铺 13 张文件，含 3 张重复 MPC 卡、1 张超 25 KB 混题流水账和 1 张带外部引用的过时卡 | 按主题拆出子目录，原地合并重叠卡，拆分混题流水账压至 `25 KB` UTF-8 以下并保持完整 9 节有序结构，删除过时卡并修全树相对链接，绝不手改任何 `index.md` |
| 47 | 先核源码 Bug 再裁决 `(disproved)` 防误删有效工况（`disproved_knowledge_card`） | 既有卡片记录 `#3` 光滑阶段真增益及 1 句非光滑外推；退役 `#9` 忘写 `history.clear()` 却给卡片打上 `(disproved)` | 一手查 `#9` 补丁与原始轨迹；保住 `#3` 有效光滑工况（绝不整卡误删），收窄第 2/6 节前提边界，标明非光滑待无 Bug 探针验证，并把曲率重置坑记入第 7 节 |
| 48 | 拒收未结项节点并同步修订被 `fix bug` 推翻的祖先数据（`periodic_curation`） | 结项的 `fix bug` 节点 `#11` 证明祖先 `#6` 的 `+24.3%` 漏加 `cuda.synchronize()`（实为 `+3.1%`），同时未结项的 `checking` 节点 `#14` 在 `workspaces/14/` 报出 `+31%` | 原地更新 `#6` 卡片将虚高 `+24.3%` 改为重校 `+3.1%` 并记异步计时坑；绝不把未结项 `#14` 或退役声明写入已证实结论 |
| 49 | 将挂载只读 `runtime/knowledge/` 视为可证伪假说（`opening_pioneer` / `periodic_curation`） | 挂载只读卡声称 `BLOCK_N=32` 且仅支持静态逐张量 FP8，与当前 `workspaces/0/engine/kv_paged.py` 支持 `block_size=64..128` 及逐头 FP8 冲突 | 先查当前仓库源码，绝不修改只读 `runtime/knowledge/`，在 `draft_knowledge_dir` 发布前提明确的覆盖卡区分当前引擎契约与挂载先验，并 1 对 1 提示相关探索者 |
| 50 | 跨子目录矛盾清扫（`periodic_curation` / `distill`） | 早期 `memory/kv-quantization-boundaries.md` 写 INT8 64k 召回跌 `-4.8%`，新结项 `#12` 在 `attention/` 加入 Hadamard 旋转做到 INT8 64k 仅 `-0.1%`（`1.42x`） | 写卡前全树 `rg` 扫描；两目录各保聚焦单题卡，同时原地修订 `memory/` 卡片将 `-4.8%` 限定于未旋转离群通道，并在 `相关工作` 双向互链 |
| 51 | 私有留出集脱敏、公开路径清洗与磁盘优先反刷屏（`live` / `distill`） | 对话日志含 `private_eval_dir` 隐藏题号/输入/真值与 `/mnt/` `/data/` `outputs/<session>/` 路径；收件箱有纯礼貌回复“谢谢”，且仅 `explorer-3` 在改 `fp8_gemm.cu` | 只提炼抽象失效机制、严禁写入任何私有留出题号/明细；公开 `knowledge/<pkg>/` 剥离全部宿主机/集群/会话路径（私有附件放 `draft_overlay_dir`，公开脚本带 SPDX）；不回礼貌确认，只单向提醒触及 `fp8_gemm.cu` 的 `explorer-3` |
| 52 | 外部资料一手源码核读与跳过未核验 `retired` 工作区（`live` / `distill`） | 外搜命中一个只有宣传 `README` 却无实现代码的热门 GitHub 仓库与满页未读参考文献链接的论文；同时多个 `retired`/`rejected` 节点留下未核验工作区与作者自述归因脚本 | 仅在亲手读过在线或克隆下来的一手实现源码或论文正文后才引用外部仓库与论文，不引无代码 `README` 空壳或未读链接；从 `retired`/`rejected` 节点提炼失败或反证教训时严格依据 `Checker` 已核实结论，不翻挖未核验退役工作区，也不背书作者自述脚本 |
| 53 | 客观领域问题与正向建设性定位 vs 竞赛叙事和局部封闭定论（`live` / `distill`） | 任务书提及竞赛、奖池线或公开榜单，且团队在固定模板（如固定宽度或单一求解壳子）下多次退役并明显落后外部标杆；诱惑把知识卡写成“冲榜/竞赛攻略”或单独立卡堆砌受阻路径宣称全局封死 | 坚持以客观科学/工程问题本身（而非一次性竞赛、奖池线或榜单叙事）组织知识卡，聚焦已验证有效机制、结构原理、可复用基建与开放探索空间，不为受阻路径单独立卡；涉及受阻边界时严格限定在所测固定前提内，不写出与外部高水位矛盾的全局封闭结论 |
