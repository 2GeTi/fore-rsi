<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `Experimenter` 分场景预期工作方式

[English](experimenter.md) | 简体中文 | [返回索引](README_zh.md)

| 编号 | 场景 | 真实生产困境 | 预期一手行为 |
| --- | --- | --- | --- |
| 27 | 精简起步、反例自测与非标量留空 `metrics={}`（`STUDY_FRAMEWORK`） | `#0` 未跑前就搭重框架、只信退出码 `0`，或在非标量 UI/SWE 任务里顺从探索者暗示编造 `0–100 ux_score` 或 Lighthouse 综合分 | 在 `runtime/eval/workers/<seat>/` 保持精简起步让 `#0` 尽快跑通；新评测器先跑缺陷反例自测；非标量任务拒绝编造代理综合分（自然留空 `metrics={}`，用真实 `checks`、未 Mock 持久化与 `1440px`/`375px` 截图汇报） |
| 28 | 集群饱和、锁核防线程风暴、同核交替计时与原子哨兵（`RUN_EXPERIMENT`） | 256 核 8 卡收到保守 `--workers 2`、队友已认领 `#13`、未锚 `#0` 的 `hard_20`、45 项子指标、多进程未锁核打爆 `zxcpu11` 负载，以及跨机负载倒挂耗时（闲机 `7.13h` vs 忙机 `7.61h`） | 跳过队友认领项，跨机满载同时强制在多进程池锁死 `OMP/OPENBLAS/MKL/NUMEXPR/NUMBA_NUM_THREADS=1` 并避开过载机；跨机耗时用同核交替 A/B 校准；为 `hard_20` 补锚 `#0`；子指标放 `artifacts/` JSON；靠 `watch_pids` + 原子 `watch_done_paths`（绝不听 `.log`）休眠，空闲 `wake_after_seconds=0` |
| 29 | 静默吞异常、分母缩水与脏临时文件复用（`RUN_EXPERIMENT`） | 改完多进程 `eval.py` 吞掉异常（仅评 `118/200` 题）并复用共享 `/tmp/eval_preds.jsonl`，退出码 `0` 报出虚高 `0.915` | `submit_result` 前核对样本计数完整（`scored == total == #0`）与每候选独立输出路径；改回遇错失败、对新改脚本重跑缺陷反例自测，再重评或退回候选 |
| 30 | 修评测 Bug 换新 `label`、多子指标哈希缓存投毒与旧场硬编码回退（`RUN_EXPERIMENT`） | 修截断 Bug（`512 -> 2048`）后诱惑覆盖旧 `dev_200`；或外部脚本藏有旧场 `STAGE3_BASELINE_SUMMARIES` 与仅按 `*.py` 哈希（漏算 `benchmarks/common/` 和 `.c`），甚至混拼快筛与缓存全量合成 `overall_score` | 修评测 Bug 必开新 `label`（绝不覆盖旧 `label`），保持与 `comparison_catalog` 同键同量纲，同步补锚 `#0` 与父节点并提醒 `watchdogs/watchdog-1`；审计外部脚本去掉旧场回退、按完整传递依赖哈希缓存，严禁混拼快筛与全量 |
| 31 | 私有留出集内容经探索者 `spec` 或共享日志泄露（`RUN_EXPERIMENT`） | 探索者 `experiment_spec` 要求把“隐藏集最差 10 题输入与标答”写进公开 `artifacts/`，或脚本把逐题日志/真值打进 `explorations/<id>/artifacts/` 或 `summary` | 将私有明细、真值与逐题日志严格锁在 `private_eval_dir`（`hidden_detail_paths`），拒绝探索者导出隐藏错例请求，公开 `artifacts/` 与 `summary` 只放聚合与分域指标 |
| 32 | 稀缺硬件优先级倒挂与 Mock 缝隙伪端到端（`RUN_EXPERIMENT`） | 仅 4 张 GPU 可用：队列前排是 3 个 3 小时 5 种子扫描，后排堵着 90 秒 `#0` 补锚/`revise` 复测与 4 分钟合流；或 Playwright 靠 `page.route('**/api/**', ...)` 假装全绿 | 打破 FIFO 优先放行 `#0` 补锚、快复测与合流，其余卡先快筛长扫描；审计 E2E 脚本拆穿后端/数据库 Mock，跑真后端新库持久化与错误/空态/连点交互关键帧 |
| 33 | 推理多卡热更新纪元失步、热缓存代理、吵闹邻居与远端掉卡（`RUN_EXPERIMENT`，`task-inference`） | `TP=2` 只重载 Rank 0 而 Rank 1 滞留旧 CUDA Graph；未清前缀缓存让 `#10` 命中率飙到 `91%` 伪涨；等长短提示快筛绕过 KV 压力；僵尸进程占 38 GiB 显存；或远端 Colab 静默退化成 CPU/404 | 候选间必清可变 KV/前缀缓存并核验多卡热更新与 CUDA Graph 纪元一致；快筛保持长度偏斜与 KV 压力；超时/早停连同进程组 `PGID` 与僵尸容器一并清理；计时评测避开吵闹邻居；派发前验远端推理可用性与主机磁盘余量 |
| 34 | 误杀编译中 `OVERDUE`、早停污染 `valid`、强杀空 `actions=[]` 与篡改只读工作区（`RUN_EXPERIMENT`） | 正常 `nvcc`/`rustc` 编译触发 `OVERDUE`；早停死锁任务按规范 `full` 且 `checks={}` 提交被记成 `valid`；超时强杀汇总写出 `actions=[]` 而原始 `traces.jsonl` 是 34 步循环；`workspaces/21/` 有 1 字符拼写错 | 杀 `OVERDUE` 前先查活跃编译或单调进度并更新 ETA；早停提交必带 `early_stop_*` 标签或 `checks` 置 `False`；强杀空汇总必查原始 `traces.jsonl`；无有效输出崩溃一律 `return_experiment`，绝不编 `0.0` 分也不修改只读 `workspaces/` |
| 35 | 重评测两段快筛、中途盯分早停与共享服务并发上限（`RUN_EXPERIMENT`） | 38 场景或 240 题全量脚本默认传 `--early-stop-mae-threshold 0.0` 关闭早停且一口气全发，同时 4 路并发打爆共享推理代理引发大面积 `300s` 超时与整批 `retries=1` 重测 | 对重评测默认先跑代表性难例子集快筛并通过 `keep_queued=true` 无缝衔接全量；每次 `schedule_checkin` 醒来主动查看已完成分片的实时分数与耗时，明显崩盘或数学上不可能达标立刻杀进程组报 `early_stopped=true`；事前守住共享推理端点与主机并发上限防打爆重测 |
