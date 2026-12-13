# 监督与改进 Task-Inference 推理工作流

[English](rsi-inference.md) | 简体中文

基于内层推理会话的真实运行记录改进内置 `task-inference` 工作流（`src/forersi/workflows/task/inference`），交付可直接传给 `forersi --workflow <dir>` 或在线热切换的工作流目录。

## 启动方式

```bash
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-default/rsi-inference_zh.md
```

伴随在跑推理会话同步演进时，可在任务文件或 Coordinator 窗格补充内层启动命令。

## 任务要求

- 起始 `#0`：原样快照 `src/forersi/workflows/task/inference`。所有候选工作流目录需保持自包含，同时支持 `forersi --workflow <dir>` 独立启动与运行期在线热切换。
- 优化目标：提升内层单位时间的真实指标突破效率，消除多角色并发探索与 GPU 评测中的空转、撞车与冷启动浪费，提高 Token 与算力投入产出比。
- 可改范围（候选目录内）：`workflow.py` 及子模块、`prompts/` 模板块覆盖（`{% extends "task-default/..." %}` 或 `{% extends "task-inference/..." %}`）与 `knowledge_base/`。
- 固定边界：不修改 `src/forersi/` 核心运行时源码，不直接编辑在跑内层候选代码工作树，不堆砌单次案例技巧清单或工作区正则/AST 拦截器。

## Agent 团队

1 个 Supervisor（`high`）与 1 个跨模型家族 Checker（`high`）。

## 验证方式

1. 查阅内层会话原始对话、候选 `git diff` 与分阶段耗时/成本明细，定位协作或评测机制根因。
2. 在本地 Bash 验证候选目录加载、各角色模板渲染与钩子行为正常后再进入实跑。
3. 通过对在跑内层会话在线热切换或受控对比实跑，核验指标推进速度、GPU 利用率与成本收益。
