<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 知识包目录

[English](README.md) | 简体中文

ForeRSI 在顶层 `knowledge/` 与 Git 忽略的 `local/knowledge/` 下存放可复用的领域知识包。传入 `--knowledge` 会将挂载的知识包或 `<pkg>/<category>` 子专题切片快照至 `<session>/runtime/knowledge/`，单场任务运行期间则由 `sidecar-knowledge-live` 将场内发现写入 `<output-dir>/<session>/knowledge/`。

每篇文章都将第 5 节的实证出处同第 3、4 节的参数化机理以及第 2、6 节的适用边界清晰分开。各角色把卡片视为可证伪假设，用快速探针核验本地参数，并在发现反证时通知 `knowledge-1` 原地修订或删除过时卡片。

## 公共与私有知识包查找优先级

解析 `--knowledge`、工作流默认配置或 `Coordinator` 动态增挂请求时，ForeRSI 按以下五级顺序查找：

1. 显式传入的文件系统目录路径（例如 `./my-kb` 或 `/abs/path/to/my-kb`）
2. 项目或仓库下的私有目录 `local/knowledge/<pkg>/`（由 Git 忽略；含 `index.md` 时同名覆盖公开包，不含 `index.md` 时作为同名公开包的私有配套叠加层）
3. 项目或仓库下的公共目录 `knowledge/<pkg>/`
4. 用户全局私有目录 `~/.config/forersi/knowledge/<pkg>/`（Windows 为 `%APPDATA%\forersi\knowledge`）
5. ForeRSI 随包发行的内置目录 `knowledge/<pkg>/`（安装至 `share/forersi/knowledge/`）

运行提纯或外部调研知识边车产出持久知识包时，`Coordinator` 通过 `submit_task(output_dir=...)` 显式写入上述任一可写路径或当前会话 `knowledge/` 目录。

## 递归九小节 Markdown 与配套文件结构

每个知识包与会话知识目录都采用零 YAML Frontmatter、零操作系统软链接的纯 Markdown 目录树。操作系统软链接在跨机 `--ssh` 镜像与工作区清理后会断成死链。知识树支持任意深度的专题嵌套，在每个非配套目录下维护精简的 `index.md`，并按需放置同名 `<slug>/` 配套目录：

```text
knowledge/inference/
├── index.md
└── kernel-design/
    ├── index.md
    ├── wgmma-register-bounds.md
    └── wgmma-register-bounds/
        ├── code_refs.md
        └── verify_probe.py

local/knowledge/inference/
└── kernel-design/
    └── wgmma-register-bounds/
        ├── local_code_refs.md
        └── cluster_probe.py
```

每篇文章第一行写 `# 命题式标题`，标题下方（第一个 `##` 之前）用一两句平实自然的话写出核心导读摘要，`rebuild_knowledge_index()` 会自动提取导读并维护各级目录的 `index.md`。导读下方按固定顺序包含同一种语言（英文或简体中文）的九个二级小节：

| 顺序 | 英文标题 | 中文标题 | 内容要求 |
| --- | --- | --- | --- |
| 1 | `## Motivation` | `## 动机` | 具体瓶颈或失效现象，以及常规默认做法为何不够 |
| 2 | `## Applicability` | `## 适用场景` | 三层适用定界：跨厂商硬件与跨框架通用不变量层、迁移异构硬件或规模时需用 `< 15 s` 探针重标定的参数层、特定驱动或版本专属约束层 |
| 3 | `## Principles and Analysis` | `## 原理与分析` | 先用平实语言建立心智模型，再给出剥离单机硬编码的参数化不变量、公式或复杂度边界 |
| 4 | `## Method and Implementation` | `## 方法与实现` | 架构边界、硬不变量与 60 至 80 行以内的参数化核心接口骨架或精悍机制，按需链接 `./<slug>/` 下的 `code_refs.md`、配套源码与 `< 15 s` 探针 |
| 5 | `## Experimental Setup` | `## 实验环境与任务设定` | 受限如实记录测出该组数据的具体出处（任务目标、负载分布、规模、具体软硬件型号版本与强基线，不编造未测平台数据，不写节点流水账） |
| 6 | `## Results and Boundaries` | `## 效果与边界` | 相对强基线的真实净收益、跨硬件或跨规模迁移的参数重标定关系，以及退化或失效的明确边界 |
| 7 | `## Pitfalls and Troubleshooting` | `## 常见坑与排查` | 静默出错模式、可观测诊断信号与修复办法 |
| 8 | `## Related Work` | `## 相关工作与知识关联` | 与外部相近路线的取舍对比，并用 `../<category>/<slug>.md` 相对链接织成包内知识网 |
| 9 | `## References` | `## 参考资料` | 带连字符的 `- [1] ...` 编号列表，公开来源附完整出处与可点击 `https://...` 链接，并在正文引用处自然标引 `[1]` |

主文档 `<category>/<slug>.md` 只保留纯认知推演、公式、实验边界与极简接口骨架，不在主文档内混塞几百行业务源码或长串文件路径表。同名配套目录存放独立的代码定位文件 `code_refs.md`，并在确有独立验证价值时按需选配单文件不超过 2 MiB、运行在 15 秒以内的探针脚本 `verify_probe.py`、算子源码或测试向量，无需为每张卡片硬凑空壳脚本。在 `Work progress` 的知识标签页点开卡片时，界面只先展开九小节主文档正文，底下的配套文件列表默认全部折叠为附带来源标签、行数与字节数的单行可点击标题，展开的文件与卡片末尾均提供一键收起并平顺复位视口的操作按钮。

### 五种公私组合、本地叠加层与场内知识场景

同一套 `<slug>.md` 加 `<slug>/` 结构覆盖全部五种公私与本地代码组合，既不重复分叉公开卡片，也不外泄私有路径：

| 组合场景 | 主文档与配套目录位置 | 坐标记录与校验规则 |
| --- | --- | --- |
| 文档公开 + 配套公开 | `knowledge/<pkg>/<dir/...>/<slug>{.md,/}` | `code_refs.md` 记录固定 commit 公开链接、仓内相对路径与核心符号；公开脚本带 Apache-2.0 头；校验器拦截本机或私有路径 |
| 文档私有 + 配套私有 | `local/knowledge/<pkg>/<dir/...>/<slug>{.md,/}` | 受 `.gitignore` 保护；`code_refs.md` 与第 9 节可直接记录私有仓库或项目相对路径、版本摘要与符号，无需公开网址 |
| 文档私有 + 配套公开 | `local/knowledge/<pkg>/<dir/...>/<slug>.md` | 私有文档引用公开上游 `https://...` 链接，或在 `code_refs.md` 中记录 `knowledge/<public_pkg>/...` 仓内相对路径坐标，免去重复拷贝公开代码 |
| 文档公开 + 配套本地私有叠加 | `knowledge/<pkg>/<dir/...>/<slug>.md` + `local/knowledge/<pkg>/<dir/...>/<slug>/` | 无需建 `index.md` 或分叉公开 `.md`，直接在本地叠加目录放置 `local_code_refs.md` 或私有探针；自动合并快照至 `runtime/knowledge/` 并保持公开 Git 仓干净 |
| 场内实时知识与提纯 | `<session>/knowledge/<dir/...>/<slug>{.md,/}` | `sidecar-knowledge-live` 在 `code_refs.md` 记录本场节点相对路径、符号与指纹；`sidecar-knowledge-distill` 按目标公私作用域对齐校验规则 |

### 校验与原子发布

`validate_knowledge_tree` 与 `validate_companion_overlay_tree` 校验路径安全，拒绝软链接与未收录文件，核对包内相对链接，并确认每个配套目录或本地叠加目录都对应已收录卡片。

在 `live`、`distill` 与 `survey` 回合中，`submit_knowledge_turn` 在隔离的私有草稿工作区（`runtime/workflow/draft/`）内完成编辑，清理字节码残留，重建受影响的各级递归 `index.md`，校验涉及路径与链接后再原子发布。`Watchdog` 会异步对照原始证据抽查已发布卡片。

## 挂载知识包与子专题切片

命令行可重复传入 `--knowledge` 挂载完整知识包或 `<pkg>/<category>` 子专题切片：

```bash
forersi --session sglang-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput_zh.md \
  --knowledge inference/kernel-design \
  --knowledge ./project-kb
```

自定义工作流可在 `BaseWorkflow` 子类上声明默认挂载包与检索目录，Coordinator 也可在运行中动态增挂知识包或按探索席位分派子专题切片：

```python
class CustomServingWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-custom-serving"
    knowledge = ("general", "inference/kernel-design")
    knowledge_dirs = (PACKAGE_DIR / "knowledge", *TaskDefaultWorkflow.knowledge_dirs)
```

活跃会话会将已挂载的知识包快照至 `<session>/runtime/knowledge/` 并写入 `manifest.json`。角色席位的 `AgentAllocation.knowledge` 留空时，默认可见会话挂载的全部知识索引加本场 `<session>/knowledge/`；显式指定包名或 `<pkg>/<category>` 切片时，该席位在首轮简报与步骤提示词中只聚焦分配给它的切片索引与 `<session>/knowledge/`（独立盲审 `Checker` 不挂载知识包）。

## 随包内置领域知识包

ForeRSI 在 `knowledge/` 下按领域主题内置四套知识包，共 57 篇九小节文章，每篇均附带独立 `verify_probe.py` 探针脚本并在预检时以 15 秒时限实际运行通过（多数探针在 1 秒内完成）：

| 知识包名 | 文章 / 探针数 | 默认挂载工作流 | 核心内容 |
| --- | --- | --- | --- |
| `general` | 18 / 18 | `task-default`、`task-inference`（`sidecar-knowledge-*` 默认挂载 `general/research-and-learning`） | 三支柱元知识（守恒定律领域深学与跨学科拓荒、原子机制提纯与写时信念修订、可证伪先验与 `< 15 s` 严苛探针）、单一所有者深模块、结构化并发与事务持久化、零泄漏交叉验证、清晰技术写作及程序化教学与可视化媒体 |
| `inference` | 19 / 19 | `task-inference` | 进程内绑定半径热替换、静态图分桶与池生命周期、吸收式与池化稀疏 MLA 及物理槽 0 守卫、分块 WY 线性注意力与混合状态池边界、MoE 通信重叠与跨岛无锁邮箱及对称 EP 容量守卫、块量化、分层 KV 预取、投机解码、分离式预填充解码，以及教师强制 KL 与 token 守恒校验 |
| `quantum` | 14 / 14 | 按需挂载（`--knowledge quantum`） | ZX 演算相位传送与 Boyar-Peralta/PMH 线性奇偶提取、Cartan KAK 与量子香农酉矩阵综合、SABRE 双向路由与对易 DAG 化简、等价图饱和与相位多项式 `T` 门消减、临时逻辑与门测量退计算及双极加减法器、催化相位梯度与分段极小极大函数相位综合、SelectSwap QROAM 与 2√L 测量反查表、复合塔域 Karatsuba 乘法及相干伴随式解码与原位加性 FFT 陪集扫描 |
| `workflows` | 6 / 6 | `rsi-default`、`forersi-maintain` | 自包含候选工作流目录契约、`WorkflowOverlay` 钩子委托与 `< 1 ms` 故障回滚、在线热切换与停机恢复及干净重开决策边界、节点外开销与单锚定席位编队、绑定半径热重载洁净状态核验、自适应评测阶梯与亲和聚簇早停队列，以及垫脚石谱系封存与看门狗一级熔断 |
