<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# User Guide

English | [简体中文](guide_zh.md)

Use this guide to choose the right workflow, write practical task files, mount custom or private skills and knowledge, sign in to all four CLI backends, manage detached or elastic runs, and inspect results in `Work progress` and `report.md`.

- First install and starter demo: see [Quick start](../README.md#quick-start)
- Commands, flags, exit codes, and files: see the [CLI Reference](cli.md)
- Built-in workflow map and Python SDK tutorial: see [Custom Workflows](workflows.md)

## Choose a workflow

Pick between the three primary task and evolution workflows based on what you are optimizing and whether you want outer workflow evolution:

| `--workflow` | When to choose it | What it sets up |
| --- | --- | --- |
| `task-default` | Direct single-layer run for software engineering, algorithm competitions, tabular ML, or general research | Dedicated exploration, experiment, blind `Checker`, and `Watchdog` loop spending 100% of budget on the task |
| `task-inference` | Direct single-layer run for LLM or deep-learning serving on a fixed model, accelerator chip, and workload | Stage and Roofline profiling first (`shared/target_profile.md` and `shared/experiment_runbook.md`), persistent compiler cache under `<cache-dir>/workflows/task-inference/`, and auto-mounted `skills/inference/` tools |
| `rsi-default` (default when omitted) | Standard or long unattended run where workflow rules may become a bottleneck, or evolving a reusable `--workflow` folder from `--reference` runs | Launches a pre-seeded inner `task-default` or `task-inference` session with zero outer cold-start LLM overhead, keeps outer supervision sleeping at 0 tokens while progress is healthy, and evolves workflow prompts and hooks live when recurring process bottlenecks appear |

ForeRSI also ships `forersi-maintain` for repository maintenance alongside `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge-live`, `sidecar-knowledge-distill`, and `sidecar-knowledge-survey` for blind verification, pool repair, live trajectory synthesis, cross-session distillation, and primary-source domain surveys.

Launch `task-inference` directly in a single layer when you want every token focused on your serving cluster:

```bash
forersi --session vllm-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput.md
```

This creates `outputs/vllm-opt/`, profiles the target model and accelerator topology first, and iterates across parallel branches.

Run `rsi-default` against saved sessions to diagnose workflow bottlenecks and produce a standalone workflow directory:

```bash
forersi --session refine-task-flow \
  --workflow rsi-default \
  --reference vllm-opt \
  --task tasks/rsi-default/rsi-inference.md
```

ForeRSI tests candidate workflow edits on real inner runs and saves blind-verified workflow packages under `outputs/refine-task-flow/workspaces/`.

## Write a task

Omit `--task` when you want to describe your goal directly in the Coordinator chat pane. A 3-5 sentence prompt with the default `$80` session budget works out of the box: the Coordinator expands your objective into positive expectations, early `screen` checkpoints, and fairness boundaries in `shared/operator_intent.md`.

For repeatable multi-hour runs, put four concrete facts in a Markdown file and pass `--task my-task.md`:

1. Goal and fairness boundaries: State the baseline and target or stretch metrics alongside non-negotiable invariants and what they protect, such as BF16 precision, context length, read-only blind holdout splits (keeping unseen holdout source items, labels, and per-item traces in private evaluation storage `$FRSI_PRIVATE_EVAL_DIR` or external read-only paths instead of `shared/` or `$ARTIFACTS_DIR`, with only aggregate holdout scores exposed to Explorers), or generation quality parity.
2. Evaluation command and metric priority: Provide reproducible commands that write outputs into `$ARTIFACTS_DIR`, run single-tier canonical evaluation directly when full runs are already fast (so `#0` never runs twice), or define optional progressive/scoped `EvaluationLadder` screening rungs (`scope` such as `invsqrt`, `dqi`, `prefill`, or `fold-0`) feeding top-level canonical runs, and state which metric breaks ties across concurrencies or splits. Standard benchmark commands pass straight through to the zero-token `DeterministicEvalContract` scheduler with sealed read-only `shared/` harnesses. Non-exclusive screening rungs finishing within 300 seconds run in-process during exploration and promote unchanged winners to canonical runs in the same turn, while shared warm-service clusters reorder co-leased batches by topology affinity.
3. Hardware and remote cluster access: List local CPU or GPU limits, or specify how local ForeRSI drives a remote cluster. A practical setup runs `forersi` on your local machine while agents sync candidate edits with `rsync` and execute benchmarks over passwordless `ssh` inside a resident container on the remote GPU node (list the SSH host alias, container name, pre-mounted weight and compiler cache paths, and assignable GPU IDs and ports).
4. Team concurrency and budgets: Assign starting role counts and models (typically 2 to 4 `Explorer` slots, 1 `Experimenter` on small single-host setups under the zero-token `DeterministicEvalContract` or 2+ on multi-host, high-concurrency clusters and interactive queues so live infra diagnostics and fallback queues run in parallel while idle seats sleep at zero tokens, 1 or more cross-family `Checker` slots that scale on review backlogs and sleep at zero tokens when idle, and 1 `Watchdog`), enable `--elastic-slots` when multiple `Explorer` tracks share a single benchmark queue, and keep metric stop conditions separate from time, token, and USD budgets (default `$80`) so raising a budget later never changes the goal. Once `#0` settles and whenever workload phases shift, the Coordinator automatically re-evaluates the `Explorer`, `Experimenter`, and `Checker` ratio from live queueing metrics.

Local CPU modeling task example:

```markdown
# Minimize RMSE on tabular validation split

## Goal
Reduce 5-fold cross-validation RMSE on data/train.csv using feature
engineering and gradient-boosted trees without touching data/test.csv labels.
Reaching CV RMSE <= 0.120 is a solid baseline win; push toward <= 0.112.

## Constraints
- CPU only, up to 8 threads, under 120 seconds per evaluation run
- Keep data/test.csv read-only so held-out evaluation stays leak-free
- Stop condition: reach CV RMSE <= 0.112 verified on held-out folds
- Global budgets: 2 hours active runtime or $80 estimated API spend
- Harness caps: limit claude to $40, failing over to codex if reached

## Agent team
- Explorer: 1 on claude (claude-opus-4-6, medium), 1 on codex (gpt-5.4, medium)
- Experimenter: 1 on codex (gpt-5.4, medium)
- Checker: 1 on pi (deepseek-chat, medium)
- Watchdog: 1 on codex (gpt-5.4-mini, low)

## Evaluation
Run evaluation with ARTIFACTS_DIR set to the node's artifacts folder:

python eval.py --output-dir "$ARTIFACTS_DIR"
```

<details>
<summary>Remote GPU container task template (local ForeRSI with passwordless SSH and rsync)</summary>

```markdown
# Optimize SGLang TP2 throughput and TPOT on remote GPU node

## Goal
Increase c=16 output throughput (tok/s) and reduce c=1 mean TPOT (ms/token)
for BF16 Qwen3.5-35B-A3B on SGLang at 262144 context length. Promote branches
that improve c=16 throughput without regressing c=1 TPOT or GSM8K accuracy.

## Remote cluster and fairness boundaries
- Run ForeRSI locally and drive remote host `gpu-box` over passwordless SSH
  inside resident container `sglang-dev`
- Sync candidate edits via `rsync -az --delete` before running inside
  `sglang-dev` at `/workspace/candidates/$EXPLORATION_ID/`
- Devices: GPUs 0,1 on port 30000 (1 benchmark queue); read-only weights at
  `/models/Qwen3.5-35B-A3B`, compiler cache at `/cache/forersi-jit`
- Keep BF16 weights, 262144 context window, and sampling parity intact
- Stop condition: c=16 output throughput >= 2200 tok/s with GSM8K parity
- Budgets: 12 hours active runtime or $120 estimated API spend

## Agent team
- Explorer (4 total, elastic slots enabled):
    - 1 general slot on codex (gpt-5.4, medium): mount all session skills
    - 1 first-principles slot on agy (gemini-2.5-pro): mount only
      `profile-stage-bottlenecks` and `replay-layer-in-seconds`
    - 2 specialized slots on codex (gpt-5.4, medium) for `kernel-and-attention`
      and `scheduler-and-ipc`, mounting matching subsystem skills
- Experimenter: 1 on codex (gpt-5.4-mini, medium), mounting only
  `cache-compile-and-warm-load`, `hot-reload-live-server`, and `cluster-eval`
- Checker: 1 on agy (gemini-2.5-pro)
- Watchdog: 1 on codex (gpt-5.4-mini, low)

## Evaluation
Sync candidate checkout, run 15s screen or full c=1/c=16 benchmark inside
`sglang-dev`, and copy JSON results back into local `"$ARTIFACTS_DIR"`:

./scripts/run_remote_eval.sh --host gpu-box --output-dir "$ARTIFACTS_DIR"
```

</details>

Before starting a full run, verify your task file and mounted skills with a sub-second 0-token static check or an interactive read-only walkthrough:

```bash
forersi check --workflow task-inference --task my-task.md --skill ./my-skills --static-only
forersi check --workflow task-inference --task my-task.md --skill ./my-skills
```

## Mount custom and private skills

Pass `--skill` on the command line to snapshot each leaf `SKILL.md` directory into `<session>/runtime/skills/`. Across all four CLI backends (`pi`, `codex`, `claude`, and `agy`), ForeRSI isolates workflow seats from unrelated host personal skills and mounts only the skills configured for that seat.

On `agy`, host `~/.agents` and `~/.gemini/config/` skills and plugins are always blocked, and zero-skill headless or ephemeral runs pass `--disable-slash-commands`. Interactive TUI panes and skill-mounted runs on an existing repository still reflect `agy`'s native repo-local `.agents/` discovery because the CLI does not separate repo `.agents/skills/` from `/mcp`.

You can also list discoverable skill names from `local/skills/` or `skills/` under your task's team section so the Coordinator snapshots them on startup. Follow-up `--reference` runs and managed inner sessions inherit snapshotted skills automatically. Custom Python workflows can pre-mount skills through `BaseWorkflow.skills`, which is how `task-inference` bundles the built-in inference toolkit.

ForeRSI resolves `--skill` targets in priority order across five locations (see [Optional Skills](../skills/README.md) for `SKILL.md` frontmatter and the five packaged inference tools):

| Location | Git tracking | Typical use |
| --- | --- | --- |
| Explicit path (`./my-skill` or `/abs/path/to/skills`) | Caller-managed | Mount a local skill directory or expand a parent folder to all leaf `SKILL.md` directories inside it |
| `local/skills/` | Ignored by `.gitignore` | Keep proprietary cluster runbooks, SSH endpoints, and private hardware profilers inside a checkout without committing them |
| `skills/` (project checkout) | Caller-managed | Share team public skills inside your own project repository |
| `~/.config/forersi/skills/` (`%APPDATA%\forersi\skills` on Windows) | Outside repo | Share personal or team private skills across projects on the same machine |
| Packaged `skills/` | Bundled with ForeRSI | ForeRSI's packaged `skills/inference/` acceleration skills |

Mount multiple skills by name (from `local/skills/` or `~/.config/forersi/skills/`) or folder path at launch, or add a new skill onto an existing session during `forersi resume`:

```bash
forersi --session serving-opt \
  --workflow task-inference \
  --task my-task.md \
  --skill cluster-ops \
  --skill ./team-kernel-playbooks \
  --elastic-slots \
  --detach
```

```bash
forersi resume --session serving-opt --skill ./new-trace-skill --detach
```

### Differentiate skills across roles and Explorer groups

Once skills are snapshotted into `<session>/runtime/skills/`, the Coordinator translates the team instructions in `my-task.md` into per-slot skill allocations (`Checker` blind reviews and `forersi check` walkthroughs never mount optional task skills):

- Unfiltered slots mount every session skill: Leaving a role or `Explorer` group without an explicit skill filter mounts all snapshotted session skills onto those slots.
- Filtered slots mount only listed skills: Naming specific skill slugs on a role or `Explorer` group restricts those slots to only that subset. When private heuristic presets are mounted alongside neutral profiling or execution tools, assign a first-principles `Explorer` group only the neutral tools rather than leaving its skill list empty (an empty filter mounts all session skills, whereas an explicit neutral list keeps private presets off that track).

Describe per-group focus areas and skill assignments plainly under `## Agent team` in `my-task.md`:

```markdown
## Agent team
- Explorer (4 slots):
    - 1 full-toolkit slot: mount all session skills
    - 1 first-principles slot: mount only `profile-stage-bottlenecks` and
      `replay-layer-in-seconds` (omit private preset skills)
    - 1 `attention-kernels` slot: mount `replay-layer-in-seconds` and
      `priv-kernel-diag`
    - 1 `scheduler-batching` slot: mount `profile-stage-bottlenecks` and
      `priv-sched-trace`
- Experimenter (1 slot): mount only `cache-compile-and-warm-load`,
  `hot-reload-live-server`, and `priv-cluster-runner`
- Checker (1 slot, cross-family model) and Watchdog (1 slot)
```

## Mount custom and private knowledge

Pass `--knowledge` on the command line to snapshot read-only knowledge packages or `<pkg>/<category>` subtopic slices into `<session>/runtime/knowledge/`. Reusable inputs stay separate from `<output-dir>/<session>/knowledge/`, where `sidecar-knowledge-live` publishes blind-reviewed nine-section articles produced during the run (keeping its own runtime state, transcripts, and draft staging under `subworkflows/sidecar-knowledge-live/`). Published session cards override same-key `<category>/<slug>.md` mounted cards in `KnowledgeStore`, physically prune superseded copies, companion folders, and index entries from `<session>/runtime/knowledge/<pkg>/` (recording `shadowed_cards` in `manifest.json`), and surface override badges and runnable probe entry points in `explorations/frontier_brief.md`.

The Coordinator also discovers unmounted packages under `local/knowledge/` and `knowledge/` when requested in your task file, and `--reference` continuations inherit snapshotted packages automatically. Built-in workflows pre-mount matching packages through `BaseWorkflow.knowledge`: `task-default` mounts `general`, `task-inference` mounts `general` and `inference`, `rsi-default` and `forersi-maintain` mount `workflows`, and `sidecar-knowledge-*` mounts `general/research-and-learning` alongside any parent snapshots.

Roles read full nine-section `<category>/<slug>.md` articles and companion `<category>/<slug>/` scripts beyond `index.md`, treating every card, probe, skill, paper, upstream library, and prior record as a falsifiable hypothesis. Before adopting an idea, they verify its setup and boundary premises with a local probe under 15 seconds on current code; whenever a failure precondition changes, they re-probe old dead ends and cite counter-evidence so `Knowledge` (`knowledge-1`) updates or deletes disproved cards in place.

ForeRSI searches five locations in priority order when resolving `--knowledge` targets (see [Knowledge Packages](../knowledge/README.md) for the flat frontmatter-free nine-section `index.md` layout):

| Location | Git tracking | Typical use |
| --- | --- | --- |
| Explicit path (`./my-kb` or `/abs/path/to/kb`) | Caller-managed | Mount a local knowledge package directory directly |
| `local/knowledge/` | Ignored by `.gitignore` | Store private packages (overrides same-named public packages when `index.md` is present), or drop private companion overlays under `<pkg>/<cat>/<slug>/` onto public cards without forking `<slug>.md` |
| `knowledge/` (project checkout) | Caller-managed | Share team knowledge packages inside your own project repository |
| `~/.config/forersi/knowledge/` (`%APPDATA%\forersi\knowledge` on Windows) | Outside repo | Reuse personal or team private knowledge packages across projects on one machine |
| Packaged `knowledge/` | Bundled with ForeRSI | Built-in `general`, `inference`, `quantum`, and `workflows` domain packages |

Mount whole packages or `<pkg>/<category>` subtopic slices at launch, or append new ones onto a saved session during `forersi resume`:

```bash
forersi --session serving-opt \
  --workflow task-inference \
  --task my-task.md \
  --knowledge inference/kernel-design \
  --knowledge ./project-kb \
  --detach
```

```bash
forersi resume --session serving-opt --knowledge ./new-comm-kb --detach
```

### Differentiate knowledge across Explorer groups

Like skills, the Coordinator can shard mounted knowledge packages and `<pkg>/<category>` slices across working seats (`Checker` blind reviews and `forersi check` walkthroughs stay unmounted):

- Unfiltered seats see every session package: Leaving a role or `Explorer` group without a knowledge filter exposes all session-mounted knowledge indexes alongside `<session>/knowledge/`.
- Filtered seats focus on assigned slices: Listing specific package names or `<pkg>/<category>` subpaths on an `Explorer` group restricts its Turn-1 briefing and step-prompt knowledge views to only those assigned slices plus `<session>/knowledge/`, preventing unrelated catalogs from crowding that seat's context and carrying the assignment forward across `-2` and `-3` context rotations.

State per-group knowledge assignments alongside skills under `## Agent team`:

```markdown
## Agent team
- Explorer (3 slots):
    - 1 first-principles slot: mount only `general` knowledge package
    - 1 kernel slot: mount `inference/kernel-design` and `sm90-serving` knowledge
    - 1 full-context synthesis slot: mount all session knowledge packages
```

## Configure agent backends

ForeRSI runs Pi, OpenAI Codex, Claude Code, and Google Antigravity natively. Every role defaults to the backend selected by `--harness` unless assigned separately in the task specification.

### Sign in and run headless

Launch `forersi` interactively once to follow guided terminal sign-in for any unauthenticated backend, or export API credentials ahead of time on headless servers:

| `--harness` | Interactive sign-in | Headless API or token variables | Profile directory override |
| --- | --- | --- | --- |
| `pi` | Built-in provider selector (subscription OAuth such as Google AI Ultra or ChatGPT Codex, plus API keys) | `PI_API_KEYS` (`provider:key` pool) or provider variables such as `DEEPSEEK_API_KEY` and `OPENROUTER_API_KEY` | `PI_CODING_AGENT_DIR` |
| `codex` | Browser login, device code, or API key | `OPENAI_API_KEY`, `OPENAI_API_KEYS`, or `codex login --with-api-key` | `CODEX_HOME` |
| `claude` | Claude subscription or Console OAuth | `ANTHROPIC_API_KEY`, `ANTHROPIC_API_KEYS`, or `CLAUDE_CODE_OAUTH_TOKEN` | `CLAUDE_CONFIG_DIR` |
| `agy` | Antigravity sign-in (`agy login`) or Gemini API key | `GEMINI_API_KEY`, `GEMINI_API_KEYS`, or `AGY_ADC_AUTH=true` with `gcloud` ADC | Isolated account profiles (file-backed OAuth) |

When a model name exists on both a Pi subscription plan and an API-key catalog, prefix it with the provider ID, such as `google/gemini-2.5-pro` or `openai-codex/gpt-5.4`. Passing `provider/model` on `pi` routes pre-launch authentication directly to that provider without ambiguity.

Launch a mixed-backend session with Codex as the entry default and per-role Claude or Pi assignments inside the task file:

```bash
forersi --session mixed-team \
  --harness codex \
  --task path/to/task.md
```

When your `claude` CLI sits behind a custom wrapper script outside `PATH`, point ForeRSI to the executable explicitly:

```bash
export FORERSI_CLAUDE_EXECUTABLE="$HOME/.local/bin/claude-work"
forersi --session work --harness claude
```

### Custom model gateways, context compaction, and pricing

To connect `pi` to a self-hosted OpenAI-compatible gateway (such as an internal LiteLLM proxy or vLLM server), declare the provider in `${PI_CODING_AGENT_DIR:-~/.pi/agent}/models.json` and reference it as `litellm/<model-id>`:

```json
{
  "providers": {
    "litellm": { "baseUrl": "http://litellm.internal:4000/v1", "api": "openai-completions", "apiKey": "$LITELLM_API_KEY", "models": [{ "id": "qwen3-coder" }] }
  }
}
```

By default, omitting `--model` lets each CLI use its own signed-in account default; when `--effort` is omitted, the entry `Coordinator` starts at `low` effort when supported for lean cold-start intake, while worker seats default to `high` on effort-capable `agy` models (omitted on standalone models) and `medium` on `codex`, `claude`, and `pi`. Across all four backends, established live and resumed conversations freeze their on-disk system prompt prefixes and avoid restarting active chats when accessible directories change (`agy` also persists and freezes its `--add-dir` list across resumes, while `pi` has no `--add-dir` flag), delivering updated guidance once as queued user turns so prompt KV caches stay warm. Team members begin auto-compacting earlier conversation history at 512,000 tokens by default (or near the model's physical ceiling on smaller-context models). After the first compaction, the active seat performs a lightweight same-window re-anchor to preserve warm KV-cache hits; it rotates at a clean boundary onto a `-2` or `-3` successor seat with a four-dimensional lossless Turn-1 briefing once two compactions rebound to the 55% watermark, or unconditionally after three or more compactions even if tokens just dropped below 55%. You can adjust the compaction token threshold in your task description or by messaging the Coordinator.

If your session uses self-hosted or unlisted models alongside a USD cost budget, add per-1M-token USD rates in `~/.config/forersi/pricing.toml`:

```toml
[models."deepseek/deepseek-reasoner"]
input = 0.55
cache_read = 0.07
output = 2.19
```

<details>
<summary>Backend context windows, compaction variables, and web-access defaults</summary>

| Backend | Default window and compaction | Overrides and web access |
| --- | --- | --- |
| `codex` | Unlocks the model catalog ceiling when `config.toml` leaves `model_context_window` unset, and sets `model_auto_compact_token_limit` to the task threshold (bounded by the model's effective window) | Override via `model_context_window` or `model_auto_compact_token_limit` in `config.toml`; enables `web_search = "live"` when search settings are unset and permitted, and `sandbox_workspace_write.network_access = true` enables direct sandbox networking |
| `claude` | Enables `[1m]` automatically on Opus 4.6 and Sonnet 4.6 / 4.5 when credentials support 1M context, and sets `--autocompact` so Claude Code's native threshold fires at the task token target (or near capacity on 200K models) | Set `CLAUDE_CODE_DISABLE_1M_CONTEXT=1` to opt out; override limits via `CLAUDE_CODE_AUTO_COMPACT_WINDOW`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, or `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE`; allows read-only web search subject to local permission rules |
| `pi` | Sets the session model window to `min(capacity, target + reserveTokens)` so Pi's native `contextWindow - reserveTokens` compaction fires at the task token target (or near physical capacity on smaller models) | Set custom windows in `$PI_CODING_AGENT_DIR/models.json` under `modelOverrides.<id>.contextWindow`, or customize `compaction.reserveTokens` in `settings.json` |
| `agy` | Writes per-member runtime settings under `<session>/runtime/harnesses/agy/` and sets the auto-compaction trigger to the task token target (clamped near capacity on smaller models) | Export `AGY_CLI_AUTO_COMPACT_OVERRIDE` to override the compaction token limit explicitly |

</details>

## Monitor quota, pause, resume, and migrate

ForeRSI tracks session spend separately from provider account balances so you can pause anytime, rotate across accounts on quota limits, run detached in the background, or move a session directory across machines.

### Manage multiple accounts and check quota

In a running or resumable local or `--ssh` remote session, focus `Work progress` and press `b` or `a` to open the Accounts & Budgets panel. On `--ssh` sessions, the panel mirrors non-secret remote account pools, cached quota windows, and per-seat bindings, applying pool toggles, primary switches, and seat assignments on the remote host without copying OAuth tokens locally. Completed root sessions and copied cross-host directories display recorded snapshots without querying viewing-host credentials:

- Directory-isolated profiles and Desktop import: Clicking `[+ Account]` under Antigravity, Codex, Claude Code, or Pi runs native CLI login inside an isolated profile directory without overwriting host-wide credentials. Antigravity profiles store file-backed CLI OAuth tokens separately from the Desktop `Antigravity.app` Keychain while sharing SSH config and dotfiles and isolating workflow seats from host global/personal skills, so you can keep one account signed in on Desktop while ForeRSI runs other saved CLI accounts. Whenever Desktop `Antigravity.app` is signed into an account not yet in the session pool, the Antigravity row offers `[+ Add to pool]` and `[⇄ Set primary]` without opening a browser. Isolated profiles share local conversation storage across saved CLI accounts so seats switch accounts in place on the same model while keeping their member name and full conversation history intact.
- Equal-peer pool quotas and expiry runways: Displays remaining percentages, time remaining until reset alongside reset timestamps (with seven-day windows listed before five-hour windows), `[✓ In pool]` toggles, and bound logical seats side by side across the CLI primary account and all saved profiles on Antigravity, Codex, and Claude Code, plus live API balances or configured provider status on Pi.
- On-demand cached queries: Each profile's reading caches locally with a jittered five-minute cooldown and zero background polling, including profiles that return empty windows or await their first turn. Opening the panel displays cached snapshots from disk and refreshes only an expired primary account; click `[↻ Refresh]` to re-check all saved accounts sequentially with random stagger delays.

Every backend row in Accounts & Budgets also includes an `[API Key]` toggle for session-scoped pay-as-you-go key pools (`<session>/runtime/harnesses/<agy|codex|claude|pi>/api_keys.json`, permissions `0600`):

- Explicit authorization only: ForeRSI never falls back automatically from an exhausted OAuth subscription to a paid API key pool. Under default OAuth mode, all four backends strip both their ambient API key environment variables (`OPENAI_API_KEY` on `codex`, `ANTHROPIC_API_KEY` on `claude`, `GEMINI_API_KEY` and `GOOGLE_API_KEY` on `agy`, and provider keys on `pi`) and custom ambient `*_BASE_URL` gateway overrides (`OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`, `GEMINI_API_BASE_URL`) so subscription runs never silently bill pay-as-you-go keys or route through stray gateways. Paid keys and custom gateways take effect only when you enter and apply them for that session (or pass `GEMINI_API_KEYS`, `OPENAI_API_KEYS`, `ANTHROPIC_API_KEYS`, or `PI_API_KEYS` on the command line), and clicking `[Use Account]` switches the session back to local subscription or profile credentials on the next turn.
- Deterministic slot pinning: When you supply multiple comma- or space-separated keys (on `pi`, prefix keys with the provider name when needed, such as `deepseek:sk-...`), each member slot binds deterministically to one key across turns. That keeps per-member prompt caches warm while multiplying per-key request and spend-rate ceilings.
- 1-token generation check and cap quarantine: Applying keys or starting a session runs a concurrent 1-token generation check against each key rather than a quota-exempt model list check. Keys rejected with `401` (invalid key) or `403` (billing or permission denied) block the update with per-key diagnostics, while keys hitting a `429` monthly spending cap alongside healthy keys are quarantined into `disabled_keys` automatically so active slots use only verified keys.

### Shard seats across multiple subscription accounts

When two or more saved OAuth profiles are enabled for a session, ForeRSI distributes concurrent seats across distinct accounts and records sticky leases in `<session>/runtime/harnesses/<harness>/oauth_profiles.json`. Each base seat (`explorer-1` across `-2` and `-3` context rotations) stays on its leased account throughout an active multi-turn conversation so local transcripts and cloud prompt caches remain intact. When one account hits a `429` quota limit, ForeRSI cools only the depleted model-family bucket on that account (such as cooling an Antigravity Gemini Pro, Gemini Flash, or Claude bucket independently without affecting the other two buckets) and switches affected seats in place onto another healthy enabled account with the same member name and native conversation ID. If an account's OAuth login expires, ForeRSI rotates every seat on that account onto healthy backup accounts across all model families until you sign in again. Generation rotation onto `-2` with a four-dimensional Turn-1 briefing runs only at clean context high-water boundaries or when every enabled account for the current model is exhausted and a backup model takes over.

Toggle `[✓ In pool]` on any saved profile card in Accounts & Budgets to add or remove accounts from the current session pool live. When two or more profiles are saved and team seats exist, the seat assignment list below the pool covers every logical seat across single-layer runs, managed `rsi-default` inner runs, and active companion sidecars. Click `[⇄ Account]` on any row to cycle that seat between `Auto` routing and saved profiles, or click `[Reset all to Auto]` to clear manual pins. Idle seats rebind immediately, while a seat holding an in-flight work item finishes its active node first, yields to live terminal typing, and rebinds in place at the next clean boundary while preserving its conversation history. Managed inner sessions launched by `rsi-default` share the outer session's enabled account pool while keeping outer and inner per-seat pins separate, and you can also restrict the pool or pin seats on launch or `forersi resume`:

```bash
forersi --session multi-acct --harness agy \
  --account-profile agy:explorers/explorer-1=alice@example.com \
  --account-profile codex:default,bob@example.com
```

When assigning a fresh seat in `Auto` mode, ForeRSI ranks enabled accounts strictly by physical cutoff urgency `min(weekly_reset, subscription_expires_at)` and remaining weekly runway (reading permanent cutoff dates from profile metadata, `--account-profile <harness>:<profile>@expires=YYYY-MM-DD`, or an optional local `~/.gemini/antigravity/agy_membership_ledger.json` fallback when unset). Quota expiring on a weekly reset tonight carries the same value as a subscription lapsing tomorrow, so permanent expiry only breaks ties within the same urgency hour rather than jumping ahead of an earlier reset.

ForeRSI concentrates concurrent seats onto the single most urgent healthy account up to a per-account anti-risk soft cap (25 weighted seats on standard and default models such as `neon`, tightened to 15 on heavy reasoning models such as `carbon`), sharing live seat occupancy across sibling sessions on the same host via `<user_state_dir>/account_profiles/<harness>/active_occupancy.json` and weighting lightweight control roles (Coordinator, Watchdog, Knowledge, and Checker) at 0.15 so control seats never crowd out primary workers. Only the account currently signed in to the local desktop `Antigravity.app` reserves a 20% five-hour interactive buffer; all non-desktop background accounts (including accounts running on remote servers) drain at full priority right down to natural depletion or a `429` cooldown. Once the lead account reaches its soft cap, enters a `429` cooldown, or (for the active local desktop account only) drops below its 20% five-hour buffer, new seats cascade cleanly to the second and third most urgent accounts instead of spreading across long-cycle accounts. Actively consuming accounts refresh cached quota snapshots every 15 to 20 minutes while keeping prior valid readings across transient timeouts; active conversations stay pinned to protect prompt caches, and seats move up the waterfall only at clean handoff boundaries.

### Run detached, reattach, and use elastic slots

Start an unattended run in the background with `--detach`, and add `--elastic-slots` whenever multiple `Explorer` tracks share a single `Experimenter` rig or remote container:

```bash
forersi --session nightly-run \
  --workflow task-inference \
  --task path/to/task.md \
  --skill ./my-skills \
  --elastic-slots \
  --detach
```

ForeRSI prints the session name and output directory and returns to your shell immediately. Check status or reconnect to the live TUI anytime (there is no `forersi attach` subcommand; `forersi --session` reconnects directly when running, or opens `Work progress` in standby when paused or finished):

```bash
forersi list
forersi --session nightly-run
```

Inside an attached workspace, press `Ctrl+B` then `q` (or click `[detach]` in the bottom-left footer) to close the viewer while keeping the workflow running in the background. Pressing `Ctrl+C` twice inside a running session stops all agents and saves checkpoints (matching `forersi stop --session nightly-run` from your shell); pressing `Ctrl+C` once exits a paused, standby, or finished view.

Without `--elastic-slots`, an `Explorer` branch waiting in the `Experimenter` benchmark queue occupies its slot until measurement finishes. Enabling `--elastic-slots` at launch or on `forersi resume` (or asking the Coordinator in chat to turn it on) lets roles open up to 2x concurrent slots while earlier branches wait passively on queued or running downstream work, preventing a single hardware queue from stalling new code exploration.

### Pause, extend budgets, and resume

While attached to a workspace, the left sidebar footer provides session lifecycle controls, and the top alert bar surfaces one-click actions whenever a budget cap, quota limit, or expired login pauses execution:

| Control or alert button | Action |
| --- | --- |
| `[|| Pause]` / `[▶ Resume]` | Pause new agent turns at a clean checkpoint while keeping healthy background experiments alive so they continue directly on resume |
| `[■ Terminate]` | Stop all active and background experiment processes, finalize the session, and write the closing report |
| `[detach]` | Close the terminal viewer while keeping the workflow running in the background |
| `[+2h & Resume]`, `[+$80 & Resume]`, `[+500M & Resume]` | Extend a reached runtime, USD, or token budget cap and resume in one click |
| `[Sign in / Switch]` | Re-authenticate or switch to another saved account when sign-in expires or hits a cap |
| `[○ Auto-resume]` | Wait for a provider-reported quota reset timestamp and resume automatically (matches `--auto-resume-on-quota-reset`) |
| `[Details]` (or click alert text) | Open the full untruncated pause or fault diagnostic modal with log context, member jump, and clipboard copy |

Pausing a session via `[|| Pause]` (or when a budget or API quota limit pauses execution) halts new LLM turns without running `cleanup_command` against healthy background benchmarks; on resume, `Experimenter` inspects the live PIDs and `artifacts/` outputs directly so long multi-GPU runs are never wasted. Running `forersi stop`, `forersi delete`, double `Ctrl+C`, or `[■ Terminate]` terminates local and remote experiment processes immediately so shared accelerators never leak.

When a session pauses after reaching its active runtime, USD (default `$80`), or token budget cap, reopen `forersi --session nightly-run` and click one of the `+Resume` buttons in the top bar (or press `b` to set custom limits in Accounts & Budgets and resume); alternatively, run `forersi resume --session nightly-run` with `--pause-after-cost` or ask the Coordinator in chat to raise the budget.

To review long campaigns in fixed spend tranches without shrinking the total budget or altering agent pacing, pass `--pause-after-cost USD` on local launch or `forersi resume`, or set Pause after next in the `b` Accounts & Budgets modal (supported on both local and `--ssh` sessions). The host records a one-shot watermark at `current_spend + USD` (summing outer and managed inner sessions on `rsi-default`), hides it completely from every agent, and pauses cleanly once reached while preserving all in-flight turns, worktrees, queued benchmarks, and checkpoints. Triggering the checkpoint or running a plain `forersi resume` clears the watermark so it never silently re-arms, while `--auto-resume-on-quota-reset` keeps the same unfinished watermark across a mid-tranche quota pause.

When Antigravity, Codex, Claude Code, or Pi hits a quota allowance or an expired OAuth grant on a saved profile, ForeRSI shifts only the affected seat onto the next healthy enabled profile in the session pool before shifting slots to fallback models. If no healthy profile or fallback model remains, the session pauses in place while keeping each member's original name, conversation history, and active leases intact so resuming after an account switch or quota reset continues directly in the same member slots. Auto-resume defaults to off; when enabled via `--auto-resume-on-quota-reset` or the panel toggle, ForeRSI resumes after a jittered post-reset grace window and recovers active members automatically after unexpected host process kills, while respecting manual pauses and `forersi stop`.

When launched interactively on a desktop terminal without inline Kitty PNG support, ForeRSI hands off automatically to Ghostty, Kitty, or WezTerm if installed (WezTerm on Windows) for smooth mouse support and inline charts. Export `FORERSI_HOST_TERMINAL=current` to stay in your current terminal.

### Continue or migrate sessions

Carry prior work into a fresh session with `--reference`, or copy an entire session directory to another host and resume there.

Start a follow-up run referencing one or more prior sessions:

```bash
forersi --session sglang-round2 \
  --reference sglang-round1 outputs/other-run \
  --task tasks/inference/sglang-throughput.md
```

ForeRSI mounts every `--reference` target read-only so prior sessions are never altered:

- Task workflow continuation: When constraints and evaluation rules match, the new team can seed `#0` directly from a verified frontier node in a compatible reference run, or import complementary `mature` branches as read-only snapshots to open clean child branches on top without copying prior single-run profiles or uncurated session notes automatically (use `sidecar-knowledge-distill` whenever you want transferable findings promoted into a persistent knowledge package).
- Workflow evolution and sidecars: `rsi-default` and `sidecar-*` inspect the referenced exploration graph, workspace diffs, and raw transcripts directly to diagnose workflow bottlenecks, blind-check nodes, or distill transferable knowledge.

To move a session onto a larger machine, copy `<output-dir>/<session>/` and resume by directory path:

```bash
forersi resume --session /data/runs/sglang-round1
```

If runbooks inside the copied folder still point to paths from the previous host, send one note to the Coordinator in chat so the team updates local paths and continues.

## Steer a running team

You do not need to wait for a round to finish before changing course. Message the Coordinator in plain language anytime:

- Shift exploration priorities: Ask the Coordinator to retire low-yield branches, queue new technical leads (available Explorers pick them up in order as slots free up), or toggle elastic concurrency slots.
- Adaptive team ratios: After `#0` settles and across phase shifts, the Coordinator inspects live physical supply-demand ratios (`t_explore / t_eval`, hardware utilization, queued runs per free unit, Explorer wait share, zero-token evaluation contract status, and pending blind checks) to rebalance `Explorer`, `Experimenter`, and `Checker` quotas within your authorized concurrency envelope. It scales `Checker` up during parallel review bursts (extra seats sleep at zero tokens once reviews clear), sizes `Experimenter` to host count, fallback queue pressure, and concurrent infra or profiling workload (keeping parallel seats available on multi-host clusters while trimming zero-turn surplus exceeding physical units), trims excess `Explorer` slots on long evaluation-bound tails to avoid stale queues, and adds `Explorer` slots when hardware sits idle behind slow exploration. Adjustments wait at least one physical exploration or evaluation cycle between changes to avoid oscillation, and shrinking a role always drains in-flight exploration nodes and active hardware runs gracefully without breaking single-node context.
- Update budgets and roles live: Press `b` in `Work progress` to change time, token, USD, or per-backend limits, arm or clear a one-shot Pause after next review checkpoint, adjust role concurrency or models, or toggle quota auto-resume without restarting active agents (or ask the Coordinator in chat for task-level budgets and roles).

### Built-in oversight and knowledge sidecars

Enabled companion sidecars (`sidecar-checker`, `sidecar-watchdog`, and `sidecar-knowledge-live`) mount under `<session>/subworkflows/<sidecar>/` at zero tokens as soon as the task is published. Each sidecar keeps its own runtime state, transcripts, and workspaces inside that subfolder while writing curated nine-section knowledge articles to `<session>/knowledge/`.

- Watchdog circuit breaker and reflection: `sidecar-watchdog` sleeps at zero idle tokens during healthy runs. On routine wakeups it inspects raw diffs, exit codes, queue backlogs, idle-hardware step churning, and expected versus measured trajectories, keeping verified turns in `normal` quiet posture while steering or resetting drifted turns with clean Turn-1 briefings. Every `watchdog_reflection_interval` cycles (default 5, 0 to disable; adjustable live and synced across `rsi-default` inner sessions), it runs a strategic reflection across primary bottlenecks, single-node gain magnitude, wave-over-wave turnaround speed, per-node cost efficiency, tree diversity, and supervision spend share.
- Live knowledge curation and scouting: `sidecar-knowledge-live` curates settled trajectories into `<session>/knowledge/` on a horizon-scaled, spend-dilated batch interval (from 2 up to `max(6, explorer_slots)` when `knowledge_curation_interval` is omitted), folding disproved-card revisions into the regular batch unless Coordinator or Watchdog requests an explicit flush. Once `#0`, `target_profile.md`, and `reference_landmarks.json` settle (or earlier on long-evaluation tasks once `#0`'s checkout and runbook or corpus are ready), it runs one bounded opening scout and performs additional targeted scouts strictly when Coordinator or Watchdog dispatches an explicit `knowledge_scout_focus`, staying dormant on self-contained tasks or ultra-short runs. Drafts stay isolated in a private staging area until structure checks, compact `code_refs.md` coordinate bounds (`<= 8 KiB`), any attached under-15-second verification probes, and independent blind review by `sidecar-checker` approve a full batch or individual cards (with instant verdict persistence, one rework round, and automatic delinking of deferred cross-references on partial publish). Approved cards publish atomically into `<session>/knowledge/`, physically prune superseded mounted copies from `runtime/knowledge/<pkg>/`, and refresh `explorations/frontier_brief.md` immediately; at clean settled boundaries (every 3 curation turns or once context reaches 85% of the compaction ceiling), `knowledge-1` clears its conversation in place and relays from disk truth (`knowledge/index.md`, `processed_node_ids`, and the latest dossier) while keeping warm KV caches across turns, and transient faults retry automatically under capped exponential backoff rather than locking permanently (see [sidecar-knowledge-live](../src/forersi/workflows/sidecar/knowledge/live/README.md) for staging and probe-environment details).
- Standalone sidecar runs: Run `sidecar-watchdog` with `--reference` to inspect any saved session externally, distill completed sessions into a persistent package with `sidecar-knowledge-distill`, or survey upstream repositories and papers into a package with `sidecar-knowledge-survey`.

<details>
<summary>Run manual external experiments or clear unconfirmed cleanup</summary>

When benchmarks must run manually on an external cluster, ask the Coordinator to set Experimenter quota to 0 after in-flight runs finish. Once a candidate enters the experiment queue, check `<output-dir>/<session>/explorations/<id>-<name>/record.md` for its workspace path and benchmark request. After running the benchmark and stopping all test processes, write structured results to `experiment_report.json` (plus optional notes in `experiment_report.md`, up to 1 MiB) in that node folder, then tell the Coordinator in chat to record the report.

Use these `status` values for each entry in `experiment_report.json`:

| `status` value | When to use it |
| --- | --- |
| `"valid"` | Full baseline-equivalent evaluation completed with zero errors |
| `"reference"` | Reduced-sample or single-component fast screening measurement |
| `"failed"` | Crashed, timed-out, or truncated run (set `value` to `null`) |
| Empty list `[]` | Qualitative build or correctness check with no numeric metrics (`"measurements": []`) |

If an interrupted benchmark reports `resources_released: false`, ForeRSI holds the hardware lease and marks the node as waiting for cleanup confirmation so queued runs do not collide with stray processes. Once you verify on the host that processes, GPUs, and ports are free, tell the Coordinator in chat to confirm cleanup and release the queue without re-running valid measurements.

Sample `experiment_report.json` recording launch mode, startup-load versus active-evaluation seconds, on-disk diagnostic files, and the executed benchmark commands:

```json
{
  "exploration_id": "1",
  "experiment_summary": "C16 throughput +14.2% vs #0",
  "resources_released": true,
  "execution_mode": "hot_reload",
  "startup_load_seconds": 3.2,
  "active_eval_seconds": 28.5,
  "profile_paths": ["artifacts/iter-1/trace_summary.json"],
  "experiment_commands": ["python shared/run_bench.py --concurrency 16"],
  "measurements": [
    {
      "condition": "random, concurrency 16",
      "metric": "output throughput",
      "unit": "tok/s",
      "direction": "higher",
      "status": "valid",
      "value": 1485.4,
      "evidence": "artifacts/iter-1/summary.json#output_throughput",
      "parents": [
        {
          "exploration_id": "0",
          "value": 1300.6,
          "evidence": "../0-baseline/artifacts/summary.json#output_throughput"
        }
      ]
    }
  ]
}
```

</details>

## Inspect Work progress and report.md

Attach to any active or saved session to explore the live `Work progress` canvas in your terminal, or read the generated Markdown report directly on disk.

### Work progress workspace

The left sidebar lists every agent pane, session controls, Accounts & Budgets, and nested inner sessions, while the top-right badge tracks cumulative spend and active runtime against configured limits. Below the goal on Overview, a compact Experiment host & resources strip surfaces CPU cores, 1-minute load, memory, GPUs, disk headroom, and live experiment slot leases (mirroring the remote server on `--ssh` sessions, with the full per-slot table on Cost & usage).

On the Agent team canvas, each logical seat appears as one card tracking its active shift generation and cumulative deliveries or reviews, while earlier rotated shifts stay folded in the left sidebar. Stage pools align active `#ID` handoffs horizontally across Exploration, Experiment, and Review columns with labeled bus wires, and companion Watchdog and Knowledge seats show live check-in and card-curation progress alongside the Coordinator. Active turns light up live, members awaiting benchmarks or reviews hold at zero tokens, paused standby seats stay readable in steel-slate `‖`, and finished seats fade out with `○`. Left sidebar rows stay minimal with icon, full role name, and aligned state word, while Agent team cards and each member pane's pinned top bar show unit-labeled tool-call step counts (`63 steps`) once a member calls tools so you can track active progress without cluttering the sidebar.

When multiple accounts run concurrently, Agent team cards, Cost & usage tables, Overview branch rows, and node headers show each seat's active `@account` badge (keeping distinguishing suffixes across shared-prefix emails) and scope pool-relay availability to the model families used in the session. If a seat hits an exhausted account on Turn 1 before calling any tool, ForeRSI rebinds it to a healthy account in place under its original name. Clicking any dormant member opens its foldable conversation transcript from Turn 1, and clicking the Coordinator of a live child or `--ssh` session connects straight to its interactive CLI.

Opening a `sidecar-*` subworkflow adapts both upper views to that sidecar's role. Knowledge sidecars draw a category-grouped Knowledge graph with Section 8 cross-card links and runnable script badges, `sidecar-checker` lays out Review verdicts with direct access to standalone review reports, and `sidecar-watchdog` renders an Oversight timeline highlighting periodic strategic reflections. Switching to Agent team inside any sidecar shows its upstream input source, active seats, and downstream verification or target-session pulse, and clicking the target session card drills into a read-only view of that referenced session.

Amber and rose badges mark only the specific seat that hit a quota limit, sign-in prompt, or runtime error, so manual team pauses never look like an alarm wall. When an exception, multi-branch fault, backend login failure, or `--ssh` drop pauses execution, the top alert bar stays compact on one or two lines without pushing the canvas off screen. Click `[Details]` or the alert headline on any terminal pane, or press `d` in `Work progress`, to open the full wrapped diagnostic modal with the trailing `runtime/workflow.log` error block, one-click clipboard copy, and a direct jump to the affected member pane.

Each exploration card places `#ID` on its top border and pairs total node runtime with minute-and-hour durations across Explore, Queue, Experiment, and Review. Passive waits name what the branch is waiting on: queued for experiment, awaiting conclusion, monitoring inner run, queued for review, reviewing, awaiting closeout, awaiting quota, or sign in required. Seats studying primary sources or choosing their next direction appear beside the active frontier as provisional New node cards with live minute timers until they register a `#ID`. Double-clicking any active or provisional card or pressing `Enter` opens that seat's live terminal conversation.

Cards align up to three metrics in `#0` condition order, leading each row with net gain over the strongest measured parent: full valid runs show green when improved, rose when regressed, and sky when flat, while fast reference screens stay amber and turn their delta rose on a drop. Rows compared against a non-`#0` parent add a right-hand cumulative delta against `#0` on wide viewports, and the Proposal and Experiments tabs share the same aligned multi-condition table alongside role attribution and spend.

Keyboard shortcuts when `Work progress` is focused:

| Key | Action |
| --- | --- |
| `1` / `2` / `3` | Switch the upper canvas between Exploration graph, Agent team, and Progress charts (shown on workflows with numeric progress charts in Kitty-capable terminals) |
| `-`, `0`, `+` or `=` | Zoom out, reset to 100%, or zoom in on the graph (or click the divider zoom buttons) |
| `h` / `l` or `[` / `]` | Pan horizontally across the graph; hold Shift (`H` / `L`) for larger steps |
| `y` / `Y` | Cycle the chart and Overview Y-axis scale across Raw, Gain %, and Multiple × |
| `x` / `X` | Cycle the Progress charts X-axis across active runtime, step, USD cost, calls, tokens, and compute |
| `o` / `c` / `m` / `k` | Switch the lower detail pane between Overview, Cost & usage, Message space, and Knowledge (selecting a card adds Proposal, Experiments, Watchdog report, or Review report tabs) |
| `b` or `a` | Open the Accounts & Budgets modal |
| `d` | Open or close the full pause and fault diagnostic modal when an alert has extended details |
| `r` or `R` | Resume a paused or interrupted session from its latest checkpoint, or confirm an in-place conversation refresh when a live idle Coordinator reaches the compaction rotation threshold |
| `Esc` or `Backspace` | Return from an inner session view to its parent session |
| `Ctrl+B` then `q` | Detach back to your shell while keeping active agents running |

Inside Progress charts, the default active-runtime view pairs the score curve with time-aligned member activity lanes underneath (one lane per seat across rotations), showing which member worked on each node, benchmark compute windows, Watchdog checks and interventions, and offline pause boundaries. Widescreen viewports add an aligned upper-right summary rail for the leading score, baseline delta, external target, and valid trial count, while the bottom edge lists clickable milestone jumps straight to each node's experiment record.

Press `y` or click Raw, Gain %, or Multiple × to switch the Y-axis scale, reference lines, milestone strip, and Overview benchmark cells together. Gain % and Multiple × anchor `#0` at 0% and 1.00× and orient improvements upward for both higher-is-better and lower-is-better metrics (using baseline divided by value for positive lower-is-better metrics, while keeping series with a zero or negative `#0` baseline on Raw). Press `x` to switch the X-axis across evaluation step, USD cost, LLM calls, total tokens, or experiment compute time, and click the PNG button to open a high-resolution chart in the active Y-axis scale. On terminals without Kitty graphics (such as macOS Terminal.app or iTerm2), switch the Y-axis scale directly on the Overview benchmark header and click any metric name to open its PNG chart. The benchmark table keeps `#0` first, laying nodes out as columns while they fit the pane and stacking nodes as rows with one column per metric once more nodes are measured.

### Live report.md and charts

ForeRSI refreshes `<output-dir>/<session>/report.md` and `report_assets/` automatically whenever nodes record measurements or branches settle:

- Overview and metric progress: Summarizes the task goal, latest Watchdog report link, and baseline versus strongest verified score per condition.
- Efficiency and cost: Breaks down active runtime, experiment compute time, hot-reload and warm-reuse launch counts versus cold starts, startup-load versus active-evaluation seconds, deduplicated token usage across branch forks, call counts, and estimated USD spend by role, model, and node.
- Explorations, knowledge, and measurements: Lists baseline, active, leading, mature, and recent nodes (full unpruned history lives in `explorations/lineage.sqlite3`), promoted knowledge articles, condition-grouped benchmark tables, and any pending resource cleanup notices.
- Milestone and trajectory charts: Renders adopted milestone progression alongside the full search trajectory in animated SVG and high-DPI PNG formats in a low-priority background process so chart rendering never slows down the active workflow, pairing active-runtime curves with synchronized per-member activity and spend lanes underneath and providing collapsible alternate views across active runtime and evaluation steps.
