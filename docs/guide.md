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
| `task-inference` | Direct single-layer run for LLM or deep-learning serving on a fixed model, accelerator chip, and workload | Stage and Roofline profiling first (`target_profile.md` and per-seat `runtime/eval/workers/<seat>/`), persistent compiler cache under `<cache-dir>/workflows/task-inference/`, and auto-mounted `skills/inference/` tools |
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

Omit `--task` when you want to describe your goal directly in the Coordinator chat pane. A 3-5 sentence prompt with the default `$80` session budget works out of the box: the Coordinator expands your objective into positive expectations, early `screen` checkpoints, and fairness boundaries in `operator_intent.md`.

For repeatable multi-hour runs, put four concrete facts in a Markdown file and pass `--task my-task.md`:

1. Goal and fairness boundaries: State the baseline and target or stretch metrics alongside non-negotiable invariants and what they protect, such as BF16 precision, context length, read-only holdout labels, or generation quality parity.
2. Evaluation command and metric priority: Provide reproducible commands writing outputs into `$ARTIFACTS_DIR`, define fast screening versus full evaluation tiers, and state which metric breaks ties across concurrencies or splits.
3. Hardware and remote cluster access: List local CPU or GPU limits, or specify how local ForeRSI drives a remote cluster via `rsync` and passwordless `ssh` into a resident GPU container (SSH alias, container name, weight/cache paths, GPU IDs, and ports).
4. Team concurrency and budgets: Assign role counts and models (typically 2-4 `Explorer` seats, 1 `Experimenter` per independent queue, 1 cross-family `Checker`, and 1 `Watchdog`), enable `--elastic-slots` on shared queues, and keep stop metrics separate from runtime or USD budgets (default `$80`).

During the run, `Experimenter` manages single or batched benchmarks inside per-seat `runtime/eval/workers/<seat>/` workspaces and submits objective `ExperimentResultRecord` entries via `submit_result`. Tasks with blind holdout sets isolate per-item raw logs outside `<session>` under `<output-dir>/.private_eval/<session>/`, visible only to `Experimenter`, `Checker`, and `Watchdog`.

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
    - 1 first-principles slot on agy (gemini-4-neon, high): mount only
      `profile-stage-bottlenecks` and `replay-layer-in-seconds`
    - 2 specialized slots on codex (gpt-5.4, medium) for `kernel-and-attention`
      and `scheduler-and-ipc`, mounting matching subsystem skills
- Experimenter: 1 on codex (gpt-5.4-mini, medium), mounting only
  `cache-compile-and-warm-load`, `hot-reload-live-server`, and `cluster-eval`
- Checker: 1 on agy (gemini-4-neon, high)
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

Pass `--skill` on the command line to copy each leaf `SKILL.md` directory into `<session>/runtime/skills/`. You can also list skill names from `local/skills/` or `skills/` in your task file so the Coordinator snapshots them on startup. Follow-up `--reference` runs and managed inner sessions inherit snapshots automatically, and custom workflows can pre-mount skills via `BaseWorkflow.skills` (as `task-inference` does).

Across all four CLI backends (`pi`, `codex`, `claude`, and `agy`), ForeRSI isolates workflow seats from host personal skills and mounts only assigned session skills.

On `agy`, host `~/.agents` and `~/.gemini/config/{skills,plugins}` are blocked (zero-skill headless runs also pass `--disable-slash-commands`), while interactive checkouts on an existing repo still follow `agy`'s native repo-local `.agents/` discovery.

ForeRSI resolves `--skill` targets in priority order across four locations (see [Optional Skills](../skills/README.md) for `SKILL.md` frontmatter and the five packaged inference tools):

| Location | Git tracking | Typical use |
| --- | --- | --- |
| Explicit path (`./my-skill` or `/abs/path/to/skills`) | Caller-managed | Mount a local skill directory or expand a parent folder to all leaf `SKILL.md` directories inside it |
| `local/skills/` | Ignored by `.gitignore` | Keep proprietary cluster runbooks, SSH endpoints, and private hardware profilers inside a checkout without committing them |
| `~/.config/forersi/skills/` (`%APPDATA%\forersi\skills` on Windows) | Outside repo | Share personal or team private skills across projects on the same machine |
| `skills/` | Tracked / packaged | Public project skills and ForeRSI's packaged `skills/inference/` acceleration skills |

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
- Filtered slots mount only listed skills: Naming specific skill slugs restricts those slots to that subset. To keep private heuristic presets off a first-principles `Explorer` group, list only the neutral profiling and replay tools instead of leaving its filter empty.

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

Pass `--knowledge` on the command line to snapshot read-only packages or `<pkg>/<category>` slices into `<session>/runtime/knowledge/`. This stays separate from `<output-dir>/<session>/knowledge/`, where `sidecar-knowledge-live` writes run cards (its own state and transcripts live under `<session>/subworkflows/sidecar-knowledge-live/`).

The Coordinator also discovers unmounted packages under `local/knowledge/` and `knowledge/`, and `--reference` runs inherit snapshots automatically.

Built-in workflows pre-mount matching packages via `BaseWorkflow.knowledge`: `task-default` mounts `general`, `task-inference` mounts `general` and `inference`, `rsi-default` and `forersi-maintain` mount `workflows`, and `sidecar-knowledge-*` mounts `general/research-and-learning` plus parent snapshots.

Roles read full nine-section `<category>/<slug>.md` articles and `<category>/<slug>/` companion scripts beyond `index.md`.

Every card, probe, skill, paper, vendor library, and prior record is treated as a falsifiable hypothesis: roles verify setup premises, test ideas with a `< 15 s` local probe on current code, re-probe dead ends when preconditions shift, and cite counter-evidence so `knowledge-1` updates or deletes disproved cards in place.

ForeRSI searches five locations in priority order when resolving `--knowledge` targets (see [Knowledge Packages](../knowledge/README.md) for the nine-section `index.md` layout):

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

Just like skills, the Coordinator can shard mounted knowledge packages and `<pkg>/<category>` slices across working seats (`Checker` blind reviews and `forersi check` walkthroughs stay unmounted):

- Unfiltered seats see every session package: Leaving a role or `Explorer` group without a knowledge filter exposes all session-mounted knowledge indexes alongside `<session>/knowledge/`.
- Filtered seats focus on assigned slices: Listing specific package names or `<pkg>/<category>` subpaths restricts that group's Turn-1 briefing and step prompts to those slices plus `<session>/knowledge/`, carrying the filter across `-2` and `-3` context rotations.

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

When a model name exists on both a Pi subscription plan and an API-key catalog, prefix it with the provider ID, such as `google-ai-ultra/gemini-4-neon` or `openai-codex/gpt-5.4`. Passing `provider/model` on `pi` routes pre-launch authentication directly to that subscription provider without ambiguity.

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

By default, each backend uses its native default model, with `high` reasoning effort on `agy` and `medium` effort on `codex`, `claude`, and `pi`. All four backends auto-compact conversation history at 512,000 tokens (or near physical capacity on smaller-window models).

After the first compaction, the active seat stays in the same window to preserve warm KV-cache hits. Only after two compactions when context rebounds to 55% does it rotate at a clean boundary onto a `-2` or `-3` successor seat with a lossless Turn-1 briefing. You can adjust the compaction threshold in your task file or by messaging the Coordinator.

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

In a running or resumable local or `--ssh` remote session, focus `Work progress` and press `b` or `a` to open the Accounts & Budgets panel. On `--ssh` sessions, the panel mirrors remote account pools and applies toggles or seat assignments on the remote host without copying OAuth tokens locally. Completed root sessions and copied cross-host folders display saved snapshots without querying local credentials:

- Directory-isolated profiles: Clicking `[+ Account]` under Antigravity, Codex, Claude Code, or Pi runs native CLI login inside an isolated profile directory without overwriting host credentials. Isolated profiles share local conversation storage so seats switch accounts in place on the same model while keeping their member name and history intact.
- Desktop Antigravity import: Antigravity CLI profiles store file-backed tokens separately from Desktop `Antigravity.app` Keychain while sharing SSH config and dotfiles. When Desktop is signed into an account outside the session pool, the Antigravity row offers `[+ Add to pool]` and `[⇄ Set primary]` without opening a browser.
- Equal-peer pool quotas and expiry runways: Displays remaining percentages, time left until reset alongside reset timestamps (seven-day windows listed before five-hour windows), `[✓ In pool]` toggles, and bound logical seats across the primary account and all saved profiles, plus live API balances or provider status on Pi.
- On-demand cached queries: Each profile caches locally with a jittered five-minute cooldown and zero background polling. Opening the panel reads disk snapshots and refreshes only an expired primary account; click `[↻ Refresh]` to re-check all saved accounts with random stagger delays.

Every backend row in Accounts & Budgets also includes an `[API Key]` toggle for session-scoped pay-as-you-go key pools (`<session>/runtime/harnesses/<agy|codex|claude|pi>/api_keys.json`, permissions `0600`):

- Explicit authorization only: ForeRSI never falls back automatically from an exhausted OAuth subscription to paid API keys. Paid keys apply only when entered in the panel or passed via `GEMINI_API_KEYS`, `OPENAI_API_KEYS`, `ANTHROPIC_API_KEYS`, or `PI_API_KEYS`; click `[Use OAuth]` or `[Use Account]` to switch back on the next turn.
- Deterministic slot pinning: When you supply multiple comma- or space-separated keys (on `pi`, prefix keys with the provider name when needed, such as `deepseek:sk-...`), each member slot binds deterministically to one key across turns. That keeps per-member prompt caches warm while multiplying per-key request and spend-rate ceilings.
- 1-token generation check and cap quarantine: Applying keys runs a concurrent 1-token generation check against each key. Keys rejected with `401` or `403` block the update with per-key diagnostics, while keys hitting a `429` monthly cap alongside healthy keys quarantine automatically into `disabled_keys`.

### Shard seats across multiple subscription accounts

When two or more saved OAuth profiles are enabled for a session, ForeRSI distributes concurrent seats across distinct accounts and records sticky leases in `<session>/runtime/harnesses/<harness>/oauth_profiles.json`. Each base seat (`explorer-1` across `-2` and `-3` rotations) stays on its leased account across turns so local transcripts and cloud prompt caches remain warm.

When one account hits a `429` quota limit, ForeRSI cools only the depleted model-family bucket on that account (for example, Antigravity Gemini Pro, Gemini Flash, and Claude cool independently) and moves affected seats in place with the same member name and conversation ID.

If an account's OAuth login expires, every seat on that account shifts onto healthy backup accounts across all model families until you sign in again.

Generation rotation onto `-2` with a Turn-1 briefing runs only at clean context high-water boundaries or when every enabled account for the current model is exhausted and a backup model takes over.

Toggle `[✓ In pool]` on any saved profile card in Accounts & Budgets to add or remove accounts live. When two or more profiles are saved and team seats exist, the seat assignment list below covers every logical seat across single-layer runs, managed `rsi-default` inner runs, and active sidecars.

Click `[⇄ Account]` on any row to cycle that seat between `Auto` routing and saved profiles, or click `[Reset all to Auto]` to clear manual pins. Idle seats rebind immediately; a seat with an in-flight node finishes that node first, yields to live terminal typing, and rebinds in place at the next clean boundary while preserving its history.

Managed inner sessions launched by `rsi-default` share the outer session's enabled account pool while keeping outer and inner per-seat pins separate. You can also restrict the pool or pin seats at launch or on `forersi resume`:

```bash
forersi --session multi-acct --harness agy \
  --account-profile agy:explorers/explorer-1=alice@example.com \
  --account-profile codex:default,bob@example.com
```

When assigning a fresh seat in `Auto` mode, ForeRSI prefers accounts whose weekly or short quota windows expire sooner so expiring allowances are used before reset. After an account crosses its seven-day reset, any active mid-node conversation finishes uninterrupted before the seat yields to an earlier-expiring account at its next fresh conversation start.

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

Without `--elastic-slots`, an `Explorer` branch waiting in the `Experimenter` queue occupies its slot until measurement finishes. Enabling `--elastic-slots` at launch, on `forersi resume`, or via Coordinator chat lets roles open up to 2x concurrent slots while earlier branches wait passively on downstream work.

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

Pausing via `[|| Pause]` (or on a budget or quota limit) halts new LLM turns without running `cleanup_command` against healthy background benchmarks; on resume, `Experimenter` inspects live PIDs and `artifacts/` directly. Running `forersi stop`, `forersi delete`, double `Ctrl+C`, or `[■ Terminate]` stops local and remote experiment processes immediately so accelerators never leak.

When a session pauses on its active runtime, USD (default `$80`), or token cap, reopen `forersi --session nightly-run` and click a `+Resume` button in the top bar (or press `b` to edit limits). You can also pass `--budget`, `--timeout`, or operator-only `--pause-after-cost` to `forersi resume`, or ask the Coordinator in chat.

When a backend hits a quota cap or expired OAuth grant, ForeRSI shifts only the affected seat onto the next healthy profile in the pool before trying fallback models. If no healthy profile or fallback remains, the session pauses in place while keeping member names, conversation history, and active leases intact so resuming continues in the same slots.

Auto-resume defaults to off. When enabled via `--auto-resume-on-quota-reset` or the panel toggle, ForeRSI resumes after a jittered post-reset grace window and recovers active members after unexpected host process kills, while respecting manual pauses and `forersi stop`.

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

- Task workflow continuation: When constraints and evaluation rules match, the new team can seed `#0` from a verified frontier node or import complementary `mature` branches as read-only snapshots without auto-copying single-run profiles or uncurated notes (use `sidecar-knowledge-distill` to promote transferable findings into a persistent package).
- Workflow evolution and sidecars: `rsi-default` and `sidecar-*` inspect the referenced exploration graph, workspace diffs, and raw transcripts directly to diagnose workflow bottlenecks, blind-check nodes, or distill transferable knowledge.

To move a session onto a larger machine, copy `<output-dir>/<session>/` and resume by directory path:

```bash
forersi resume --session /data/runs/sglang-round1
```

If runbooks inside the copied folder still point to paths from the previous host, send one note to the Coordinator in chat so the team updates local paths and continues.

## Steer a running team

You do not need to wait for a round to finish before changing course. Message the Coordinator in plain language anytime:

- Shift exploration priorities: Ask the Coordinator to retire low-yield branches, queue new technical leads (available Explorers pick them up in order as slots free up), or toggle elastic concurrency slots.
- Update budgets and roles live: Press `b` in `Work progress` to change time, token, USD, or per-backend limits, role concurrency, assigned models, or quota auto-resume without restarting active agents (or ask the Coordinator in chat).

### Built-in oversight and knowledge sidecars

Enabled companion sidecars (`sidecar-checker`, `sidecar-watchdog`, and `sidecar-knowledge-live`) mount under `<session>/subworkflows/<sidecar>/` at zero tokens as soon as the task is published. Each keeps its own runtime state, transcripts, and workspaces inside that folder while writing curated nine-section articles to `<session>/knowledge/`:

- Watchdog circuit breaker: Sleeps at zero idle tokens during healthy runs. Routine wakeups inspect diffs, exit codes, queue backlogs, idle-hardware spinning, and expected versus measured trajectories, keeping healthy turns quiet (`normal`) while steering or resetting drifted turns with clean Turn-1 briefings.
- Watchdog periodic reflection: Runs every `watchdog_reflection_interval` cycles (default 5, 0 to disable; adjustable live and synced across `rsi-default` inner runs) to evaluate primary bottlenecks, gain magnitude, iteration speed, token/USD efficiency, tree diversity, and supervision spend share.
- Live knowledge curation: `sidecar-knowledge-live` runs an opening pass after `#0` settles and then wakes on new progress or direct messages. `knowledge-1` edits an isolated private draft (`runtime/workflow/draft/`), checks path and relative-link safety, rebuilds recursive `index.md` files, and publishes atomically to `<session>/knowledge/`, while `Watchdog` spot-checks published cards asynchronously against primary evidence.
- Non-blocking blind-spot scouting: Runs one bounded scout once `#0`, `target_profile.md`, and `reference_landmarks.json` settle (staying dormant on self-contained or ultra-short tasks), and scouts again on stagnation, disproof streaks, or Coordinator and Watchdog requests (routing outer `rsi-default` requests into `<inner_session>/knowledge/` and flagging unbenchmarked priors in Sections 5 and 6).
- Standalone sidecar runs: Run `sidecar-watchdog --reference` externally to inspect any session, distill completed sessions with `sidecar-knowledge-distill`, or survey upstream repositories and papers with `sidecar-knowledge-survey`.

<details>
<summary>Run manual external experiments or clear unconfirmed cleanup</summary>

When benchmarks must run manually on an external cluster, ask the Coordinator to set Experimenter quota to 0 after in-flight runs finish. Once a candidate enters the experiment queue, check `<output-dir>/<session>/explorations/<id>-<name>/record.md` for its workspace path and benchmark request.

After running the benchmark and stopping all test processes, write structured results to `experiment_report.json` (plus optional notes in `experiment_report.md`, up to 1 MiB) in that node folder. Then tell the Coordinator in chat to record the report.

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
  "experiment_commands": ["python runtime/eval/workers/experimenter-1/run_bench.py --concurrency 16"],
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

The left sidebar lists every agent pane, session controls, the Accounts & Budgets entry, and nested inner sessions, while the top-right badge tracks cumulative spend and active runtime against configured limits:

- Host resources strip: Underneath the goal on Overview, a compact strip surfaces the execution host's CPU cores, 1-minute load, memory, GPUs, disk headroom, and live experiment slot leases (reflecting the remote server directly on `--ssh` sessions, while full per-slot tables live on Cost & usage).
- Agent team canvas and stage pools: Each logical seat renders as one card tracking its active shift generation and cumulative deliveries or reviews, with earlier shifts folded in the sidebar. Exploration, Experiment, and Review pools align active `#ID` handoffs horizontally with labeled bus wires alongside Watchdog and Knowledge seats.
- Clean status and step counts: Active turns light up, waiting members idle at zero tokens, paused standby seats show steel-slate `‖`, and finished seats fade to `○`. Sidebar rows keep only icon, full role name, and aligned state word, while Agent team cards and member pane headers display unit-labeled tool steps (`63 steps`).
- Multi-account badges and drill-downs: With multiple accounts active, team cards, Cost & usage, Overview rows, and node headers show `@account` badges and scope green relay availability to active model families. Turn-1 quota hits rebind in place without empty retired shells; click dormant members to read full transcripts from Turn 1, or click a live child/`--ssh` Coordinator to connect.

Opening a `sidecar-*` subworkflow adapts both upper views to that sidecar's role. Knowledge sidecars draw a category-grouped Knowledge graph with Section 8 links and runnable script badges, `sidecar-checker` lays out Review verdicts with direct links to standalone reports, and `sidecar-watchdog` renders an Oversight timeline highlighting periodic reflections.

Switching to Agent team inside any sidecar shows its upstream input source, active seats, and downstream verification or target-session pulse. Clicking the target session card drills into a read-only view of that referenced session.

Amber and rose badges mark only the specific seat that hit a quota limit, sign-in prompt, or runtime error, so manual team pauses never look like an alarm wall. When an exception, multi-branch fault, backend login failure, or `--ssh` drop pauses execution, the top alert bar stays compact on one or two lines.

Click `[Details]` or the alert headline on any terminal pane, or press `d` in `Work progress`, to open the full diagnostic modal with the trailing `runtime/workflow.log` error block, one-click clipboard copy, and a direct jump to the affected member pane.

Each exploration card places `#ID` on its top border and pairs total node runtime with phase durations across Explore, Queue, Experiment, and Review. Passive waits name what the branch is waiting on: queued for experiment, awaiting conclusion, monitoring inner run (`rsi-default`), queued for review, reviewing, awaiting closeout, awaiting quota, or sign in required.

Each eligible Explorer seat starts with a real `#ID` (`Selecting`, displaying its live cognitive step across Studying sources, Reflecting, Selecting direction, or Experimenting with live minute timers) instead of a synthetic placeholder card. Double-clicking any active card, or pressing `Enter`, opens that seat's live terminal conversation.

Cards align up to three metrics in `#0` condition order, leading each row with net gain over the strongest measured parent. Full `"valid"` runs appear green when improved, rose when regressed, and sky when flat; fast `"reference"` screens stay amber and turn rose on a drop.

Non-`#0` parents add a cumulative delta against `#0` on wide viewports, and Proposal and Experiments tabs share the same multi-condition table with role attribution and spend.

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

Inside Progress charts, the default active-runtime view pairs the score curve with synchronized member activity lanes underneath (one lane per seat across rotations). Lanes show which member worked on each node, benchmark compute windows, Watchdog interventions, and pause boundaries, while widescreen viewports add a summary rail and clickable milestone strip.

Press `y` or click Raw, Gain %, or Multiple × to switch the Y-axis scale, reference lines, milestone strip, and Overview benchmark cells together. Gain % and Multiple × anchor `#0` at 0% and 1.00× and orient improvements upward for both higher- and lower-is-better metrics (keeping series with a zero or negative `#0` baseline on Raw).

Press `x` to switch the X-axis across step, USD cost, LLM calls, total tokens, or compute time, and click the PNG button to open a high-resolution chart. On terminals without Kitty graphics (such as Terminal.app or iTerm2), switch Y-axis scales on the Overview header and click any metric name to open its PNG. The benchmark table keeps `#0` first, shifting from columns to rows as more nodes are measured.

### Live report.md and charts

ForeRSI refreshes `<output-dir>/<session>/report.md` and `report_assets/` automatically whenever nodes record measurements or branches settle:

- Overview and metric progress: Summarizes the task goal, latest Watchdog report link, and baseline versus strongest verified score per condition.
- Efficiency and cost: Breaks down active runtime, experiment compute time, hot-reload and warm-reuse launch counts versus cold starts, startup-load versus active-evaluation seconds, deduplicated token usage across branch forks, call counts, and estimated USD spend by role, model, and node.
- Explorations, knowledge, and measurements: Lists baseline, active, leading, mature, and recent nodes (full unpruned history lives in `explorations/lineage.sqlite3`), promoted knowledge articles, condition-grouped benchmark tables, and any pending resource cleanup notices.
- Milestone and trajectory charts: Renders adopted milestone progression alongside the full search trajectory in animated SVG and high-DPI PNG formats, pairing active-runtime curves with synchronized per-member activity and spend lanes underneath and providing collapsible alternate views across active runtime and evaluation steps.
