/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
 *
 * Pure-white Swiss architectural controller for the ForeRSI homepage:
 * - Bilingual i18n toggle (?lang=zh|en + localStorage + docs route sync)
 * - CLI package-manager & quickstart console switchers with clipboard feedback
 * - Live Split Workbench: native terminal sidebar + interactive branching DAG /
 *   role topology SVG + HiDPI Pareto step-frontier & 5-role swimlane canvas +
 *   tabbed Audit & Evidence inspector
 * - Empirical trajectory cards & animated before/after mechanism dialog
 */

(function () {
  "use strict";

  var DATA = window.FORERSI_DATA;
  if (!DATA) return;

  var state = {
    lang: resolveInitialLang(),
    installMgr: "uv",
    quickKey: "cpu",
    trajIdx: 0,
    progress: 1.0,
    playing: false,
    rafId: 0,
    lastTs: 0,
    upperView: "dag",
    lowerTab: "node",
    selectedNodeId: DATA.trajectories[0].workspace.selected,
    modalTrajIdx: 0,
    modalAnimId: 0
  };

  function resolveInitialLang() {
    try {
      var params = new URLSearchParams(window.location.search);
      var q = (params.get("lang") || "").toLowerCase();
      if (q === "zh" || q === "zh-cn") return "zh";
      if (q === "en") return "en";
      var saved = localStorage.getItem("forersi_lang");
      if (saved === "zh" || saved === "en") return saved;
    } catch (_) {
      /* ignore storage access restrictions */
    }
    var nav = ((navigator.language || navigator.userLanguage || "en") + "").toLowerCase();
    return nav.indexOf("zh") === 0 ? "zh" : "en";
  }

  function dict() {
    return DATA.i18n[state.lang] || DATA.i18n.en;
  }

  function activeTraj() {
    return DATA.trajectories[state.trajIdx] || DATA.trajectories[0];
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function docsPrefix() {
    return state.lang === "zh" ? "./docs/zh/" : "./docs/";
  }

  /* ------------------------------------------------------------------ *
   * Language & Document Links
   * ------------------------------------------------------------------ */

  function applyLanguage() {
    var d = dict();
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    document.title =
      state.lang === "zh"
        ? "ForeRSI · 面向多角色 Agent 团队的递归自我改进框架"
        : "ForeRSI · Recursive Self-Improvement for Agent Teams";

    var nodes = document.querySelectorAll("[data-i18n]");
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute("data-i18n");
      if (d[key] != null) {
        nodes[i].textContent = d[key];
      }
    }

    var langBtn = document.getElementById("lang-toggle");
    if (langBtn) langBtn.textContent = d.langBtn;

    var base = docsPrefix();
    var linkMap = {
      "nav-docs": base,
      "hero-docs-btn": base,
      "foot-docs": base,
      "link-cpu-task": base + "tasks/kaggle-house-prices/",
      "link-guide": base + "guide/",
      "foot-guide": base + "guide/",
      "link-wf": base + "workflows/",
      "foot-wf": base + "workflows/",
      "link-cli": base + "cli/",
      "foot-cli": base + "cli/",
      "foot-tasks": base + "tasks/",
      "foot-contrib": base + "contributing/"
    };
    Object.keys(linkMap).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.setAttribute("href", linkMap[id]);
    });

    renderInstallCommand();
    renderQuickstart();
    renderScenarioTabs();
    renderWorkbench();
    renderEvidenceCards();
  }

  /* ------------------------------------------------------------------ *
   * Install & Quickstart Console Switchers
   * ------------------------------------------------------------------ */

  function renderInstallCommand() {
    var cmdEl = document.getElementById("hero-cmd");
    if (cmdEl) {
      cmdEl.textContent = DATA.install[state.installMgr] || DATA.install.uv;
    }
    var btns = document.querySelectorAll(".im-btn");
    for (var i = 0; i < btns.length; i++) {
      btns[i].classList.toggle("active", btns[i].getAttribute("data-im") === state.installMgr);
    }
  }

  function renderQuickstart() {
    var entry = DATA.quickstart[state.quickKey] || DATA.quickstart.cpu;
    var loc = entry[state.lang] || entry.en;
    var sumEl = document.getElementById("qs-summary");
    var codeEl = document.getElementById("qs-code");
    if (sumEl) sumEl.textContent = loc.summary;
    if (codeEl) codeEl.textContent = loc.code;

    var tabs = document.querySelectorAll(".qsc-tab");
    for (var i = 0; i < tabs.length; i++) {
      tabs[i].classList.toggle("active", tabs[i].getAttribute("data-q") === state.quickKey);
    }
  }

  function copyWithFeedback(text, btn) {
    if (!btn || !text) return;
    var d = dict();
    var done = function () {
      btn.textContent = d.copied;
      clearTimeout(btn._copyTimer);
      btn._copyTimer = setTimeout(function () {
        btn.textContent = d.copy;
      }, 1500);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(function () {
        fallbackCopy(text, done);
      });
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, cb) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      cb();
    } catch (_) {
      /* ignore */
    }
    document.body.removeChild(ta);
  }

  /* ------------------------------------------------------------------ *
   * Centerpiece Split Workbench
   * ------------------------------------------------------------------ */

  function renderScenarioTabs() {
    var host = document.getElementById("wb-scenarios");
    if (!host) return;
    var html = "";
    for (var i = 0; i < DATA.trajectories.length; i++) {
      var tr = DATA.trajectories[i];
      var active = i === state.trajIdx ? " active" : "";
      var label = tr.tabLabel[state.lang] || tr.tabLabel.en;
      html +=
        '<button type="button" role="tab" class="wb-scen-tab' +
        active +
        '" aria-selected="' +
        (i === state.trajIdx ? "true" : "false") +
        '" data-traj="' +
        i +
        '">' +
        esc(label) +
        "</button>";
    }
    host.innerHTML = html;
  }

  function selectTrajectory(idx) {
    if (idx < 0 || idx >= DATA.trajectories.length) return;
    stopPlayback();
    state.trajIdx = idx;
    state.progress = 1.0;
    state.selectedNodeId = DATA.trajectories[idx].workspace.selected;
    renderScenarioTabs();
    renderWorkbench();
  }

  function parseDurationSeconds(durLabel) {
    var parts = String(durLabel || "03:05").split(":");
    if (parts.length !== 2) return 185;
    return parseInt(parts[0], 10) * 60 + parseInt(parts[1], 10);
  }

  function formatDurationSeconds(sec) {
    var s = Math.max(0, Math.round(sec));
    var mm = Math.floor(s / 60);
    var ss = s % 60;
    return (mm < 10 ? "0" : "") + mm + ":" + (ss < 10 ? "0" : "") + ss;
  }

  function currentBestPoint(tr, prog) {
    var best = tr.points[0];
    for (var i = 0; i < tr.points.length; i++) {
      var p = tr.points[i];
      if (p.t <= prog + 0.001 && p.kind !== "gated") {
        if (tr.higherBetter ? p.val >= best.val : p.val <= best.val) {
          best = p;
        }
      }
    }
    return best;
  }

  function updatePlayButtonLabel() {
    var btn = document.getElementById("wb-play");
    if (!btn) return;
    var d = dict();
    if (state.playing) {
      btn.textContent = "❚❚ " + d.wbPause;
    } else if (state.progress >= 0.995) {
      btn.textContent = "↻ " + d.wbReplay;
    } else {
      btn.textContent = "▶ " + d.wbPlay;
    }
  }

  function startPlayback(fromStart) {
    if (fromStart || state.progress >= 0.995) {
      state.progress = 0.05;
    }
    state.playing = true;
    state.lastTs = 0;
    updatePlayButtonLabel();
    cancelAnimationFrame(state.rafId);
    state.rafId = requestAnimationFrame(stepPlayback);
  }

  function stopPlayback() {
    state.playing = false;
    cancelAnimationFrame(state.rafId);
    updatePlayButtonLabel();
  }

  function stepPlayback(ts) {
    if (!state.playing) return;
    if (!state.lastTs) state.lastTs = ts;
    var dt = (ts - state.lastTs) / 1000;
    state.lastTs = ts;
    state.progress = Math.min(1.0, state.progress + dt / 6.8);

    var tr = activeTraj();
    var latestNode = tr.workspace.nodes[0];
    for (var i = 0; i < tr.workspace.nodes.length; i++) {
      if (tr.workspace.nodes[i].t <= state.progress + 0.002) {
        latestNode = tr.workspace.nodes[i];
      }
    }
    if (latestNode) {
      state.selectedNodeId = latestNode.id;
    }

    renderWorkbenchFrame();

    if (state.progress >= 1.0) {
      state.progress = 1.0;
      state.selectedNodeId = tr.workspace.selected;
      stopPlayback();
      renderWorkbenchFrame();
      return;
    }
    state.rafId = requestAnimationFrame(stepPlayback);
  }

  function renderWorkbench() {
    var tr = activeTraj();
    var slugEl = document.getElementById("wbs-slug");
    var cmdEl = document.getElementById("wbs-cmd");
    var wfEl = document.getElementById("wbm-wf");
    var countsEl = document.getElementById("wbm-counts");
    var unitEl = document.getElementById("wbm-unit");
    var chartTitleEl = document.getElementById("wb-chart-title");

    if (slugEl) slugEl.textContent = tr.slug;
    if (cmdEl) cmdEl.textContent = tr.cmd;
    if (wfEl) wfEl.textContent = tr.workflowName;
    if (countsEl) countsEl.innerHTML = tr.workspace.counts[state.lang] || tr.workspace.counts.en;
    if (unitEl) unitEl.textContent = tr.unit[state.lang] || tr.unit.en;
    if (chartTitleEl) {
      chartTitleEl.textContent =
        state.lang === "zh"
          ? "前沿阶梯曲线与多角色并发时间轴"
          : "PARETO FRONTIER & ROLE CONCURRENCY";
    }

    var viewBtns = document.querySelectorAll("#wb-upper-tabs .wb-vbtn");
    for (var i = 0; i < viewBtns.length; i++) {
      viewBtns[i].classList.toggle("active", viewBtns[i].getAttribute("data-view") === state.upperView);
    }

    var lowBtns = document.querySelectorAll("#wb-lower-tabs .wb-itab");
    for (var j = 0; j < lowBtns.length; j++) {
      lowBtns[j].classList.toggle("active", lowBtns[j].getAttribute("data-lower") === state.lowerTab);
    }

    renderWorkbenchFrame();
  }

  function renderWorkbenchFrame() {
    var tr = activeTraj();
    var scrub = document.getElementById("wb-scrub");
    if (scrub) scrub.value = String(Math.round(state.progress * 1000));

    var totalUnits = parseDurationSeconds(tr.durationLabel);
    var curUnits = totalUnits * state.progress;
    var clockEl = document.getElementById("wb-clock");
    if (clockEl) {
      clockEl.textContent = formatDurationSeconds(curUnits) + " / " + tr.durationLabel;
    }

    var bestPt = currentBestPoint(tr, state.progress);
    var bigEl = document.getElementById("wbm-big");
    var subEl = document.getElementById("wbm-sub");
    if (bigEl) {
      bigEl.textContent =
        state.progress >= 0.95 ? tr.headlineDelta : tr.formatCurrentDelta(bestPt.val);
    }
    if (subEl) {
      subEl.textContent =
        state.progress >= 0.95 ? tr.headlineSub : tr.formatCurrentSub(bestPt.val);
    }

    updatePlayButtonLabel();
    renderTerminalSidebar(tr);
    if (state.upperView === "team") {
      renderTeamTopologySvg(tr);
    } else {
      renderDagSvg(tr);
    }
    renderFrontierCanvas(tr);
    renderInspector(tr);
  }

  function isRoleRunningAt(tr, memberName, prog) {
    if (prog >= 0.995) return false;
    var key = memberName.replace(/-1$/, "");
    for (var i = 0; i < tr.lanes.length; i++) {
      var lane = tr.lanes[i];
      if (lane.role === memberName || lane.role === key) {
        for (var s = 0; s < lane.segs.length; s++) {
          if (prog >= lane.segs[s][0] && prog <= lane.segs[s][1]) return true;
        }
      }
    }
    return false;
  }

  function renderTerminalSidebar(tr) {
    var treeEl = document.getElementById("wbs-tree");
    if (!treeEl) return;
    var html = "";
    var groups = tr.workspace.sidebar;
    for (var g = 0; g < groups.length; g++) {
      var grp = groups[g];
      html += '<div class="wbs-grp">▾ ' + esc(grp.group) + "</div>";
      for (var m = 0; m < grp.members.length; m++) {
        var mem = grp.members[m];
        var liveRun = state.progress < 0.995 ? isRoleRunningAt(tr, mem.name, state.progress) : mem.st === "run";
        var dotCls = liveRun ? "run" : "idle";
        html +=
          '<div class="wbs-mem">' +
          '<span class="wbs-mem-l"><i class="wbs-dot ' +
          dotCls +
          '"></i><span>' +
          esc(mem.name) +
          "</span></span>" +
          '<span class="wbs-tag">' +
          esc(mem.tag) +
          "</span>" +
          "</div>";
      }
    }
    treeEl.innerHTML = html;
  }

  function collectAncestors(nodes, targetId) {
    var byId = {};
    for (var i = 0; i < nodes.length; i++) byId[nodes[i].id] = nodes[i];
    var activeEdges = {};
    var stack = [targetId];
    var seen = {};
    while (stack.length) {
      var cur = stack.pop();
      if (seen[cur] || !byId[cur]) continue;
      seen[cur] = true;
      var parents = byId[cur].parents || [];
      for (var p = 0; p < parents.length; p++) {
        activeEdges[parents[p] + "->" + cur] = true;
        stack.push(parents[p]);
      }
    }
    return activeEdges;
  }

  function renderDagSvg(tr) {
    var svg = document.getElementById("wb-dag-svg");
    if (!svg) return;
    var nodes = tr.workspace.nodes;
    var byId = {};
    for (var i = 0; i < nodes.length; i++) byId[nodes[i].id] = nodes[i];
    var lineage = collectAncestors(nodes, state.selectedNodeId);

    var W = 114;
    var H = 48;
    var halfW = W / 2;
    var halfH = H / 2;

    var edgesSvg = "";
    for (var n = 0; n < nodes.length; n++) {
      var node = nodes[n];
      var nodeVisible = node.t <= state.progress + 0.02;
      var parents = node.parents || [];
      for (var p = 0; p < parents.length; p++) {
        var par = byId[parents[p]];
        if (!par) continue;
        var x1 = par.x + halfW;
        var y1 = par.y;
        var x2 = node.x - halfW;
        var y2 = node.y;
        var cx = x1 + (x2 - x1) * 0.52;
        var key = par.id + "->" + node.id;
        var isLineage = !!lineage[key];
        var isRej = node.status === "rej";
        var isSynth = parents.length > 1;
        var stroke = "#CBD5E1";
        var width = "1.4";
        if (isRej) {
          stroke = "#E05263";
        } else if (isLineage) {
          stroke = isSynth ? "#0D9468" : "#1668DC";
          width = "2.1";
        }
        var dash = isRej ? ' stroke-dasharray="4 3"' : "";
        var opacity = nodeVisible ? "1" : "0.22";
        edgesSvg +=
          '<path d="M' +
          x1 +
          " " +
          y1 +
          " C" +
          cx +
          " " +
          y1 +
          ", " +
          cx +
          " " +
          y2 +
          ", " +
          x2 +
          " " +
          y2 +
          '" fill="none" stroke="' +
          stroke +
          '" stroke-width="' +
          width +
          '"' +
          dash +
          ' opacity="' +
          opacity +
          '"/>';
      }
    }

    var cardsSvg = "";
    for (var k = 0; k < nodes.length; k++) {
      var nd = nodes[k];
      var vis = nd.t <= state.progress + 0.02;
      var isSel = nd.id === state.selectedNodeId;
      var rx = nd.x - halfW;
      var ry = nd.y - halfH;

      var fill = "#FFFFFF";
      var border = "#CBD5E1";
      var badgeFill = "#F1F5F9";
      var badgeColor = "#3A4354";
      var deltaColor = "#1668DC";

      if (nd.status === "rej") {
        fill = "#FFF8F8";
        border = isSel ? "#D9383A" : "#F3B4B6";
        badgeFill = "#FEF2F2";
        badgeColor = "#D9383A";
        deltaColor = "#D9383A";
      } else if (nd.parents && nd.parents.length > 1) {
        fill = "#F4FBF8";
        border = isSel ? "#0D9468" : "#86EFAC";
        badgeFill = "#ECFDF5";
        badgeColor = "#0D9468";
        deltaColor = "#0D9468";
      } else if (nd.status === "mature") {
        fill = "#FFFFFF";
        border = isSel ? "#1668DC" : "#93C5FD";
        badgeFill = "#EFF5FF";
        badgeColor = "#1668DC";
        deltaColor = "#0D9468";
      } else if (isSel) {
        border = "#0A0F1A";
      }

      var shortName = nd.name.length > 16 ? nd.name.slice(0, 15) + "…" : nd.name;
      var halo = isSel
        ? '<rect x="' +
          (rx - 3) +
          '" y="' +
          (ry - 3) +
          '" width="' +
          (W + 6) +
          '" height="' +
          (H + 6) +
          '" rx="7" fill="none" stroke="' +
          border +
          '" stroke-width="1.4" opacity="0.35"/>'
        : "";

      cardsSvg +=
        '<g class="dag-node" data-node="' +
        esc(nd.id) +
        '" style="cursor:pointer" opacity="' +
        (vis ? "1" : "0.26") +
        '">' +
        halo +
        '<rect x="' +
        rx +
        '" y="' +
        ry +
        '" width="' +
        W +
        '" height="' +
        H +
        '" rx="5" fill="' +
        fill +
        '" stroke="' +
        border +
        '" stroke-width="' +
        (isSel ? "1.8" : "1.2") +
        '"' +
        (nd.status === "rej" ? ' stroke-dasharray="3.5 2"' : "") +
        "/>" +
        '<rect x="' +
        (rx + 6) +
        '" y="' +
        (ry + 6) +
        '" width="24" height="14" rx="3" fill="' +
        badgeFill +
        '"/>' +
        '<text x="' +
        (rx + 18) +
        '" y="' +
        (ry + 16) +
        '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.2" font-weight="700" fill="' +
        badgeColor +
        '">#' +
        esc(nd.id) +
        "</text>" +
        '<text x="' +
        (rx + W - 7) +
        '" y="' +
        (ry + 16) +
        '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.2" font-weight="600" fill="' +
        deltaColor +
        '">' +
        esc(nd.delta) +
        "</text>" +
        '<text x="' +
        (rx + 7) +
        '" y="' +
        (ry + 35) +
        '" font-family="Inter, PingFang SC, sans-serif" font-size="9.8" font-weight="600" fill="#0A0F1A">' +
        esc(shortName) +
        "</text>" +
        "</g>";
    }

    svg.innerHTML = edgesSvg + cardsSvg;
  }

  function renderTeamTopologySvg(tr) {
    var svg = document.getElementById("wb-dag-svg");
    if (!svg) return;
    var isRsi = tr.id === "rsi";
    var zh = state.lang === "zh";

    if (isRsi) {
      svg.innerHTML =
        '<rect x="16" y="88" width="106" height="68" rx="5" fill="#FFFFFF" stroke="#0A0F1A" stroke-width="1.3"/>' +
        '<text x="69" y="114" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#0A0F1A">Coordinator</text>' +
        '<text x="69" y="132" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#687387">' +
        (zh ? "演进目标与预算" : "RSI spec & budget") +
        "</text>" +
        '<path d="M122 122 L166 122" stroke="#64748B" stroke-width="1.4"/>' +
        '<rect x="166" y="64" width="150" height="116" rx="6" fill="#EEF2FF" stroke="#4F46E5" stroke-width="1.5"/>' +
        '<text x="241" y="88" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.8" font-weight="700" fill="#4F46E5">Supervisor (warm)</text>' +
        '<text x="241" y="108" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.6" fill="#3A4354">' +
        (zh ? "1. 审计内层全量原始轨迹" : "1. Audit full raw transcripts") +
        "</text>" +
        '<text x="241" y="126" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.6" fill="#3A4354">' +
        (zh ? "2. 重构 workflow.py / prompts" : "2. Edit workflow.py & prompts") +
        "</text>" +
        '<text x="241" y="144" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.6" fill="#3A4354">' +
        (zh ? "3. 热切换实跑验证 (<1ms 回滚)" : "3. Live hot-switch (<1ms rollback)") +
        "</text>" +
        '<path d="M316 122 L364 122" stroke="#0D9468" stroke-width="1.6"/>' +
        '<rect x="364" y="76" width="156" height="92" rx="6" fill="#FFF8F8" stroke="#D9383A" stroke-width="1.4"/>' +
        '<text x="442" y="101" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#D9383A">Checker (blind reset)</text>' +
        '<text x="442" y="121" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#3A4354">' +
        (zh ? "定量核对收敛效率与通用性" : "Causal velocity & generality") +
        "</text>" +
        '<text x="442" y="141" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.3" font-weight="600" fill="#0D9468">--workflow &lt;mature_dir&gt;</text>';
      return;
    }

    svg.innerHTML =
      '<rect x="14" y="92" width="96" height="62" rx="5" fill="#FFFFFF" stroke="#0A0F1A" stroke-width="1.3"/>' +
      '<text x="62" y="117" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="700" fill="#0A0F1A">Coordinator</text>' +
      '<text x="62" y="134" text-anchor="middle" font-family="Inter, sans-serif" font-size="9" fill="#687387">' +
      (zh ? "任务契约 + #0" : "Task spec + #0") +
      "</text>" +
      '<path d="M110 112 L144 54 M110 123 L144 123 M110 134 L144 192" stroke="#94A3B8" stroke-width="1.3" fill="none"/>' +
      '<rect x="144" y="28" width="114" height="48" rx="4" fill="#EFF5FF" stroke="#1668DC" stroke-width="1.3"/>' +
      '<text x="201" y="49" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="700" fill="#1668DC">Explorer 1</text>' +
      '<text x="201" y="64" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.6" fill="#3A4354">git worktree A</text>' +
      '<rect x="144" y="99" width="114" height="48" rx="4" fill="#EFF5FF" stroke="#1668DC" stroke-width="1.3"/>' +
      '<text x="201" y="120" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="700" fill="#1668DC">Explorer 2</text>' +
      '<text x="201" y="135" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.6" fill="#3A4354">git worktree B</text>' +
      '<rect x="144" y="170" width="114" height="48" rx="4" fill="#ECFDF5" stroke="#0D9468" stroke-width="1.3"/>' +
      '<text x="201" y="191" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="700" fill="#0D9468">Watchdog</text>' +
      '<text x="201" y="206" text-anchor="middle" font-family="Inter, sans-serif" font-size="8.8" fill="#3A4354">' +
      (zh ? "配额调度 · 知识提纯" : "Quotas · KB curation") +
      "</text>" +
      '<path d="M258 52 L292 86 M258 123 L292 96" stroke="#1668DC" stroke-width="1.4" fill="none"/>' +
      '<rect x="292" y="64" width="112" height="56" rx="5" fill="#FFFBEB" stroke="#C97A10" stroke-width="1.3"/>' +
      '<text x="348" y="87" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="700" fill="#C97A10">Experimenter</text>' +
      '<text x="348" y="103" text-anchor="middle" font-family="Inter, sans-serif" font-size="8.8" fill="#3A4354">' +
      (zh ? "热环境快筛 + 标准评测" : "Warm probe + eval") +
      "</text>" +
      '<path d="M404 92 L426 92" stroke="#0A0F1A" stroke-width="1.4"/>' +
      '<rect x="426" y="60" width="102" height="64" rx="5" fill="#FFF8F8" stroke="#D9383A" stroke-width="1.4"/>' +
      '<text x="477" y="84" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="700" fill="#D9383A">Checker</text>' +
      '<text x="477" y="99" text-anchor="middle" font-family="Inter, sans-serif" font-size="8.6" fill="#3A4354">' +
      (zh ? "重置会话独立盲审" : "Fresh blind audit") +
      "</text>" +
      '<text x="477" y="113" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.4" font-weight="600" fill="#0D9468">mature + KB</text>' +
      '<path d="M477 124 L477 194 L258 194" stroke="#0D9468" stroke-width="1.3" stroke-dasharray="4 3" fill="none"/>';
  }

  /* ------------------------------------------------------------------ *
   * HiDPI Retina Pareto Frontier & 5-Role Swimlane Canvas
   * ------------------------------------------------------------------ */

  function renderFrontierCanvas(tr) {
    var canvas = document.getElementById("wb-frontier-canvas");
    if (!canvas) return;
    var box = canvas.parentElement;
    var cssW = (box && box.clientWidth) || 520;
    var cssH = (box && box.clientHeight) || 246;
    var dpr = Math.min(window.devicePixelRatio || 1, 3);

    var targetW = Math.round(cssW * dpr);
    var targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    var ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    var padL = 82;
    var padR = 24;
    var chartTop = 20;
    var chartBot = Math.round(cssH * 0.56);
    var plotW = Math.max(120, cssW - padL - padR);
    var plotH = Math.max(70, chartBot - chartTop);

    var xOf = function (t) {
      return padL + Math.max(0, Math.min(1, t)) * plotW;
    };
    var yOf = function (val) {
      var norm = (val - tr.yMin) / (tr.yMax - tr.yMin || 1);
      if (!tr.higherBetter) {
        norm = 1 - norm;
      }
      return chartBot - Math.max(0.05, Math.min(0.95, norm)) * plotH;
    };

    /* Subtle editorial horizontal grid */
    ctx.strokeStyle = "#EEF2F7";
    ctx.lineWidth = 1;
    for (var g = 0; g <= 3; g++) {
      var gy = chartTop + (plotH * g) / 3;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(cssW - padR, gy);
      ctx.stroke();
    }

    var baseY = yOf(tr.baselineVal);

    /* Left Y-axis bounds in mono (suppress tick if within 16px of B0) */
    ctx.fillStyle = "#8490A3";
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    var topLabelVal = tr.higherBetter ? tr.yMax : tr.yMin;
    var botLabelVal = tr.higherBetter ? tr.yMin : tr.yMax;
    var fmtAxis = function (v) {
      return tr.id === "kaggle" ? v.toFixed(3) : tr.id === "rsi" ? v.toFixed(0) + "%" : v.toFixed(0);
    };
    if (Math.abs(baseY - (chartTop + 4)) > 16) {
      ctx.fillText(fmtAxis(topLabelVal), padL - 8, chartTop + 4);
    }
    if (Math.abs(baseY - (chartBot - 2)) > 16) {
      ctx.fillText(fmtAxis(botLabelVal), padL - 8, chartBot - 2);
    }

    /* Coral dashed B0 baseline rule matching progress_charts.py */
    ctx.save();
    ctx.strokeStyle = "#E05263";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, baseY);
    ctx.lineTo(cssW - padR, baseY);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#D9383A";
    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.fillText("B₀", padL - 8, baseY);

    /* Build monotonic step-frontier up to state.progress */
    var validPts = [];
    var gatedPts = [];
    for (var i = 0; i < tr.points.length; i++) {
      var pt = tr.points[i];
      if (pt.t <= state.progress + 0.002) {
        if (pt.kind === "gated") gatedPts.push(pt);
        else validPts.push(pt);
      }
    }

    if (validPts.length > 0) {
      var endX = xOf(Math.max(validPts[validPts.length - 1].t, Math.min(state.progress, 0.98)));

      /* Soft cobalt area wash under step-frontier */
      var grad = ctx.createLinearGradient(0, chartTop, 0, chartBot);
      grad.addColorStop(0, "rgba(22, 104, 220, 0.14)");
      grad.addColorStop(1, "rgba(22, 104, 220, 0.01)");

      ctx.beginPath();
      ctx.moveTo(xOf(validPts[0].t), chartBot);
      for (var s = 0; s < validPts.length; s++) {
        var px = xOf(validPts[s].t);
        var py = yOf(validPts[s].val);
        if (s === 0) {
          ctx.lineTo(px, py);
        } else {
          ctx.lineTo(px, yOf(validPts[s - 1].val));
          ctx.lineTo(px, py);
        }
      }
      ctx.lineTo(endX, yOf(validPts[validPts.length - 1].val));
      ctx.lineTo(endX, chartBot);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      /* Crisp 2.2px ForeRSI Cobalt step-frontier stroke */
      ctx.beginPath();
      for (var c = 0; c < validPts.length; c++) {
        var cx = xOf(validPts[c].t);
        var cy = yOf(validPts[c].val);
        if (c === 0) {
          ctx.moveTo(cx, cy);
        } else {
          ctx.lineTo(cx, yOf(validPts[c - 1].val));
          ctx.lineTo(cx, cy);
        }
      }
      ctx.lineTo(endX, yOf(validPts[validPts.length - 1].val));
      ctx.strokeStyle = "#1668DC";
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    /* Gated / rejected markers (crimson X) */
    for (var r = 0; r < gatedPts.length; r++) {
      var gp = gatedPts[r];
      var gx = xOf(gp.t);
      var gy2 = Math.min(chartBot - 10, baseY + 11);
      var isSelG = gp.nodeId === state.selectedNodeId;

      if (isSelG) {
        ctx.beginPath();
        ctx.arc(gx, gy2, 9, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(217, 56, 58, 0.14)";
        ctx.fill();
      }

      ctx.strokeStyle = "#D9383A";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(gx - 4, gy2 - 4);
      ctx.lineTo(gx + 4, gy2 + 4);
      ctx.moveTo(gx + 4, gy2 - 4);
      ctx.lineTo(gx - 4, gy2 + 4);
      ctx.stroke();

      ctx.fillStyle = "#D9383A";
      ctx.font = '600 9.5px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText(gp.label, gx, gy2 + 12);
    }

    /* Valid & synthesized frontier markers + non-overlapping callout labels */
    for (var m = 0; m < validPts.length; m++) {
      var vp = validPts[m];
      var vx = xOf(vp.t);
      var vy = yOf(vp.val);
      var isSelV = vp.nodeId === state.selectedNodeId;
      var isSynth = vp.kind === "synth";

      if (isSelV) {
        ctx.beginPath();
        ctx.arc(vx, vy, 9.5, 0, Math.PI * 2);
        ctx.fillStyle = isSynth ? "rgba(13, 148, 104, 0.18)" : "rgba(22, 104, 220, 0.18)";
        ctx.fill();
      }

      if (isSynth) {
        ctx.save();
        ctx.translate(vx, vy);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = "#0D9468";
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.6;
        ctx.fillRect(-4.5, -4.5, 9, 9);
        ctx.strokeRect(-4.5, -4.5, 9, 9);
        ctx.restore();
      } else {
        ctx.beginPath();
        ctx.arc(vx, vy, 4.4, 0, Math.PI * 2);
        ctx.fillStyle = vp.kind === "base" ? "#0A0F1A" : "#1668DC";
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = "#FFFFFF";
        ctx.stroke();
      }

      ctx.font = (isSynth ? "700 " : "600 ") + '9.5px "JetBrains Mono", monospace';
      ctx.fillStyle = isSynth ? "#0D9468" : vp.kind === "base" ? "#475569" : "#1668DC";
      if (m === validPts.length - 1 && vx > cssW - 76) {
        ctx.textAlign = "right";
        ctx.fillText(vp.label, vx + 6, Math.max(11, vy - 11));
      } else if (m === 0) {
        ctx.textAlign = "left";
        ctx.fillText(vp.label, vx - 4, Math.max(11, vy - 10));
      } else {
        ctx.textAlign = "center";
        ctx.fillText(vp.label, vx, Math.max(11, vy - 11));
      }
    }

    /* Divider between Pareto Frontier and Multi-Role Swimlanes */
    var laneTop = chartBot + 22;
    ctx.strokeStyle = "#E4E8F0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(12, laneTop - 7);
    ctx.lineTo(cssW - 12, laneTop - 7);
    ctx.stroke();

    /* Multi-Role Parallel Swimlane Tracks */
    var lanes = tr.lanes || [];
    var availLaneH = Math.max(52, cssH - laneTop - 10);
    var rowH = availLaneH / Math.max(1, lanes.length);

    for (var l = 0; l < lanes.length; l++) {
      var lane = lanes[l];
      var ry = laneTop + l * rowH + rowH * 0.5;

      ctx.fillStyle = "#687387";
      ctx.font = '500 9.2px "JetBrains Mono", monospace';
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(lane.role, padL - 8, ry);

      /* Background track */
      ctx.fillStyle = "#F1F5F9";
      ctx.fillRect(padL, ry - 3, plotW, 6);

      /* Active segments clipped by state.progress */
      ctx.fillStyle = lane.color;
      for (var sg = 0; sg < lane.segs.length; sg++) {
        var s0 = lane.segs[sg][0];
        var s1 = Math.min(lane.segs[sg][1], state.progress);
        if (s1 > s0) {
          var sx = xOf(s0);
          var sw = Math.max(2, xOf(s1) - sx);
          ctx.beginPath();
          if (ctx.roundRect) {
            ctx.roundRect(sx, ry - 3.2, sw, 6.4, 2);
            ctx.fill();
          } else {
            ctx.fillRect(sx, ry - 3.2, sw, 6.4);
          }
        }
      }
    }

    /* Live scrubber playhead when replaying / scrubbing */
    if (state.progress < 0.995) {
      var curX = xOf(state.progress);
      ctx.save();
      ctx.strokeStyle = "rgba(10, 15, 26, 0.35)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(curX, chartTop);
      ctx.lineTo(curX, cssH - 8);
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }

  /* ------------------------------------------------------------------ *
   * Bottom Audit & Evidence Inspector
   * ------------------------------------------------------------------ */

  function statusLabel(st) {
    if (state.lang === "zh") {
      if (st === "mature") return "mature ✓";
      if (st === "rej") return "Checker 驳回";
      return "基线 #0";
    }
    if (st === "mature") return "mature ✓";
    if (st === "rej") return "gated ✕";
    return "baseline #0";
  }

  function renderInspector(tr) {
    var host = document.getElementById("wb-insp-body");
    var nodeTabBtn = document.getElementById("wb-node-tab");
    if (!host) return;

    var nodes = tr.workspace.nodes;
    var sel = nodes[nodes.length - 1];
    for (var i = 0; i < nodes.length; i++) {
      if (nodes[i].id === state.selectedNodeId) {
        sel = nodes[i];
        break;
      }
    }

    if (nodeTabBtn && sel) {
      nodeTabBtn.textContent =
        state.lang === "zh"
          ? "节点 #" + sel.id + " 盲审与实测"
          : "Node #" + sel.id + " Audit & Evidence";
    }

    var zh = state.lang === "zh";

    if (state.lowerTab === "overview") {
      var rows = "";
      for (var n = 0; n < nodes.length; n++) {
        var nd = nodes[n];
        var parentsTxt = nd.parents && nd.parents.length ? "#" + nd.parents.join(" + #") : "root";
        rows +=
          '<tr data-pick="' +
          esc(nd.id) +
          '" class="' +
          (nd.id === sel.id ? "is-sel" : "") +
          '">' +
          '<td class="mono"><b>#' +
          esc(nd.id) +
          "</b></td>" +
          "<td>" +
          esc(nd.name) +
          "</td>" +
          '<td class="mono">' +
          esc(parentsTxt) +
          "</td>" +
          '<td><span class="st-pill ' +
          esc(nd.status) +
          '">' +
          esc(statusLabel(nd.status)) +
          "</span></td>" +
          '<td class="mono num">' +
          esc(nd.metric) +
          " (" +
          esc(nd.delta) +
          ")</td>" +
          '<td class="mono">' +
          esc(nd.model) +
          " · " +
          esc(nd.cost) +
          "</td>" +
          "</tr>";
      }
      host.innerHTML =
        '<div style="overflow-x:auto"><table class="insp-table">' +
        "<thead><tr>" +
        "<th>ID</th>" +
        "<th>" +
        (zh ? "分支假设" : "Hypothesis") +
        "</th>" +
        "<th>" +
        (zh ? "父节点" : "Parents") +
        "</th>" +
        "<th>" +
        (zh ? "盲审状态" : "Gate") +
        "</th>" +
        "<th>" +
        (zh ? "实测指标" : "Verified Metric") +
        "</th>" +
        "<th>" +
        (zh ? "模型与花费" : "Model & Spend") +
        "</th>" +
        "</tr></thead><tbody>" +
        rows +
        "</tbody></table></div>";
      return;
    }

    if (state.lowerTab === "knowledge") {
      var kb = tr.workspace.knowledge || [];
      var kRows = "";
      for (var k = 0; k < kb.length; k++) {
        kRows +=
          "<tr>" +
          '<td><span class="st-pill mature">' +
          esc(kb[k].kind) +
          "</span></td>" +
          '<td class="mono">' +
          esc(kb[k].path) +
          "</td>" +
          "<td>" +
          esc(zh ? kb[k].zh : kb[k].en) +
          "</td>" +
          "</tr>";
      }
      host.innerHTML =
        '<div style="overflow-x:auto"><table class="insp-table">' +
        "<thead><tr>" +
        "<th>" +
        (zh ? "类型" : "Scope") +
        "</th>" +
        "<th>knowledge_base/</th>" +
        "<th>" +
        (zh ? "经实测沉淀的可复用结论" : "Verified Reusable Finding") +
        "</th>" +
        "</tr></thead><tbody>" +
        kRows +
        "</tbody></table></div>";
      return;
    }

    if (state.lowerTab === "cost") {
      var c = tr.workspace.cost;
      host.innerHTML =
        '<div class="insp-stats" style="grid-template-columns:repeat(4,minmax(0,1fr))">' +
        '<div class="insp-stat"><span>' +
        (zh ? "总 API 账单" : "TOTAL API SPEND") +
        "</span><strong>" +
        esc(c.totalUsd) +
        "</strong></div>" +
        '<div class="insp-stat"><span>' +
        (zh ? "端到端耗时" : "WALL-CLOCK TIME") +
        "</span><strong>" +
        esc(c.wallTime) +
        "</strong></div>" +
        '<div class="insp-stat"><span>' +
        (zh ? "实验算力消耗" : "EXPERIMENT COMPUTE") +
        "</span><strong>" +
        esc(c.compute) +
        "</strong></div>" +
        '<div class="insp-stat"><span>' +
        (zh ? "跨 CLI 总 Token" : "TOTAL TOKENS") +
        "</span><strong>" +
        esc(c.tokens) +
        "</strong></div>" +
        "</div>";
      return;
    }

    /* Default: Selected Node Audit & Evidence */
    var parentsLabel =
      sel.parents && sel.parents.length ? "#" + sel.parents.join(" + #") : zh ? "起始仓库" : "root repo";
    host.innerHTML =
      '<div class="insp-node-grid">' +
      "<div>" +
      '<div class="insp-node-title">' +
      '<span class="st-pill ' +
      esc(sel.status) +
      '">' +
      esc(statusLabel(sel.status)) +
      "</span>" +
      "<h4>#" +
      esc(sel.id) +
      " · " +
      esc(sel.name) +
      "</h4>" +
      '<span class="mono" style="font-size:11.5px;color:#687387">' +
      (zh ? "父节点: " : "parents: ") +
      esc(parentsLabel) +
      "</span>" +
      "</div>" +
      '<p class="insp-desc">' +
      esc(zh ? sel.summaryZh : sel.summaryEn) +
      "</p>" +
      "</div>" +
      '<div class="insp-stats">' +
      '<div class="insp-stat"><span>' +
      (zh ? "实测结果" : "MEASUREMENT") +
      "</span><strong>" +
      esc(sel.metric) +
      " (" +
      esc(sel.delta) +
      ")</strong></div>" +
      '<div class="insp-stat"><span>' +
      (zh ? "执行模型" : "ROLE MODEL") +
      "</span><strong>" +
      esc(sel.model) +
      "</strong></div>" +
      '<div class="insp-stat"><span>' +
      (zh ? "节点成本" : "NODE SPEND") +
      "</span><strong>" +
      esc(sel.cost) +
      "</strong></div>" +
      "</div>" +
      "</div>";
  }

  /* ------------------------------------------------------------------ *
   * Section 2: 3 Empirical Case Columns + Mechanism Dialog
   * ------------------------------------------------------------------ */

  function barColor(kind) {
    if (kind === "useful") return "#0D9468";
    if (kind === "gated") return "#D9383A";
    return "#C97A10";
  }

  function buildMiniMechSvg(mech) {
    var scale = 1.05;
    var ox = 54;
    var zh = state.lang === "zh";
    var out =
      '<svg viewBox="0 0 320 48" class="emb-svg" aria-hidden="true">' +
      '<text x="0" y="15" font-family="JetBrains Mono, monospace" font-size="9" fill="#687387">' +
      (zh ? "优化前" : "before") +
      "</text>" +
      '<text x="0" y="38" font-family="JetBrains Mono, monospace" font-size="9" font-weight="600" fill="#0D9468">' +
      (zh ? "合流后" : "after") +
      "</text>";

    for (var i = 0; i < mech.barsBefore.length; i++) {
      var b = mech.barsBefore[i];
      out +=
        '<rect x="' +
        (ox + b.x * scale) +
        '" y="5" width="' +
        b.w * scale +
        '" height="13" rx="2" fill="' +
        barColor(b.kind) +
        '" opacity="0.82"/>';
    }
    for (var j = 0; j < mech.barsAfter.length; j++) {
      var a = mech.barsAfter[j];
      out +=
        '<rect x="' +
        (ox + a.x * scale) +
        '" y="28" width="' +
        a.w * scale +
        '" height="13" rx="2" fill="' +
        barColor(a.kind) +
        '"/>';
    }
    out += "</svg>";
    return out;
  }

  function renderEvidenceCards() {
    var host = document.getElementById("evidence-cards");
    if (!host) return;
    var zh = state.lang === "zh";
    var d = dict();
    var base = docsPrefix();
    var html = "";

    for (var i = 0; i < DATA.trajectories.length; i++) {
      var tr = DATA.trajectories[i];
      var stepsHtml = "";
      for (var s = 0; s < tr.bars.length; s++) {
        var b = tr.bars[s];
        stepsHtml +=
          '<div class="ev-row ' +
          esc(b.cls) +
          '">' +
          '<div class="ev-row-head">' +
          "<span>" +
          esc(zh ? b.zh : b.en) +
          "</span>" +
          '<code class="mono num">' +
          esc(b.val) +
          "</code>" +
          "</div>" +
          '<div class="ev-bar"><div class="ev-fill ' +
          esc(b.cls) +
          '" style="width:' +
          b.pct +
          '%"></div></div>' +
          "</div>";
      }

      html +=
        '<article class="ev-card">' +
        '<div class="ev-top">' +
        '<span class="ev-badge ' +
        esc(tr.badgeClass) +
        '">' +
        esc(zh ? tr.badge.zh : tr.badge.en) +
        "</span>" +
        '<div class="ev-stat"><strong class="num">' +
        esc(tr.headlineDelta) +
        '</strong><span class="mono num">' +
        esc(tr.headlineSub) +
        "</span></div>" +
        "</div>" +
        '<h3 class="ev-title">' +
        esc(zh ? tr.cardTitle.zh : tr.cardTitle.en) +
        "</h3>" +
        '<div class="ev-steps">' +
        stepsHtml +
        "</div>" +
        '<button type="button" class="ev-mech-btn" data-mech="' +
        i +
        '">' +
        '<div class="emb-top">' +
        '<span class="emb-title">' +
        esc(zh ? tr.mech.title.zh : tr.mech.title.en) +
        "</span>" +
        '<span class="emb-cta mono">' +
        esc(d.inspectMech) +
        "</span>" +
        "</div>" +
        buildMiniMechSvg(tr.mech) +
        "</button>" +
        '<div class="ev-foot">' +
        "<span>" +
        esc(zh ? tr.footNote.zh : tr.footNote.en) +
        "</span>" +
        '<a href="' +
        esc(base + tr.docSlug) +
        '">' +
        esc(zh ? tr.footLink.zh : tr.footLink.en) +
        "</a>" +
        "</div>" +
        "</article>";
    }

    host.innerHTML = html;
  }

  function openMechanismModal(idx) {
    var dialog = document.getElementById("mech-modal");
    if (!dialog) return;
    state.modalTrajIdx = idx;
    var tr = DATA.trajectories[idx] || DATA.trajectories[0];
    var zh = state.lang === "zh";

    var kicker = document.getElementById("mm-kicker");
    var title = document.getElementById("mm-title");
    var beforeTxt = document.getElementById("mm-before-txt");
    var afterTxt = document.getElementById("mm-after-txt");
    var docLink = document.getElementById("mm-doc-link");

    if (kicker) kicker.textContent = zh ? tr.mech.kicker.zh : tr.mech.kicker.en;
    if (title) title.textContent = zh ? tr.mech.title.zh : tr.mech.title.en;
    if (beforeTxt) beforeTxt.textContent = zh ? tr.mech.before.zh : tr.mech.before.en;
    if (afterTxt) afterTxt.textContent = zh ? tr.mech.after.zh : tr.mech.after.en;
    if (docLink) docLink.setAttribute("href", docsPrefix() + tr.docSlug);

    renderModalTimelineSvg(tr.mech, 0);
    if (typeof dialog.showModal === "function" && !dialog.open) {
      dialog.showModal();
    } else {
      dialog.setAttribute("open", "open");
    }
    animateModalTimeline(tr.mech);
  }

  function renderModalTimelineSvg(mech, wipe) {
    var box = document.getElementById("mm-svg-box");
    if (!box) return;
    var zh = state.lang === "zh";
    var ox = 98;
    var scale = 2.05;
    var clipW = Math.max(4, Math.round(520 * wipe));

    var drawRow = function (bars, y) {
      var s = "";
      for (var i = 0; i < bars.length; i++) {
        var b = bars[i];
        var bx = ox + b.x * scale;
        var bw = b.w * scale;
        var minInsideW = b.label.length * 6.5 + 12;
        var fitsInside = bw >= minInsideW;
        s +=
          '<rect x="' +
          bx +
          '" y="' +
          y +
          '" width="' +
          bw +
          '" height="28" rx="4" fill="' +
          barColor(b.kind) +
          '"/>' +
          '<text x="' +
          (fitsInside ? bx + bw / 2 : bx + bw + 7) +
          '" y="' +
          (y + 18) +
          '" text-anchor="' +
          (fitsInside ? "middle" : "start") +
          '" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600" fill="' +
          (fitsInside ? "#FFFFFF" : "#0A0F1A") +
          '">' +
          esc(b.label) +
          "</text>";
      }
      return s;
    };

    box.innerHTML =
      '<svg viewBox="0 0 620 104" role="img">' +
      "<defs>" +
      '<clipPath id="mm-wipe"><rect x="' +
      ox +
      '" y="0" width="' +
      clipW +
      '" height="104"/></clipPath>' +
      "</defs>" +
      '<text x="8" y="32" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#687387">' +
      (zh ? "基线耗时" : "BASELINE") +
      "</text>" +
      '<text x="8" y="78" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" fill="#0D9468">' +
      (zh ? "验证机制" : "VERIFIED") +
      "</text>" +
      '<rect x="' +
      ox +
      '" y="14" width="504" height="28" rx="4" fill="#EEF2F7"/>' +
      '<rect x="' +
      ox +
      '" y="60" width="504" height="28" rx="4" fill="#EEF2F7"/>' +
      '<g clip-path="url(#mm-wipe)">' +
      drawRow(mech.barsBefore, 14) +
      drawRow(mech.barsAfter, 60) +
      "</g>" +
      "</svg>";
  }

  function animateModalTimeline(mech) {
    cancelAnimationFrame(state.modalAnimId);
    var t0 = 0;
    var step = function (ts) {
      if (!t0) t0 = ts;
      var p = Math.min(1, (ts - t0) / 720);
      var eased = 1 - Math.pow(1 - p, 3);
      renderModalTimelineSvg(mech, eased);
      if (p < 1) {
        state.modalAnimId = requestAnimationFrame(step);
      }
    };
    state.modalAnimId = requestAnimationFrame(step);
  }

  /* ------------------------------------------------------------------ *
   * Event Delegation & Lifecycle
   * ------------------------------------------------------------------ */

  function bindEvents() {
    var langBtn = document.getElementById("lang-toggle");
    if (langBtn) {
      langBtn.addEventListener("click", function () {
        state.lang = state.lang === "zh" ? "en" : "zh";
        try {
          localStorage.setItem("forersi_lang", state.lang);
          var url = new URL(window.location.href);
          if (url.searchParams.has("lang")) {
            url.searchParams.set("lang", state.lang);
            window.history.replaceState(null, "", url.toString());
          }
        } catch (_) {
          /* ignore */
        }
        applyLanguage();
      });
    }

    document.addEventListener("click", function (ev) {
      var imBtn = ev.target.closest(".im-btn");
      if (imBtn) {
        state.installMgr = imBtn.getAttribute("data-im") || "uv";
        renderInstallCommand();
        return;
      }

      var qTab = ev.target.closest(".qsc-tab");
      if (qTab) {
        state.quickKey = qTab.getAttribute("data-q") || "cpu";
        renderQuickstart();
        return;
      }

      var scenTab = ev.target.closest(".wb-scen-tab");
      if (scenTab) {
        selectTrajectory(parseInt(scenTab.getAttribute("data-traj"), 10) || 0);
        return;
      }

      var vBtn = ev.target.closest("#wb-upper-tabs .wb-vbtn");
      if (vBtn) {
        state.upperView = vBtn.getAttribute("data-view") || "dag";
        renderWorkbench();
        return;
      }

      var lTab = ev.target.closest("#wb-lower-tabs .wb-itab");
      if (lTab) {
        state.lowerTab = lTab.getAttribute("data-lower") || "node";
        renderWorkbench();
        return;
      }

      var dagNode = ev.target.closest(".dag-node");
      if (dagNode) {
        state.selectedNodeId = dagNode.getAttribute("data-node");
        state.lowerTab = "node";
        renderWorkbench();
        return;
      }

      var pickRow = ev.target.closest("tr[data-pick]");
      if (pickRow) {
        state.selectedNodeId = pickRow.getAttribute("data-pick");
        state.lowerTab = "node";
        renderWorkbench();
        return;
      }

      var mechBtn = ev.target.closest(".ev-mech-btn");
      if (mechBtn) {
        openMechanismModal(parseInt(mechBtn.getAttribute("data-mech"), 10) || 0);
      }
    });

    var heroCopy = document.getElementById("hero-copy");
    if (heroCopy) {
      heroCopy.addEventListener("click", function () {
        var cmdEl = document.getElementById("hero-cmd");
        copyWithFeedback(cmdEl ? cmdEl.textContent : "", heroCopy);
      });
    }

    var qsCopy = document.getElementById("qs-copy");
    if (qsCopy) {
      qsCopy.addEventListener("click", function () {
        var codeEl = document.getElementById("qs-code");
        copyWithFeedback(codeEl ? codeEl.textContent : "", qsCopy);
      });
    }

    var bibCopy = document.getElementById("bib-copy");
    if (bibCopy) {
      bibCopy.addEventListener("click", function () {
        var bibEl = document.getElementById("bib-code");
        copyWithFeedback(bibEl ? bibEl.textContent : "", bibCopy);
      });
    }

    var playBtn = document.getElementById("wb-play");
    if (playBtn) {
      playBtn.addEventListener("click", function () {
        if (state.playing) {
          stopPlayback();
        } else {
          startPlayback(state.progress >= 0.995);
        }
      });
    }

    var scrub = document.getElementById("wb-scrub");
    if (scrub) {
      scrub.addEventListener("input", function () {
        stopPlayback();
        state.progress = Math.max(0.05, parseInt(scrub.value, 10) / 1000);
        renderWorkbenchFrame();
      });
    }

    var canvas = document.getElementById("wb-frontier-canvas");
    if (canvas) {
      canvas.addEventListener("click", function (ev) {
        var rect = canvas.getBoundingClientRect();
        var clickX = ev.clientX - rect.left;
        var padL = 82;
        var padR = 24;
        var plotW = Math.max(120, rect.width - padL - padR);
        var clickedT = (clickX - padL) / plotW;
        var tr = activeTraj();
        var closest = null;
        var bestDist = 999;
        for (var i = 0; i < tr.points.length; i++) {
          var d = Math.abs(tr.points[i].t - clickedT);
          if (d < bestDist) {
            bestDist = d;
            closest = tr.points[i];
          }
        }
        if (closest && bestDist < 0.12) {
          state.selectedNodeId = closest.nodeId;
          if (state.progress < closest.t) {
            stopPlayback();
            state.progress = Math.min(1, closest.t + 0.02);
          }
          state.lowerTab = "node";
          renderWorkbench();
        }
      });
    }

    var modal = document.getElementById("mech-modal");
    var closeBtn = document.getElementById("mm-close");
    var replayBtn = document.getElementById("mm-replay");
    if (closeBtn && modal) {
      closeBtn.addEventListener("click", function () {
        modal.close();
      });
    }
    if (modal) {
      modal.addEventListener("click", function (ev) {
        if (ev.target === modal) modal.close();
      });
    }
    if (replayBtn) {
      replayBtn.addEventListener("click", function () {
        var tr = DATA.trajectories[state.modalTrajIdx] || DATA.trajectories[0];
        animateModalTimeline(tr.mech);
      });
    }

    if (typeof ResizeObserver === "function" && canvas && canvas.parentElement) {
      var ro = new ResizeObserver(function () {
        renderFrontierCanvas(activeTraj());
      });
      ro.observe(canvas.parentElement);
    } else {
      window.addEventListener("resize", function () {
        renderFrontierCanvas(activeTraj());
      });
    }
  }

  /* Check button stability for .im-btn across EN/ZH ("source" vs "源码安装") */
  bindEvents();
  applyLanguage();
})();
