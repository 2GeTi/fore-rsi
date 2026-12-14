/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
 *
 * Interactive controller and 60fps native vector walkthrough player for the ForeRSI homepage.
 */

(function () {
  "use strict";

  const COPY = window.FORERSI_SITE_COPY;
  const WALK = window.FORERSI_WALKTHROUGH;
  const SCENARIOS = window.FORERSI_SCENARIOS;
  const CURVES = window.FORERSI_CURVES || {};
  const MECHS = window.FORERSI_MECHANISMS || [];

  const INSTALL_MAP = {
    uv: "uv tool install --python 3.13 forersi",
    pip: "pip install forersi",
    src: "uv tool install --python 3.13 -e .",
  };

  let lang = (function () {
    try {
      const q = (new URLSearchParams(window.location.search).get("lang") || "").toLowerCase();
      if (q === "zh" || q === "zh-cn") return "zh";
      if (q === "en") return "en";
      const saved = localStorage.getItem("forersi_lang");
      if (saved === "en" || saved === "zh") return saved;
    } catch (_) {}
    return (navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en";
  })();

  let installKey = "uv";
  let stageMode = "video"; // "video" (native vector live walkthrough) | "interactive"
  let scenarioIdx = 0;
  let upperTab = "dag"; // "dag" | "curve" | "team"
  let lowerTab = "overview"; // "overview" | "node" | "knowledge" | "cost"
  let selectedNodeId = SCENARIOS[0].defaultNode;
  let quickKey = "cpu";
  let activeTier = "1";
  let userInteracted = false;
  let archUserLocked = false;
  let roleUserLocked = false;
  let interactiveCurveProg = 1.0;
  let curveAnimId = 0;
  let modalIdx = 0;
  let modalAnimId = 0;

  /* Start at t=16.0s (Act 3: full synthesized 6-node DAG + metrics populated at Frame 0!) */
  const WT_DURATION = 28.0;
  let wtTime = 16.0;
  let wtPlaying = true;
  let wtLastTs = 0;

  function clamp01(v) {
    return v < 0 ? 0 : (v > 1 ? 1 : v);
  }

  function easeOut(v) {
    const x = clamp01(v);
    return 1 - Math.pow(1 - x, 3);
  }

  function esc(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function loc(val) {
    if (val && typeof val === "object" && (val.en !== undefined || val.zh !== undefined)) {
      return val[lang] !== undefined ? val[lang] : val.en;
    }
    return val;
  }

  const SIDEBAR_GROUP_ZH = {
    global: "全局",
    explorers: "探索池",
    checkers: "审查池",
    experimenters: "实验池",
    watchdogs: "巡检池",
    supervisors: "监督池",
  };

  const SIDEBAR_TAG_ZH = {
    review: "审查",
    "slot-0": "槽位-0",
    "slot-1": "槽位-1",
    "1 rev": "1 份报告",
    "2 rev": "2 份报告",
    "cpu-4t": "4 核 CPU",
  };

  function trSidebarGroup(name) {
    return lang === "zh" && SIDEBAR_GROUP_ZH[name] ? SIDEBAR_GROUP_ZH[name] : name;
  }

  function trSidebarTag(tag) {
    return lang === "zh" && SIDEBAR_TAG_ZH[tag] ? SIDEBAR_TAG_ZH[tag] : tag;
  }

  function copyToClipboard(text, btn) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(function () {
      btn.textContent = COPY[lang].copied;
      setTimeout(function () {
        btn.textContent = COPY[lang].copy;
      }, 1400);
    });
  }

  function highlightShell(raw) {
    return String(raw)
      .split("\n")
      .map(function (line) {
        if (/^\s*#/.test(line)) {
          return '<span class="sh-com">' + esc(line) + "</span>";
        }
        return esc(line)
          .replace(/^(\s*)(forersi|mkdir|kaggle|unzip)\b/, '$1<span class="sh-cmd">$2</span>')
          .replace(/(\s)(--?[a-zA-Z0-9_-]+)/g, '$1<span class="sh-flg">$2</span>')
          .replace(/(\s)((?:tasks|data)\/[^\s\\]+)/g, '$1<span class="sh-pth">$2</span>');
      })
      .join("\n");
  }

  function setTier(tier) {
    activeTier = String(tier);
    document.querySelectorAll(".layer-card").forEach(function (el) {
      el.classList.toggle("active", el.getAttribute("data-tier") === activeTier);
    });
    renderArchBlueprintSvg();
  }

  function svgDefs(ns) {
    const p = ns || "g";
    return (
      "<defs>" +
        '<pattern id="' + p + '-microGrid" width="16" height="16" patternUnits="userSpaceOnUse">' +
          '<path d="M 16 0 L 0 0 0 16" fill="none" stroke="#f2f4f8" stroke-width="1"/>' +
        "</pattern>" +
        '<linearGradient id="' + p + '-frontierWash" x1="0" y1="0" x2="0" y2="1">' +
          '<stop offset="0%" stop-color="#1668dc" stop-opacity="0.11"/>' +
          '<stop offset="100%" stop-color="#1668dc" stop-opacity="0.008"/>' +
        "</linearGradient>" +
      "</defs>"
    );
  }

  /* Interactive Vector Three-Layer RSI Blueprint */
  function renderArchBlueprintSvg() {
    const svg = document.getElementById("arch-blueprint-svg");
    if (!svg) return;
    const L = COPY[lang];

    function tierShell(id, y, h, headText, tagText, tagW) {
      const act = activeTier === id;
      const stroke = act ? "#090d16" : "#dfe3ec";
      const sw = act ? "1.5" : "1.1";
      const shY = act ? (y + 3) : (y + 1.6);
      const shOp = act ? "0.06" : "0.028";
      const dotFill = act ? "#1668dc" : "#94a3b8";
      const tagBg = act ? "#f0f6ff" : "#f5f6f9";
      const tagBd = act ? "#cfe0fc" : "#e4e7ee";
      const tagFg = act ? "#1668dc" : "#475569";
      const tagX = 544 - tagW;
      return (
        '<g class="bp-tier" data-tier="' + id + '" style="cursor:pointer">' +
          '<rect x="18" y="' + shY + '" width="544" height="' + h + '" rx="10" fill="#090d16" fill-opacity="' + shOp + '"/>' +
          '<rect x="18" y="' + y + '" width="544" height="' + h + '" rx="10" fill="#ffffff" stroke="' + stroke + '" stroke-width="' + sw + '"/>' +
          '<circle' + (act ? ' class="svg-dot-active"' : "") + ' cx="35" cy="' + (y + 21) + '" r="3.4" fill="' + dotFill + '"/>' +
          '<text x="47" y="' + (y + 25) + '" font-size="12.8" font-weight="700" fill="#090d16">' + esc(headText) + "</text>" +
          '<rect x="' + tagX + '" y="' + (y + 10) + '" width="' + tagW + '" height="21" rx="5" fill="' + tagBg + '" stroke="' + tagBd + '"/>' +
          '<text x="' + (tagX + tagW / 2) + '" y="' + (y + 24) + '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="' + tagFg + '">' + esc(tagText) + "</text>" +
          '<line x1="34" y1="' + (y + 40) + '" x2="546" y2="' + (y + 40) + '" stroke="#eef0f5" stroke-width="1"/>'
      );
    }

    function stepBox(x, y, w, h, label, active) {
      return (
        '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="6.5" fill="' + (active ? "#fafcff" : "#fafbfc") + '" stroke="' + (active ? "#cbd5e1" : "#e3e6ee") + '" stroke-width="1.1"/>' +
        '<text x="' + (x + w / 2) + '" y="' + (y + h / 2 + 4.2) + '" text-anchor="middle" font-size="11.6" font-weight="650" fill="#1e293b">' + esc(label) + "</text>"
      );
    }

    function hArrow(x1, x2, y) {
      return (
        '<line x1="' + x1 + '" y1="' + y + '" x2="' + (x2 - 2) + '" y2="' + y + '" stroke="#94a3b8" stroke-width="1.25"/>' +
        '<path d="M ' + (x2 - 5) + " " + (y - 2.8) + " L " + (x2 - 1) + " " + y + " L " + (x2 - 5) + " " + (y + 2.8) + '" fill="none" stroke="#94a3b8" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/>'
      );
    }

    function bridgeRow(yTop, yBot, downLabel, upLabel, activeBridge) {
      const ym = Math.round((yTop + yBot) / 2) + 3.5;
      const upStroke = activeBridge ? "#1668dc" : "#64748b";
      return (
        "<g>" +
          '<line x1="42" y1="' + (yTop + 4) + '" x2="42" y2="' + (yBot - 5) + '" stroke="#64748b" stroke-width="1.25"' + (activeBridge ? ' class="svg-loop-flow" stroke-dasharray="3 2.5"' : "") + "/>" +
          '<path d="M 39 ' + (yBot - 8) + " L 42 " + (yBot - 3.5) + " L 45 " + (yBot - 8) + '" fill="none" stroke="#64748b" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/>' +
          '<text x="54" y="' + ym + '" font-size="10.5" font-weight="550" fill="#475569">' + esc(downLabel) + "</text>" +
          '<line x1="538" y1="' + (yBot - 4) + '" x2="538" y2="' + (yTop + 5) + '" stroke="' + upStroke + '" stroke-width="1.3"' + (activeBridge ? ' class="svg-loop-flow" stroke-dasharray="3 2.5"' : "") + "/>" +
          '<path d="M 535 ' + (yTop + 8) + " L 538 " + (yTop + 3.5) + " L 541 " + (yTop + 8) + '" fill="none" stroke="#1668dc" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/>' +
          '<text x="526" y="' + ym + '" text-anchor="end" font-size="10.5" font-weight="600" fill="#1668dc">' + esc(upLabel) + "</text>" +
        "</g>"
      );
    }

    let out = svgDefs("bp");

    // Tier 1: Concrete Task Execution + Watchdog (Zero Crammed Micro-Pills)
    out +=
      tierShell("1", 12, 162, L.dL1Head, L.dL1Tag, 178) +
        stepBox(34, 62, 150, 38, L.dStep1, activeTier === "1") +
        hArrow(184, 206, 81) +
        stepBox(206, 62, 168, 38, L.dStep2, activeTier === "1") +
        hArrow(374, 396, 81) +
        stepBox(396, 62, 150, 38, L.dStep3, activeTier === "1") +
        '<rect x="34" y="118" width="512" height="36" rx="6.5" fill="#f7f8fb" stroke="#e5e8f0"/>' +
        '<text x="52" y="140.5" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" fill="#090d16">' + esc(L.dWdRole) + "</text>" +
        '<text x="132" y="140.5" font-size="11.5" font-weight="550" fill="#475569">' + esc(L.dWdDesc) + "</text>" +
      "</g>";

    // Bridge 1 <-> 2
    out += bridgeRow(174, 216, L.dArrow1Down, L.dArrow1Up, activeTier === "1" || activeTier === "2");

    // Tier 2: Workflow RSI Evolution
    out +=
      tierShell("2", 216, 98, L.dL2Head, L.dL2Tag, 168) +
        stepBox(34, 266, 238, 35, L.dL2Step1, activeTier === "2") +
        hArrow(272, 308, 283.5) +
        stepBox(308, 266, 238, 35, L.dL2Step2, activeTier === "2") +
      "</g>";

    // Bridge 2 <-> 3
    out += bridgeRow(314, 354, L.dArrow2Down, L.dArrow2Up, activeTier === "2" || activeTier === "3");

    // Tier 3: Core Infrastructure
    out +=
      tierShell("3", 354, 94, L.dL3Head, L.dL3Tag, 124) +
        stepBox(34, 402, 238, 34, L.dL3Step1, activeTier === "3") +
        hArrow(272, 308, 419) +
        stepBox(308, 402, 238, 34, L.dL3Step2, activeTier === "3") +
      "</g>";

    svg.innerHTML = out;
    svg.querySelectorAll(".bp-tier").forEach(function (el) {
      el.addEventListener("mouseenter", function () {
        archUserLocked = true;
        setTier(el.getAttribute("data-tier"));
      });
      el.addEventListener("click", function () {
        archUserLocked = true;
        setTier(el.getAttribute("data-tier"));
      });
    });
  }

  /* Visual-First Single-Agent Stall vs ForeRSI Parallel Team SVG Diagrams (Zero Micro-Print) */
  function renderCompareSvgs() {
    const L = COPY[lang];
    const badSvg = document.getElementById("cmp-svg-bad");
    const goodSvg = document.getElementById("cmp-svg-good");
    const zh = lang === "zh";

    if (badSvg) {
      badSvg.innerHTML =
        '<rect x="0" y="0" width="480" height="124" rx="8" fill="#fafafc"/>' +
        '<rect x="14" y="20" width="96" height="42" rx="6.5" fill="#ffffff" stroke="#cbd5e1"/>' +
        '<text x="62" y="45" text-anchor="middle" font-size="11.6" font-weight="650" fill="#1e293b">' + esc(L.csBad1) + "</text>" +

        '<line x1="110" y1="41" x2="128" y2="41" stroke="#94a3b8" stroke-width="1.3"/>' +
        '<path d="M124.5 38.2 L129 41 L124.5 43.8" fill="none" stroke="#94a3b8" stroke-width="1.3" stroke-linecap="round"/>' +

        '<rect x="130" y="20" width="102" height="42" rx="6.5" fill="#f8fafc" stroke="#cbd5e1"/>' +
        '<text x="181" y="45" text-anchor="middle" font-size="11.6" font-weight="600" fill="#475569">' + esc(L.csBad2) + "</text>" +

        '<line x1="232" y1="41" x2="250" y2="41" stroke="#94a3b8" stroke-width="1.3"/>' +
        '<path d="M246.5 38.2 L251 41 L246.5 43.8" fill="none" stroke="#94a3b8" stroke-width="1.3" stroke-linecap="round"/>' +

        '<rect x="252" y="20" width="108" height="42" rx="6.5" fill="#fff5f5" stroke="#fca5a5"/>' +
        '<text x="306" y="45" text-anchor="middle" font-size="11.6" font-weight="650" fill="#dc2626">' + esc(L.csBad3) + "</text>" +

        '<line x1="360" y1="41" x2="378" y2="41" stroke="#94a3b8" stroke-width="1.3"/>' +
        '<path d="M374.5 38.2 L379 41 L374.5 43.8" fill="none" stroke="#94a3b8" stroke-width="1.3" stroke-linecap="round"/>' +

        '<rect x="380" y="20" width="86" height="42" rx="6.5" fill="#fff8f1" stroke="#fdba74"/>' +
        '<text x="423" y="45" text-anchor="middle" font-size="11.4" font-weight="650" fill="#c2410c">' + esc(L.csBad4) + "</text>" +

        '<path d="M423 62 L423 94 Q423 102 415 102 L70 102 Q62 102 62 94 L62 66" fill="none" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="3.5 3"/>' +
        '<path class="svg-stall-flow" d="M423 62 L423 94 Q423 102 415 102 L70 102 Q62 102 62 94 L62 66" fill="none"/>' +
        '<path d="M59 69.5 L62 64.5 L65 69.5" fill="none" stroke="#64748b" stroke-width="1.35" stroke-linecap="round"/>' +
        '<rect x="114" y="90" width="252" height="23" rx="11.5" fill="#ffffff" stroke="#e2e8f0"/>' +
        '<text x="240" y="105.5" text-anchor="middle" font-size="11" font-weight="600" fill="#64748b">' + esc(L.csBadLoop) + "</text>";
    }

    if (goodSvg) {
      goodSvg.innerHTML =
        '<rect x="0" y="0" width="480" height="124" rx="8" fill="#f8fbff"/>' +
        '<path d="M84 62 C112 62, 114 24, 140 24 M84 62 L140 62 M84 62 C112 62, 114 100, 140 100" fill="none" stroke="#94a3b8" stroke-width="1.3"/>' +
        '<path class="svg-branch-flow" d="M84 62 C112 62, 114 24, 140 24 M84 62 C112 62, 114 100, 140 100" fill="none"/>' +
        '<path d="M294 24 C324 24, 326 62, 354 62 M294 100 C324 100, 326 62, 354 62" fill="none" stroke="#0d9468" stroke-width="1.55"/>' +
        '<path class="svg-merge-flow" d="M294 24 C324 24, 326 62, 354 62 M294 100 C324 100, 326 62, 354 62" fill="none"/>' +

        '<rect x="14" y="42" width="70" height="40" rx="6.5" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>' +
        '<text x="49" y="66" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.8" font-weight="700" fill="#090d16">' + esc(L.csGoodBase) + "</text>" +

        '<rect x="140" y="8" width="154" height="32" rx="6" fill="#ffffff" stroke="#93c5fd" stroke-width="1.25"/>' +
        '<text x="217" y="28" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="650" fill="#1668dc">' +
          (zh ? "#1 自适应步长 ✓" : "#1 Adaptive MTP ✓") +
        "</text>" +

        '<rect x="140" y="46" width="154" height="32" rx="6" fill="#fff5f5" stroke="#fca5a5" stroke-width="1.2" stroke-dasharray="3 2"/>' +
        '<text x="217" y="66" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="650" fill="#dc2626">' + esc(L.csGoodRej) + "</text>" +

        '<rect x="140" y="84" width="154" height="32" rx="6" fill="#ffffff" stroke="#93c5fd" stroke-width="1.25"/>' +
        '<text x="217" y="104" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="650" fill="#1668dc">' +
          (zh ? "#4 变宽超级图 ✓" : "#4 Supergraph ✓") +
        "</text>" +

        '<rect x="354" y="34" width="114" height="56" rx="7" fill="#ecfdf5" stroke="#10b981" stroke-width="1.5"/>' +
        '<text x="411" y="54" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">' + esc(L.csGoodMerge) + "</text>" +
        '<text x="411" y="77" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" font-weight="800" fill="#059669">+98.9%</text>';
    }
  }

  /* Inline Animated Layer-2 Workflow Evolution Pipeline SVG (Single Bold Label per Node) */
  function renderRsiStripSvg() {
    const svg = document.getElementById("rsi-strip-svg");
    if (!svg) return;
    const L = COPY[lang];
    const nodes = [
      { x: 10, w: 222, t: L.rscS0, bg: "#ffffff", bd: "#cbd5e1", fg: "#090d16" },
      { x: 274, w: 226, t: L.rscS1, bg: "#ffffff", bd: "#93c5fd", fg: "#1668dc" },
      { x: 542, w: 242, t: L.rscS2, bg: "#f0f6ff", bd: "#60a5fa", fg: "#1d4ed8" },
      { x: 826, w: 204, t: L.rscS3, bg: "#ecfdf5", bd: "#34d399", fg: "#059669" },
    ];
    let out = '<rect x="0" y="0" width="1040" height="58" rx="8" fill="#fafafc"/>';
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      out +=
        '<rect x="' + n.x + '" y="9" width="' + n.w + '" height="40" rx="7" fill="' + n.bg + '" stroke="' + n.bd + '" stroke-width="1.25"/>' +
        '<text x="' + (n.x + n.w / 2) + '" y="33.5" text-anchor="middle" font-size="12.6" font-weight="700" fill="' + n.fg + '">' + esc(n.t) + "</text>";
      if (i < nodes.length - 1) {
        const x1 = n.x + n.w;
        const x2 = nodes[i + 1].x;
        out +=
          '<line x1="' + x1 + '" y1="29" x2="' + (x2 - 2) + '" y2="29" stroke="#94a3b8" stroke-width="1.4"/>' +
          '<line class="svg-branch-flow" x1="' + x1 + '" y1="29" x2="' + (x2 - 2) + '" y2="29"/>' +
          '<path d="M' + (x2 - 6) + ' 25.8 L' + (x2 - 1) + ' 29 L' + (x2 - 6) + ' 32.2" fill="none" stroke="#1668dc" stroke-width="1.4" stroke-linecap="round"/>';
      }
    }
    svg.innerHTML = out;
  }

  /* Animated Multi-Lane Workflow Architecture SVGs Inside Category 1 & Category 2 Cards (Zero Micro-Print) */
  function renderWorkflowCategorySvgs() {
    const zh = lang === "zh";
    const taskSvg = document.getElementById("wf-task-svg");
    const rsiSvg = document.getElementById("wf-rsi-svg");

    function roleNode(role, x, y, w, h, label, accent) {
      const bd = accent === "emerald" ? "#6ee7b7" : (accent === "amber" ? "#fcd34d" : (accent === "violet" ? "#c4b5fd" : "#bfdbfe"));
      const bg = accent === "emerald" ? "#f0fdf4" : (accent === "amber" ? "#fffbeb" : (accent === "violet" ? "#f5f3ff" : "#ffffff"));
      return (
        '<g class="wf-svg-node" data-role="' + role + '">' +
          '<rect class="wfn-box" x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="6.5" fill="' + bg + '" stroke="' + bd + '" stroke-width="1.25"/>' +
          '<text x="' + (x + w / 2) + '" y="' + (y + h / 2 + 4.2) + '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" fill="#090d16">' + esc(label) + "</text>" +
        "</g>"
      );
    }

    if (taskSvg) {
      taskSvg.innerHTML =
        '<rect x="0" y="0" width="490" height="132" rx="8" fill="#fafafc"/>' +
        '<path d="M106 66 C122 66, 122 34, 138 34 M106 66 C122 66, 122 98, 138 98" fill="none" stroke="#94a3b8" stroke-width="1.3"/>' +
        '<path class="svg-branch-flow" d="M106 66 C122 66, 122 34, 138 34 M106 66 C122 66, 122 98, 138 98" fill="none"/>' +
        '<path d="M244 34 C260 34, 260 66, 274 66 M244 98 C260 98, 260 66, 274 66" fill="none" stroke="#94a3b8" stroke-width="1.3"/>' +
        '<path class="svg-branch-flow" d="M244 34 C260 34, 260 66, 274 66 M244 98 C260 98, 260 66, 274 66" fill="none"/>' +
        '<path d="M374 56 L394 34 M374 76 L394 98" fill="none" stroke="#0d9468" stroke-width="1.35"/>' +
        '<path class="svg-merge-flow" d="M374 56 L394 34 M374 76 L394 98" fill="none"/>' +

        roleNode("Coordinator", 10, 46, 96, 40, "Coordinator", "blue") +
        roleNode("Explorer", 138, 15, 106, 38, "Explorer ×N", "blue") +
        roleNode("Explorer", 138, 79, 106, 38, "Explorer ×N", "blue") +
        roleNode("Experimenter", 274, 46, 100, 40, "Experimenter", "amber") +
        roleNode("Checker", 394, 15, 86, 38, "Checker", "emerald") +
        roleNode("Watchdog", 394, 79, 86, 38, "Watchdog", "violet");
    }

    if (rsiSvg) {
      rsiSvg.innerHTML =
        '<rect x="0" y="0" width="490" height="132" rx="8" fill="#fafafc"/>' +
        '<line x1="106" y1="50" x2="136" y2="50" stroke="#94a3b8" stroke-width="1.35"/>' +
        '<line class="svg-branch-flow" x1="106" y1="50" x2="136" y2="50"/>' +
        '<line x1="256" y1="50" x2="284" y2="50" stroke="#94a3b8" stroke-width="1.35"/>' +
        '<line class="svg-branch-flow" x1="256" y1="50" x2="284" y2="50"/>' +
        '<line x1="374" y1="50" x2="398" y2="50" stroke="#0d9468" stroke-width="1.5"/>' +
        '<line class="svg-merge-flow" x1="374" y1="50" x2="398" y2="50"/>' +
        '<path class="svg-loop-flow" d="M439 70 L439 106 Q439 113 431 113 L197 113 Q189 113 189 106 L189 70" fill="none" stroke="#6366f1" stroke-width="1.25" stroke-dasharray="3 2.5"/>' +
        '<rect x="250" y="101" width="132" height="21" rx="10.5" fill="#ffffff" stroke="#e0e7ff"/>' +
        '<text x="316" y="115.2" text-anchor="middle" font-size="10.8" font-weight="650" fill="#4f46e5">' +
          (zh ? "在线热切换" : "live hot-switch") +
        "</text>" +

        roleNode("Coordinator", 10, 30, 96, 40, "Coordinator", "blue") +
        roleNode("Supervisor", 136, 30, 120, 40, "Supervisor", "violet") +
        roleNode("Checker", 284, 30, 90, 40, "Checker", "emerald") +
        '<g>' +
          '<rect x="398" y="30" width="82" height="40" rx="6.5" fill="#ecfdf5" stroke="#34d399" stroke-width="1.4"/>' +
          '<text x="439" y="54" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.2" font-weight="700" fill="#065f46">&lt;dir&gt;/</text>' +
        "</g>";
    }
  }

  /* Precision Vector Step-Frontier & Profiler-Grade Multi-Role Trace */
  function renderProgressCurveSvg(curveId, prog, selId, ns) {
    const p = ns || "curve";
    const C = CURVES[curveId] || CURVES.sglang;
    if (!C) return svgDefs(p);
    const zh = lang === "zh";
    const padL = 136;
    const padR = 44;
    const topY = 42;
    const botY = 186;
    const plotW = 1000 - padL - padR;
    const plotH = botY - topY;

    function xOf(t) {
      return Math.round((padL + clamp01(t) * plotW) * 10) / 10;
    }
    function yOf(val) {
      let norm = (val - C.yMin) / ((C.yMax - C.yMin) || 1);
      if (!C.higherBetter) norm = 1 - norm;
      norm = Math.max(0.07, Math.min(0.93, norm));
      return Math.round((botY - norm * plotH) * 10) / 10;
    }

    let out = svgDefs(p);

    // Header & Minimal Instrument Legend
    out +=
      '<text x="24" y="22" font-size="12" font-weight="650" fill="#090d16">' + esc(C.title[lang]) + "</text>" +
      '<g transform="translate(684, 12)" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#64748b">' +
        '<circle cx="0" cy="6" r="3.6" fill="#1668dc"/><text x="9" y="9.5">' + (zh ? "有效前沿" : "frontier") + "</text>" +
        '<rect x="86" y="2.2" width="7.6" height="7.6" rx="1.2" fill="#0d9468" transform="rotate(45 89.8 6)"/><text x="100" y="9.5">' + (zh ? "合流最优" : "merged") + "</text>" +
        '<text x="174" y="10" fill="#dc2626" font-weight="700">✕</text><text x="186" y="9.5">' + (zh ? "拦截 / 归档" : "gated / retired") + "</text>" +
      "</g>";

    // Micro-grid Plot Canvas
    out +=
      '<rect x="' + padL + '" y="' + topY + '" width="' + plotW + '" height="' + plotH + '" rx="4" fill="url(#' + p + '-microGrid)" stroke="#e6e9f0" stroke-width="1"/>';

    for (let g = 1; g < 3; g++) {
      const gy = (topY + (plotH * g) / 3).toFixed(1);
      out += '<line x1="' + padL + '" y1="' + gy + '" x2="' + (1000 - padR) + '" y2="' + gy + '" stroke="#ebeef4" stroke-width="1"/>';
    }

    const baseY = yOf(C.baseVal);
    out +=
      '<text x="' + (padL - 12) + '" y="' + (topY + 6) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#64748b">' + esc(C.yTop) + "</text>" +
      '<line x1="' + padL + '" y1="' + baseY + '" x2="' + (1000 - padR) + '" y2="' + baseY + '" stroke="#dc2626" stroke-opacity="0.58" stroke-width="1.15" stroke-dasharray="4 3"/>' +
      '<text x="' + (padL - 12) + '" y="' + (baseY + 3.5) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600" fill="#dc2626">' + esc(C.yBase) + "</text>";

    const valid = [];
    const gated = [];
    C.points.forEach(function (pt) {
      if (pt.t <= prog + 0.01) {
        if (pt.kind === "gated") gated.push(pt);
        else valid.push(pt);
      }
    });

    if (valid.length > 0) {
      const endX = xOf(Math.max(valid[valid.length - 1].t, Math.min(prog, 0.96)));
      let lineD = "";
      let areaD = "M " + xOf(valid[0].t) + " " + botY;
      valid.forEach(function (pt, idx) {
        const px = xOf(pt.t);
        const py = yOf(pt.val);
        if (idx === 0) {
          lineD += "M " + px + " " + py;
          areaD += " L " + px + " " + py;
        } else {
          const prevY = yOf(valid[idx - 1].val);
          lineD += " L " + px + " " + prevY + " L " + px + " " + py;
          areaD += " L " + px + " " + prevY + " L " + px + " " + py;
        }
      });
      const lastY = yOf(valid[valid.length - 1].val);
      lineD += " L " + endX + " " + lastY;
      areaD += " L " + endX + " " + lastY + " L " + endX + " " + botY + " Z";
      out += '<path d="' + areaD + '" fill="url(#' + p + '-frontierWash)"/>';
      out += '<path d="' + lineD + '" fill="none" stroke="#1668dc" stroke-width="2"/>';
    }

    // Gated / retired points
    gated.forEach(function (gp) {
      const gx = xOf(gp.t);
      const gy = Math.min(botY - 8, baseY + 15);
      const isSel = selId && gp.id === selId;
      out +=
        '<g class="g-node" data-nid="' + esc(gp.id) + '" style="cursor:pointer">' +
          (isSel ? '<circle cx="' + gx + '" cy="' + gy + '" r="9.5" fill="#dc2626" opacity="0.12"/>' : "") +
          '<path d="M ' + (gx - 4) + " " + (gy - 4) + " L " + (gx + 4) + " " + (gy + 4) + " M " + (gx + 4) + " " + (gy - 4) + " L " + (gx - 4) + " " + (gy + 4) + '" stroke="#dc2626" stroke-width="1.8" stroke-linecap="round"/>' +
          '<text x="' + gx + '" y="' + (gy + 14.5) + '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="#dc2626">' + esc(loc(gp.label)) + "</text>" +
        "</g>";
    });

    // Valid frontier markers with subtle vertical reference drop-lines
    valid.forEach(function (vp, idx) {
      const vx = xOf(vp.t);
      const vy = yOf(vp.val);
      const isWin = vp.kind === "win";
      const isSel = selId && vp.id === selId;
      const anchor = idx === valid.length - 1 ? "end" : (idx === 0 ? "start" : "middle");
      const tx = idx === valid.length - 1 ? vx + 10 : (idx === 0 ? vx - 2 : vx);
      out +=
        '<line x1="' + vx + '" y1="' + vy + '" x2="' + vx + '" y2="' + botY + '" stroke="#94a3b8" stroke-opacity="0.24" stroke-width="1" stroke-dasharray="2 2"/>' +
        '<g class="g-node" data-nid="' + esc(vp.id) + '" style="cursor:pointer">';
      if (isSel || isWin) {
        out += '<circle cx="' + vx + '" cy="' + vy + '" r="9.5" fill="' + (isWin ? "#0d9468" : "#1668dc") + '" opacity="0.15"/>';
      }
      if (isWin) {
        out += '<rect x="' + (vx - 4.6) + '" y="' + (vy - 4.6) + '" width="9.2" height="9.2" rx="1.4" fill="#0d9468" stroke="#ffffff" stroke-width="1.8" transform="rotate(45 ' + vx + " " + vy + ')"/>';
      } else {
        out += '<circle cx="' + vx + '" cy="' + vy + '" r="4.6" fill="' + (vp.kind === "base" ? "#090d16" : "#1668dc") + '" stroke="#ffffff" stroke-width="1.8"/>';
      }
      out +=
        '<text x="' + tx + '" y="' + Math.max(35, vy - 11) + '" text-anchor="' + anchor + '" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="' + (isWin ? "700" : "600") + '" fill="' + (isWin ? "#0b7a56" : (vp.kind === "base" ? "#334155" : "#1668dc")) + '">' +
          esc(loc(vp.label)) +
        "</text></g>";
    });

    // Profiler-grade Multi-Role Trace Barcode Lanes
    const lanePalette = ["#1668dc", "#0d9468", "#334155", "#64748b"];
    out += '<line x1="24" y1="206" x2="' + (1000 - padR) + '" y2="206" stroke="#eaedf3" stroke-width="1"/>';
    C.lanes.forEach(function (lane, lIdx) {
      const ly = 225 + lIdx * 24;
      const col = lanePalette[lIdx % lanePalette.length];
      out +=
        '<text x="' + (padL - 12) + '" y="' + (ly + 3.5) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" font-weight="500" fill="#64748b">' + esc(lane[0]) + "</text>" +
        '<rect x="' + padL + '" y="' + (ly - 4.5) + '" width="' + plotW + '" height="9" rx="2" fill="#f6f7fa" stroke="#eaedf3" stroke-width="0.8"/>';
      lane[2].forEach(function (seg) {
        const s0 = seg[0];
        const s1 = Math.min(seg[1], prog);
        if (s1 > s0) {
          const sx = xOf(s0);
          const ex = xOf(s1);
          const sw = Math.max(3, ex - sx);
          out += '<rect x="' + sx + '" y="' + (ly - 4) + '" width="' + sw + '" height="8" rx="1.6" fill="' + col + '" fill-opacity="0.14"/>';
          for (let tx = sx + 1; tx < ex - 1.5; tx += 4.6) {
            const tw = Math.min(2.6, ex - tx - 0.5);
            if (tw > 0.8) {
              out += '<rect x="' + tx.toFixed(1) + '" y="' + (ly - 3.2) + '" width="' + tw.toFixed(1) + '" height="6.4" rx="0.7" fill="' + col + '" fill-opacity="0.82"/>';
            }
          }
        }
      });
    });

    if (prog < 0.985) {
      const scanX = xOf(prog);
      out +=
        '<line x1="' + scanX + '" y1="' + topY + '" x2="' + scanX + '" y2="306" stroke="#1668dc" stroke-opacity="0.34" stroke-width="1.2" stroke-dasharray="3 2"/>' +
        '<circle cx="' + scanX + '" cy="' + topY + '" r="2.6" fill="#1668dc"/>';
    }

    return out;
  }

  function cubicEdgePath(x1, y1, x2, y2) {
    const endX = x2 - 2.2;
    if (Math.abs(y2 - y1) < 1.5) {
      return "M " + x1 + " " + y1 + " L " + endX + " " + y2;
    }
    const dx = Math.max(18, Math.round((endX - x1) * 0.52));
    return (
      "M " + x1 + " " + y1 +
      " C " + (x1 + dx) + " " + y1 + ", " + (endX - dx) + " " + y2 + ", " + endX + " " + y2
    );
  }

  function drawEdge(x1, y1, x2, y2, color, dashed, pulse) {
    const d = cubicEdgePath(x1, y1, x2, y2);
    const pulseOverlay = pulse && !dashed
      ? '<path class="svg-edge-pulse" d="' + d + '" fill="none" stroke="' + color + '" stroke-width="2.1" stroke-linecap="round"/>'
      : "";
    return (
      '<path d="' + d + '" fill="none" stroke="' + color + '" stroke-width="1.4"' +
      (dashed ? ' stroke-dasharray="3.5 3.5"' : "") + "/>" +
      pulseOverlay +
      '<circle cx="' + x1 + '" cy="' + y1 + '" r="2" fill="#ffffff" stroke="' + color + '" stroke-width="1.25"/>' +
      '<path d="M ' + (x2 - 5.2) + " " + (y2 - 3) + " L " + (x2 - 1) + " " + y2 + " L " + (x2 - 5.2) + " " + (y2 + 3) + '" fill="none" stroke="' + color + '" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/>'
    );
  }

  function drawAnimatedEdge(x1, y1, x2, y2, color, progress, dashed, pulse) {
    const p = easeOut(progress);
    if (p <= 0.01) return "";
    const d = cubicEdgePath(x1, y1, x2, y2);
    const dashAttr = dashed
      ? 'stroke-dasharray="3.5 3.5" opacity="' + p.toFixed(3) + '"'
      : 'pathLength="100" stroke-dasharray="100" stroke-dashoffset="' + ((1 - p) * 100).toFixed(2) + '"';
    const pulseOverlay = pulse && !dashed && p > 0.96
      ? '<path class="svg-edge-pulse" d="' + d + '" fill="none" stroke="' + color + '" stroke-width="2.1" stroke-linecap="round"/>'
      : "";
    const port = '<circle cx="' + x1 + '" cy="' + y1 + '" r="2" fill="#ffffff" stroke="' + color + '" stroke-width="1.25" opacity="' + p.toFixed(3) + '"/>';
    const arrow = p > 0.85
      ? '<path d="M ' + (x2 - 5.2) + " " + (y2 - 3) + " L " + (x2 - 1) + " " + y2 + " L " + (x2 - 5.2) + " " + (y2 + 3) + '" fill="none" stroke="' + color + '" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" opacity="' + clamp01((p - 0.85) / 0.15).toFixed(3) + '"/>'
      : "";
    return '<path d="' + d + '" fill="none" stroke="' + color + '" stroke-width="1.45" ' + dashAttr + "/>" + pulseOverlay + port + arrow;
  }

  /* 100% Vector Native Walkthrough Renderer */
  function renderWalkthroughFrame(t) {
    const W = WALK[lang];
    const L = COPY[lang];

    document.getElementById("wt-lbl-wp").textContent = W.wp;
    document.getElementById("wt-lbl-tm").textContent = W.term;
    document.getElementById("wt-utab-exp").textContent = W.tabExp;
    const wtCurveTab = document.getElementById("wt-utab-curve");
    if (wtCurveTab) wtCurveTab.textContent = W.tabCurve;
    document.getElementById("wt-utab-team").textContent = W.tabTeam;

    const isTerm = t < 5.7;
    document.getElementById("wt-nav-tm").className = "sb-nav" + (isTerm ? " active" : "");
    document.getElementById("wt-nav-wp").className = "sb-nav" + (!isTerm ? " active" : "");
    document.getElementById("wt-sb-state").textContent = t < 5.7 ? W.run1 : (t < 15.8 ? W.run2 : W.run3);

    const groups = [
      ["global", [["coordinator", true, "gpt-5.4"]]],
      ["explorers", [["explorer-1", true, t < 11.5 ? "#1" : "#4"], ["explorer-2", true, "#3"], ["explorer-3", t < 11.0, "#2"], ["explorer-4", t > 15.2, "#5"]]],
      ["checkers", [["checker-1", true, "review"]]],
      ["experimenters", [["experimenter-1", true, "slot-0"], ["experimenter-2", true, "slot-1"]]],
      ["watchdogs", [["watchdog-1", t > 10.0, t > 15.5 ? "2 rev" : "1 rev"]]],
    ];
    document.getElementById("wt-sb-tree").innerHTML = groups.map(function (g) {
      const rows = g[1].map(function (m) {
        const dot = m[1] ? '<span class="d-on">●</span>' : '<span class="d-off">◌</span>';
        return '<div class="sb-mem"><span>' + dot + esc(m[0]) + '</span><span class="m-tag">' + esc(trSidebarTag(m[2])) + "</span></div>";
      }).join("");
      return '<div class="sb-grp">▾ ' + esc(trSidebarGroup(g[0])) + "</div>" + rows;
    }).join("");

    const termLayer = document.getElementById("wt-layer-term");
    const wpLayer = document.getElementById("wt-layer-wp");
    const cross = easeOut((t - 5.4) / 0.55);
    termLayer.style.opacity = String(1 - cross);
    termLayer.style.pointerEvents = cross > 0.5 ? "none" : "auto";
    wpLayer.style.opacity = String(cross);
    wpLayer.style.pointerEvents = cross > 0.5 ? "auto" : "none";

    // Act 1: Live terminal typing
    if (cross < 1) {
      const chars = Math.floor(clamp01((t - 0.25) / 2.2) * W.cmd.length);
      document.getElementById("wt-typed-cmd").textContent = W.cmd.slice(0, chars);
      document.getElementById("wt-cursor").style.opacity = Math.floor(t * 2.6) % 2 === 0 ? "1" : "0.18";
      let logsHtml = "";
      [2.65, 3.4, 4.15].forEach(function (ts, idx) {
        const p = easeOut((t - ts) / 0.35);
        if (p > 0.01) {
          const cls = idx === 2 ? "wt-term-log hi" : "wt-term-log";
          logsHtml += '<div class="' + cls + '" style="opacity:' + p.toFixed(3) + ";transform:translateY(" + ((1 - p) * 6).toFixed(1) + 'px)">' + esc(W.logs[idx]) + "</div>";
        }
      });
      document.getElementById("wt-term-logs").innerHTML = logsHtml;
    }

    // Acts 2-4: Live Work Progress Vector View
    if (cross > 0.01) {
      const mh = t < 12.2 ? W.mhA : (t < 16.5 ? W.mhB : W.mhC);
      document.getElementById("wt-mh-l").innerHTML =
        '<span style="color:#15803d">' + esc(mh[0]) + "</span>" +
        '<span style="color:#2563eb">' + esc(mh[1]) + "</span>" +
        '<span style="color:#64748b">' + esc(mh[2]) + "</span>";
      document.getElementById("wt-mh-r").textContent = mh[3];

      const isTeam = t >= 23.8;
      const isCurve = t >= 20.2 && t < 23.8;
      document.getElementById("wt-utab-exp").className = "t-tab" + (!isTeam && !isCurve ? " active" : "");
      if (wtCurveTab) wtCurveTab.className = "t-tab" + (isCurve ? " active" : "");
      document.getElementById("wt-utab-team").className = "t-tab" + (isTeam ? " active" : "");

      const activeLowerIdx = isTeam ? 2 : 0;
      document.getElementById("wt-ltabs").innerHTML = W.dTabs.map(function (lb, idx) {
        return '<span class="t-tab' + (idx === activeLowerIdx ? " active" : "") + '">' + esc(lb) + "</span>";
      }).join("");

      const svg = document.getElementById("wt-svg");
      let out = svgDefs("wt");

      if (isCurve) {
        const cProg = clamp01(0.12 + ((t - 20.2) / 2.4) * 0.88);
        svg.innerHTML = renderProgressCurveSvg("sglang", cProg, "5", "wt");
        let rowsHtml = "";
        W.rows.forEach(function (r) {
          const isBest = r[0].indexOf("#5") === 0;
          rowsHtml +=
            '<tr class="' + (isBest ? "row-best" : "") + '">' +
              "<td>" + esc(r[0]) + "</td>" +
              '<td class="c-pos">' + esc(r[1]) + "</td>" +
              '<td class="' + (r[2].indexOf("+") !== -1 ? "c-pos" : "") + '">' + esc(r[2]) + "</td>" +
              '<td class="' + (r[3].indexOf("+") !== -1 ? "c-pos" : "") + '">' + esc(r[3]) + "</td>" +
              '<td class="' + (r[4].indexOf("+") !== -1 ? "c-pos" : "") + '">' + esc(r[4]) + "</td>" +
              '<td class="c-pos">' + esc(r[5]) + "</td>" +
            "</tr>";
        });
        const ths = W.cols.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("");
        document.getElementById("wt-detail-box").innerHTML =
          '<p class="detail-goal">' + esc(W.goal) + "</p>" +
          '<div class="table-wrap"><table class="tui-table"><thead><tr>' + ths + "</tr></thead><tbody>" + rowsHtml + "</tbody></table></div>";
      } else if (!isTeam) {
        const w1p = easeOut((t - 10.0) / 0.45);
        const w2p = easeOut((t - 15.6) / 0.45);
        if (w1p > 0.01) {
          out +=
            '<g opacity="' + w1p.toFixed(3) + '" transform="translate(0,' + ((1 - w1p) * -5).toFixed(1) + ')">' +
              '<rect x="18" y="9.5" width="214" height="24" rx="5" fill="#090d16" fill-opacity="0.028"/>' +
              '<rect x="18" y="8" width="214" height="24" rx="5" fill="#f7f8fb" stroke="#dfe3ec" stroke-width="1.05"/>' +
              '<text x="29" y="23.5" font-size="10.6" font-weight="600" fill="#334155">' + esc(W.wd1) + "</text>" +
            "</g>";
        }
        if (w2p > 0.01) {
          out += drawAnimatedEdge(232, 20, 272, 20, "#94a3b8", (t - 15.6) / 0.4, true);
          out +=
            '<g opacity="' + w2p.toFixed(3) + '" transform="translate(0,' + ((1 - w2p) * -5).toFixed(1) + ')">' +
              '<rect x="272" y="9.5" width="220" height="24" rx="5" fill="#090d16" fill-opacity="0.028"/>' +
              '<rect x="272" y="8" width="220" height="24" rx="5" fill="#f7f8fb" stroke="#dfe3ec" stroke-width="1.05"/>' +
              '<text x="283" y="23.5" font-size="10.6" font-weight="600" fill="#334155">' + esc(W.wd2) + "</text>" +
            "</g>";
        }

        const N = [
          { idx: 0, x: 18,  y: 132, w: 214, h: 76, kind: "base",    t0: 6.0  },
          { idx: 1, x: 272, y: 44,  w: 226, h: 76, kind: "mature",  t0: 8.2  },
          { idx: 2, x: 272, y: 134, w: 226, h: 76, kind: "retired", t0: 8.8  },
          { idx: 3, x: 272, y: 224, w: 226, h: 76, kind: "active",  t0: 9.4  },
          { idx: 4, x: 536, y: 44,  w: 226, h: 76, kind: "mature",  t0: 12.2 },
          { idx: 5, x: 794, y: 132, w: 210, h: 78, kind: "win",     t0: 16.2 },
        ];

        out += drawAnimatedEdge(232, 170, 272, 82,  "#64748b", (t - 7.8) / 0.45, false, false);
        out += drawAnimatedEdge(232, 170, 272, 172, "#94a3b8", (t - 8.4) / 0.45, true, false);
        out += drawAnimatedEdge(232, 170, 272, 262, "#1668dc", (t - 9.0) / 0.45, false, true);
        out += drawAnimatedEdge(498, 82,  536, 82,  "#64748b", (t - 11.8) / 0.45, false, false);
        out += drawAnimatedEdge(498, 82,  794, 156, "#0d9468", (t - 15.8) / 0.5, false, true);
        out += drawAnimatedEdge(762, 82,  794, 184, "#0d9468", (t - 15.9) / 0.5, false, true);

        N.forEach(function (n) {
          const p = easeOut((t - n.t0) / 0.5);
          if (p <= 0.01) return;
          const lines = W.nodes[n.idx];
          const isWin = n.kind === "win";
          const stroke = isWin ? "#0d9468" : (n.kind === "active" ? "#1668dc" : (n.kind === "mature" ? "#cbd5e1" : "#e2e6ef"));
          const bg = n.kind === "retired" ? "#fafbfc" : "#ffffff";
          const bBg = isWin ? "#edf9f4" : (n.kind === "mature" ? "#f4f6f9" : (n.kind === "active" ? "#eff6ff" : "#f5f6f9"));
          const bFg = isWin ? "#0b7a56" : (n.kind === "mature" ? "#0d9468" : (n.kind === "active" ? "#1668dc" : "#64748b"));
          const dotColor = isWin ? "#0d9468" : (n.kind === "mature" ? "#10b981" : (n.kind === "active" ? "#1668dc" : "#94a3b8"));
          const pulse = n.kind === "active" ? (0.32 + 0.38 * Math.sin(t * 5.2)).toFixed(2) : "0";
          const yOff = ((1 - p) * 8).toFixed(1);

          out += '<g opacity="' + p.toFixed(3) + '" transform="translate(' + n.x + "," + (n.y + Number(yOff)) + ')">';
          out += '<rect y="1.6" width="' + n.w + '" height="' + n.h + '" rx="7" fill="#090d16" fill-opacity="0.032"/>';
          if (isWin) {
            out += '<rect x="-2.5" y="-2.5" width="' + (n.w + 5) + '" height="' + (n.h + 5) + '" rx="9" fill="none" stroke="#0d9468" stroke-width="1.35" opacity="0.28"/>';
          }
          if (n.kind === "active") {
            out += '<rect x="-2" y="-2" width="' + (n.w + 4) + '" height="' + (n.h + 4) + '" rx="8.5" fill="none" stroke="#1668dc" stroke-width="1.25" opacity="' + pulse + '"/>';
          }
          out +=
            '<rect width="' + n.w + '" height="' + n.h + '" rx="7" fill="' + bg + '" stroke="' + stroke + '" stroke-width="' + (isWin ? "1.6" : "1.15") + '"/>' +
            '<circle cx="13" cy="17.5" r="2.6" fill="' + dotColor + '"/>' +
            '<text x="21" y="21.5" font-size="11.8" font-weight="650" fill="#090d16">' + esc(lines[0]) + "</text>" +
            '<text x="12" y="38.5" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.3" fill="#64748b">' + esc(lines[1]) + "</text>" +
            '<line x1="10" y1="' + (n.h - 27) + '" x2="' + (n.w - 10) + '" y2="' + (n.h - 27) + '" stroke="#f1f3f8" stroke-width="1"/>' +
            '<rect x="8" y="' + (n.h - 23) + '" width="' + (n.w - 16) + '" height="16.5" rx="4" fill="' + bBg + '"/>' +
            '<text x="13" y="' + (n.h - 11.5) + '" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.4" font-weight="650" fill="' + bFg + '">' + esc(lines[2]) + "</text>" +
          "</g>";
        });
        svg.innerHTML = out;

        let rowsHtml = "";
        W.rows.forEach(function (r) {
          const rp = easeOut((t - r[6]) / 0.45);
          if (rp <= 0.01) return;
          const isBest = r[0].indexOf("#5") === 0;
          rowsHtml +=
            '<tr class="' + (isBest ? "row-best" : "") + '" style="opacity:' + rp.toFixed(3) + '">' +
              "<td>" + esc(r[0]) + "</td>" +
              '<td class="c-pos">' + esc(r[1]) + "</td>" +
              '<td class="' + (r[2].indexOf("+") !== -1 ? "c-pos" : "") + '">' + esc(r[2]) + "</td>" +
              '<td class="' + (r[3].indexOf("+") !== -1 ? "c-pos" : "") + '">' + esc(r[3]) + "</td>" +
              '<td class="' + (r[4].indexOf("+") !== -1 ? "c-pos" : "") + '">' + esc(r[4]) + "</td>" +
              '<td class="c-pos">' + esc(r[5]) + "</td>" +
            "</tr>";
        });
        const ths = W.cols.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("");
        document.getElementById("wt-detail-box").innerHTML =
          '<p class="detail-goal">' + esc(W.goal) + "</p>" +
          '<div class="table-wrap"><table class="tui-table"><thead><tr>' + ths + "</tr></thead><tbody>" + rowsHtml + "</tbody></table></div>";
      } else {
        // Act 4: Vector Agent Team + Knowledge Base
        const tp = easeOut((t - 22.8) / 0.5);
        out +=
          '<g opacity="' + tp.toFixed(3) + '">' +
            '<text x="20" y="24" font-size="11.8" font-weight="650" fill="#64748b">' + esc(W.tCols[0]) + "</text>" +
            '<text x="348" y="24" font-size="11.8" font-weight="650" fill="#64748b">' + esc(W.tCols[1]) + "</text>" +
            '<text x="712" y="24" font-size="11.8" font-weight="650" fill="#64748b">' + esc(W.tCols[2]) + "</text>" +
          "</g>";

        const coords = [
          [20, 42, 294], [20, 126, 294], [20, 210, 294],
          [348, 42, 326], [348, 126, 326], [348, 210, 326],
          [712, 62, 286], [712, 162, 286],
        ];
        W.team.forEach(function (item, idx) {
          const cp = easeOut((t - (22.9 + idx * 0.08)) / 0.45);
          if (cp <= 0.01) return;
          const xyw = coords[idx];
          out +=
            '<g opacity="' + cp.toFixed(3) + '" transform="translate(' + xyw[0] + "," + (xyw[1] + (1 - cp) * 7) + ')">' +
              '<rect y="1.6" width="' + xyw[2] + '" height="66" rx="7" fill="#090d16" fill-opacity="0.032"/>' +
              '<rect width="' + xyw[2] + '" height="66" rx="7" fill="#ffffff" stroke="#dce0ea" stroke-width="1.15"/>' +
              '<circle cx="13" cy="18" r="2.6" fill="#1668dc"/>' +
              '<text x="21" y="22" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11.5" font-weight="650" fill="#090d16">' + esc(item[0]) + "</text>" +
              '<text x="' + (xyw[2] - 12) + '" y="22" text-anchor="end" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.2" fill="#64748b">' + esc(item[1]) + "</text>" +
              '<line x1="10" y1="31" x2="' + (xyw[2] - 10) + '" y2="31" stroke="#f1f3f8" stroke-width="1"/>' +
              '<text x="12" y="48" font-size="11.3" fill="#475569">' + esc(item[2]) + "</text>" +
            "</g>";
        });
        out += drawAnimatedEdge(314, 75, 348, 75, "#94a3b8", (t - 23.2) / 0.4, false);
        out += drawAnimatedEdge(674, 75, 712, 95, "#1668dc", (t - 23.3) / 0.4, false);
        out += drawAnimatedEdge(674, 159, 712, 195, "#0d9468", (t - 23.4) / 0.4, false);
        svg.innerHTML = out;

        let kHtml = '<div class="kb-list">';
        W.kb.forEach(function (entry, idx) {
          const kp = easeOut((t - (23.0 + idx * 0.3)) / 0.45);
          if (kp > 0.01) {
            kHtml +=
              '<div class="kb-card" style="opacity:' + kp.toFixed(3) + ";transform:translateY(" + ((1 - kp) * 6).toFixed(1) + 'px)">' +
                '<div class="kb-path">knowledge_base/' + esc(entry[0]) + "</div>" +
                '<div class="kb-text">' + esc(entry[1]) + "</div>" +
              "</div>";
          }
        });
        kHtml += "</div>";
        document.getElementById("wt-detail-box").innerHTML = kHtml;
      }
    }

    // Update scrub progress bar & active chapter highlight
    const pct = clamp01(t / WT_DURATION) * 100;
    const fillEl = document.getElementById("wt-progress-fill");
    const trackEl = document.getElementById("wt-progress-track");
    if (fillEl) fillEl.style.width = pct.toFixed(2) + "%";
    if (trackEl) trackEl.setAttribute("aria-valuenow", t.toFixed(1));

    const activeChap = t < 5.8 ? 0 : (t < 15.8 ? 1 : (t < 23.8 ? 2 : 3));
    document.querySelectorAll("#video-chapters .v-chap").forEach(function (b, idx) {
      b.classList.toggle("active", idx === activeChap);
    });
    const toggleBtn = document.getElementById("video-toggle");
    if (toggleBtn) toggleBtn.textContent = wtPlaying ? L.vPause : L.vPlay;
  }

  // Expose deterministic seek hook for testing and chapter jumps
  window.setWalkthroughTime = function (sec, pause) {
    wtTime = ((Number(sec) || 0) % WT_DURATION + WT_DURATION) % WT_DURATION;
    if (pause === true) wtPlaying = false;
    else if (pause === false) wtPlaying = true;
    wtLastTs = 0;
    renderWalkthroughFrame(wtTime);
  };

  function tickWalkthrough(ts) {
    if (stageMode === "video" && wtPlaying) {
      if (wtLastTs > 0) {
        const dt = Math.min(0.1, (ts - wtLastTs) / 1000);
        wtTime = (wtTime + dt) % WT_DURATION;
      }
      wtLastTs = ts;
      renderWalkthroughFrame(wtTime);
    } else {
      wtLastTs = 0;
    }
    window.requestAnimationFrame(tickWalkthrough);
  }

  function syncStaticCopy() {
    const L = COPY[lang];
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    if (L.pageTitle) document.title = L.pageTitle;
    document.getElementById("lang-toggle").textContent = lang === "zh" ? "English" : "简体中文";

    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      const k = el.getAttribute("data-i18n");
      if (L[k] !== undefined) el.textContent = L[k];
    });

    const heroTitleEl = document.getElementById("hero-title");
    if (heroTitleEl && L.heroTitleHtml) {
      heroTitleEl.innerHTML = L.heroTitleHtml;
    }

    const linkPairs = [
      ["link-tr-inf", L.urls.infTask],
      ["link-tr-cpu", L.urls.cpuTask],
      ["cta-cpu-link", L.urls.tasks],
      ["cta-docs-link", L.urls.docsIndex],
      ["nav-docs", L.urls.docsIndex],
      ["foot-docs", L.urls.docsIndex],
      ["hero-guide-link", L.urls.guide],
      ["link-guide", L.urls.guide],
      ["foot-guide", L.urls.guide],
      ["link-cli", L.urls.cli],
      ["foot-cli", L.urls.cli],
      ["link-wf", L.urls.wf],
      ["foot-wf", L.urls.wf],
      ["link-tasks", L.urls.tasks],
      ["foot-tasks", L.urls.tasks],
      ["foot-contrib", L.urls.contrib],
    ];
    linkPairs.forEach(function (pair) {
      const el = document.getElementById(pair[0]);
      if (el) el.href = pair[1];
    });

    renderScenarioTabs();
    syncStageMode();
    renderWalkthroughFrame(wtTime);
    renderWorkbench();
    renderCompareSvgs();
    renderRsiStripSvg();
    renderArchBlueprintSvg();
    renderWorkflowCategorySvgs();
    renderQuickstart();
  }

  function syncStageMode() {
    const L = COPY[lang];
    const vidStage = document.getElementById("video-stage");
    const tuiStage = document.getElementById("tui-interactive");
    const hintEl = document.getElementById("wb-hint-text");
    const toggleBtn = document.getElementById("video-toggle");

    if (stageMode === "video") {
      vidStage.hidden = false;
      tuiStage.hidden = true;
      hintEl.textContent = L.vidHint;
      if (toggleBtn) toggleBtn.textContent = wtPlaying ? L.vPause : L.vPlay;
    } else {
      vidStage.hidden = true;
      tuiStage.hidden = false;
      hintEl.textContent = L.wbHint;
    }
  }

  function renderScenarioTabs() {
    const L = COPY[lang];
    const wrap = document.getElementById("scenario-tabs");
    const vidBtn =
      '<button type="button" class="sc-tab' + (stageMode === "video" ? " active" : "") + '" data-mode="video">' +
        esc(L.vidTab) +
      "</button>";
    const scBtns = SCENARIOS.map(function (sc, idx) {
      const isAct = stageMode === "interactive" && idx === scenarioIdx;
      return (
        '<button type="button" class="sc-tab' + (isAct ? " active" : "") + '" data-sidx="' + idx + '">' +
          esc(sc.tab[lang]) +
        "</button>"
      );
    }).join("");
    wrap.innerHTML = vidBtn + scBtns;

    wrap.querySelectorAll(".sc-tab").forEach(function (btn) {
      btn.addEventListener("click", function () {
        userInteracted = true;
        if (btn.getAttribute("data-mode") === "video") {
          stageMode = "video";
          wtPlaying = true;
          renderScenarioTabs();
          syncStageMode();
          renderWalkthroughFrame(wtTime);
          return;
        }
        stageMode = "interactive";
        scenarioIdx = Number(btn.getAttribute("data-sidx"));
        selectedNodeId = SCENARIOS[scenarioIdx].defaultNode;
        upperTab = "dag";
        lowerTab = "overview";
        renderScenarioTabs();
        syncStageMode();
        renderWorkbench();
      });
    });
  }

  function renderDag(sc) {
    const L = COPY[lang];
    const yShift = sc.id !== "rsi" ? 18 : 0;
    const map = {};
    sc.nodes.forEach(function (n) { map[n.id] = n; });

    let topWatchdogs = "";
    if (sc.id !== "rsi") {
      topWatchdogs =
        "<g>" +
          '<rect x="18" y="9.5" width="210" height="24" rx="5" fill="#090d16" fill-opacity="0.028"/>' +
          '<rect x="18" y="8" width="210" height="24" rx="5" fill="#f7f8fb" stroke="#dfe3ec" stroke-width="1.05"/>' +
          '<text x="29" y="23.5" font-size="10.6" font-weight="600" fill="#334155">' + esc(L.wd1) + "</text>" +
        "</g>" +
        drawEdge(228, 20, 266, 20, "#94a3b8", true) +
        "<g>" +
          '<rect x="266" y="9.5" width="212" height="24" rx="5" fill="#090d16" fill-opacity="0.028"/>' +
          '<rect x="266" y="8" width="212" height="24" rx="5" fill="#f7f8fb" stroke="#dfe3ec" stroke-width="1.05"/>' +
          '<text x="277" y="23.5" font-size="10.6" font-weight="600" fill="#334155">' + esc(L.wd2) + "</text>" +
        "</g>";
    }

    let edges = "";
    sc.nodes.forEach(function (n) {
      const isSynthesis = (n.parents || []).length > 1;
      (n.parents || []).forEach(function (pid, idx) {
        const p = map[pid];
        if (!p) return;
        const x1 = p.x + p.w;
        const y1 = p.y + yShift + Math.round(p.h / 2);
        const x2 = n.x;
        const y2 = isSynthesis
          ? n.y + yShift + Math.round(n.h * (idx === 0 ? 0.36 : 0.68))
          : n.y + yShift + Math.round(n.h / 2);
        const color =
          isSynthesis ? "#0d9468" :
          n.kind === "mature" ? "#64748b" :
          n.kind === "active" ? "#1668dc" :
          n.kind === "rejected" ? "#dc2626" : "#94a3b8";
        edges += drawEdge(x1, y1, x2, y2, color, n.kind === "retired" || n.kind === "rejected", isSynthesis || n.kind === "active");
      });
    });

    let nodes = "";
    sc.nodes.forEach(function (n) {
      const sel = n.id === selectedNodeId;
      const isWin = n.id === sc.defaultNode && n.kind === "mature";
      const ny = n.y + yShift;
      const stroke =
        sel ? "#1668dc" :
        isWin ? "#0d9468" :
        n.kind === "active" ? "#1668dc" :
        n.kind === "rejected" ? "#f87171" :
        n.kind === "mature" ? "#cbd5e1" : "#e2e6ef";
      const bg =
        n.kind === "retired" ? "#fafbfc" :
        n.kind === "rejected" ? "#fffcfc" : "#ffffff";
      const badgeBg =
        isWin ? "#edf9f4" :
        n.kind === "mature" ? "#f4f6f9" :
        n.kind === "active" ? "#eff6ff" :
        n.kind === "rejected" ? "#fef2f2" : "#f5f6f9";
      const metricFg =
        isWin ? "#0b7a56" :
        n.kind === "mature" ? "#0d9468" :
        n.kind === "active" ? "#1668dc" :
        n.kind === "rejected" ? "#dc2626" : "#64748b";
      const dotColor =
        isWin ? "#0d9468" :
        n.kind === "mature" ? "#10b981" :
        n.kind === "active" ? "#1668dc" :
        n.kind === "rejected" ? "#dc2626" : "#94a3b8";
      const lines = n.card[lang];

      nodes +=
        '<g class="g-node" data-nid="' + esc(n.id) + '" transform="translate(' + n.x + "," + ny + ')">' +
          '<rect y="1.6" width="' + n.w + '" height="' + n.h + '" rx="7" fill="#090d16" fill-opacity="0.032"/>' +
          (sel ? '<rect x="-2.5" y="-2.5" width="' + (n.w + 5) + '" height="' + (n.h + 5) + '" rx="9" fill="none" stroke="#1668dc" stroke-width="1.35" stroke-opacity="0.32"/>' : "") +
          '<rect class="n-box" width="' + n.w + '" height="' + n.h + '" rx="7" fill="' + bg + '" stroke="' + stroke + '" stroke-width="' + (sel || isWin ? "1.6" : "1.15") + '"' + (n.kind === "rejected" ? ' stroke-dasharray="3.5 2.5"' : "") + "/>" +
          '<circle cx="13" cy="17" r="2.6" fill="' + dotColor + '"/>' +
          '<text x="21" y="21" font-size="11.8" font-weight="650" fill="#090d16">' + esc(lines[0]) + "</text>" +
          '<text x="12" y="38" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.3" fill="#64748b">' + esc(lines[1]) + "</text>" +
          '<line x1="10" y1="' + (n.h - 27) + '" x2="' + (n.w - 10) + '" y2="' + (n.h - 27) + '" stroke="#f1f3f8" stroke-width="1"/>' +
          '<rect x="8" y="' + (n.h - 23) + '" width="' + (n.w - 16) + '" height="16.5" rx="4" fill="' + badgeBg + '"/>' +
          '<text x="13" y="' + (n.h - 11.5) + '" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.4" font-weight="650" fill="' + metricFg + '">' + esc(lines[2]) + "</text>" +
        "</g>";
    });

    return svgDefs("tui") + topWatchdogs + edges + nodes;
  }

  function mapLightTeamDot(hex) {
    if (hex === "#1f6f43") return "#0d9468";
    if (hex === "#1d5fa3") return "#1668dc";
    return "#64748b";
  }

  function renderTeam(sc) {
    const T = sc.team;
    const cols = T.cols[lang];
    let svg =
      svgDefs("tui") +
      '<text x="20" y="24" font-size="11.6" font-weight="650" fill="#64748b">' + esc(cols[0]) + "</text>" +
      '<text x="348" y="24" font-size="11.6" font-weight="650" fill="#64748b">' + esc(cols[1]) + "</text>" +
      '<text x="706" y="24" font-size="11.6" font-weight="650" fill="#64748b">' + esc(cols[2]) + "</text>";

    function colCards(list, x, w, y0, step) {
      list.forEach(function (item, idx) {
        const y = y0 + idx * step;
        const dot = mapLightTeamDot(item[3]);
        svg +=
          '<g transform="translate(' + x + "," + y + ')">' +
            '<rect y="1.6" width="' + w + '" height="64" rx="7" fill="#090d16" fill-opacity="0.032"/>' +
            '<rect width="' + w + '" height="64" rx="7" fill="#ffffff" stroke="#dce0ea" stroke-width="1.15"/>' +
            '<circle cx="13" cy="17.5" r="2.6" fill="' + dot + '"/>' +
            '<text x="21" y="21.5" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11.5" font-weight="650" fill="#090d16">' + esc(item[0]) + "</text>" +
            '<text x="' + (w - 12) + '" y="21.5" text-anchor="end" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.2" fill="#64748b">' + esc(item[1]) + "</text>" +
            '<line x1="10" y1="30.5" x2="' + (w - 10) + '" y2="30.5" stroke="#f1f3f8" stroke-width="1"/>' +
            '<text x="12" y="46.5" font-size="11.3" fill="#475569">' + esc(item[2][lang]) + "</text>" +
          "</g>";
      });
    }

    colCards(T.c0, 20, 290, 42, 82);
    colCards(T.c1, 348, 316, 42, 82);
    colCards(T.c2, 706, 274, 58, 94);

    svg += drawEdge(310, 74, 348, 74, "#94a3b8", false);
    svg += drawEdge(664, 74, 706, 90, "#1668dc", false);
    if (T.c1.length > 1 && T.c2.length > 1) {
      svg += drawEdge(664, 156, 706, 184, "#0d9468", false);
    }
    return svg;
  }

  function renderDetailPane(sc) {
    const detail = document.getElementById("tui-detail");
    const nodeObj = sc.nodes.find(function (n) { return n.id === selectedNodeId; }) || sc.nodes[0];

    document.getElementById("tab-node-label").textContent =
      lang === "zh" ? "节点 #" + nodeObj.id + " 详情" : "Node #" + nodeObj.id + " details";

    document.querySelectorAll("#lower-tabbar .t-tab").forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-lower") === lowerTab);
    });

    if (lowerTab === "overview") {
      const ths = sc.overviewCols[lang].map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("");
      const trs = sc.overviewRows[lang].map(function (r) {
        const best = r[r.length - 1] === true;
        const cells = r.slice(0, -1).map(function (v) {
          const s = String(v);
          let cls = "";
          if (s.indexOf("+") !== -1 || s === "PASS" || s === "通过" || s === "VALID" || s === "有效" || (s.indexOf("(-") !== -1 && sc.id === "kaggle")) cls = "c-pos";
          else if (s.indexOf("Reject") !== -1 || s.indexOf("驳回") !== -1 || s.indexOf("leak") !== -1 || s.indexOf("泄漏") !== -1 || s === "Blocked" || s === "已拦截") cls = "c-rej";
          else if (s.indexOf("Not adopted") !== -1 || s.indexOf("未采纳") !== -1 || s.indexOf("Skip") !== -1 || s.indexOf("未跑") !== -1) cls = "c-muted";
          return '<td class="' + cls + '">' + esc(s) + "</td>";
        }).join("");
        return '<tr class="' + (best ? "row-best" : "") + '">' + cells + "</tr>";
      }).join("");
      detail.innerHTML =
        '<p class="detail-goal">' + esc(sc.goal[lang]) + "</p>" +
        '<div class="table-wrap"><table class="tui-table"><thead><tr>' + ths + "</tr></thead><tbody>" + trs + "</tbody></table></div>";
      return;
    }

    if (lowerTab === "node") {
      const lis = nodeObj.notes[lang].map(function (x) { return "<li>" + esc(x) + "</li>"; }).join("");
      const diffLines = nodeObj.diff.map(function (d) {
        const cls = d[0] === "a" ? "df-a" : (d[0] === "d" ? "df-d" : "df-h");
        return '<span class="' + cls + '">' + esc(d[1]) + "</span>";
      }).join("");
      detail.innerHTML =
        '<div class="node-split">' +
          '<div class="node-notes">' +
            "<h4>" + esc(nodeObj.title[lang]) + "</h4>" +
            "<ul>" + lis + "</ul>" +
          "</div>" +
          '<div class="node-diff">' +
            '<div class="node-diff-head"><span>' + esc(nodeObj.file) + "</span><span>" + (lang === "zh" ? "代码差异 / 记录" : "diff / record") + "</span></div>" +
            "<pre><code>" + diffLines + "</code></pre>" +
          "</div>" +
        "</div>";
      return;
    }

    if (lowerTab === "knowledge") {
      detail.innerHTML =
        '<div class="kb-list">' +
          sc.knowledge[lang].map(function (k) {
            return (
              '<div class="kb-card">' +
                '<div class="kb-path">knowledge_base/' + esc(k[0]) + "</div>" +
                '<div class="kb-text">' + esc(k[1]) + "</div>" +
              "</div>"
            );
          }).join("") +
        "</div>";
      return;
    }

    const kpiHtml = sc.cost.kpis[lang].map(function (kv) {
      return "<div><span>" + esc(kv[0]) + "</span><strong>" + esc(kv[1]) + "</strong></div>";
    }).join("");
    const cols = lang === "zh"
      ? ["角色", "调用次数", "总 Token", "估算成本"]
      : ["Role", "Calls", "Total tokens", "Estimated cost"];
    const ths = cols.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("");
    const trs = sc.cost.rows.map(function (r) {
      return "<tr>" + r.map(function (v) { return "<td>" + esc(v) + "</td>"; }).join("") + "</tr>";
    }).join("");
    detail.innerHTML =
      '<div class="cost-kpis">' + kpiHtml + "</div>" +
      '<div class="table-wrap"><table class="tui-table"><thead><tr>' + ths + "</tr></thead><tbody>" + trs + "</tbody></table></div>";
  }

  function renderWorkbench() {
    const sc = SCENARIOS[scenarioIdx];
    document.getElementById("sb-session").textContent = sc.session;
    document.getElementById("sb-state").textContent = sc.state[lang];

    document.getElementById("sb-tree").innerHTML = sc.sidebar.map(function (g) {
      const rows = g[1].map(function (m) {
        const dot = m[1] ? '<span class="d-on">●</span>' : '<span class="d-off">◌</span>';
        return '<div class="sb-mem"><span>' + dot + esc(m[0]) + '</span><span class="m-tag">' + esc(trSidebarTag(m[2])) + "</span></div>";
      }).join("");
      return '<div class="sb-grp">▾ ' + esc(trSidebarGroup(g[0])) + "</div>" + rows;
    }).join("");

    const cColors = ["#15803d", "#1d4ed8", "#64748b"];
    document.getElementById("mh-counts").innerHTML = sc.counts[lang].map(function (c, i) {
      return '<span style="color:' + cColors[i % cColors.length] + '">' + esc(c) + "</span>";
    }).join("");
    document.getElementById("mh-summary").textContent = loc(sc.summary);

    document.querySelectorAll("#upper-tabbar .t-tab").forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-upper") === upperTab);
    });

    const svg = document.getElementById("tui-svg");
    svg.innerHTML =
      upperTab === "dag"
        ? renderDag(sc)
        : upperTab === "curve"
          ? renderProgressCurveSvg(sc.id, interactiveCurveProg, selectedNodeId, "tui")
          : renderTeam(sc);
    svg.querySelectorAll(".g-node").forEach(function (el) {
      el.addEventListener("click", function () {
        userInteracted = true;
        selectedNodeId = el.getAttribute("data-nid");
        lowerTab = "node";
        renderWorkbench();
      });
    });

    renderDetailPane(sc);
  }

  function animateInteractiveCurve() {
    window.cancelAnimationFrame(curveAnimId);
    let t0 = 0;
    interactiveCurveProg = 0.08;
    function step(ts) {
      if (!t0) t0 = ts;
      const p = clamp01((ts - t0) / 720);
      interactiveCurveProg = 0.08 + 0.92 * easeOut(p);
      if (upperTab === "curve") {
        const sc = SCENARIOS[scenarioIdx];
        const svg = document.getElementById("tui-svg");
        if (svg) {
          svg.innerHTML = renderProgressCurveSvg(sc.id, interactiveCurveProg, selectedNodeId, "tui");
          svg.querySelectorAll(".g-node").forEach(function (el) {
            el.addEventListener("click", function () {
              userInteracted = true;
              selectedNodeId = el.getAttribute("data-nid");
              lowerTab = "node";
              interactiveCurveProg = 1.0;
              renderWorkbench();
            });
          });
        }
      }
      if (p < 1 && upperTab === "curve") {
        curveAnimId = window.requestAnimationFrame(step);
      }
    }
    curveAnimId = window.requestAnimationFrame(step);
  }

  function renderQuickstart(animate) {
    const snip = COPY[lang].snippets[quickKey];
    document.querySelectorAll("#qs-tabs .q-tab").forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-q") === quickKey);
    });
    document.getElementById("qs-summary").textContent = snip.summary;
    const codeEl = document.getElementById("qs-code");
    codeEl.innerHTML = highlightShell(snip.code) + '<span class="qs-cursor" aria-hidden="true"></span>';
    if (animate && codeEl.parentElement) {
      const pre = codeEl.parentElement;
      pre.classList.remove("qs-anim");
      void pre.offsetWidth;
      pre.classList.add("qs-anim");
    }
  }

  /* Event Bindings */
  document.getElementById("lang-toggle").addEventListener("click", function () {
    lang = lang === "zh" ? "en" : "zh";
    try {
      localStorage.setItem("forersi_lang", lang);
      const u = new URL(window.location.href);
      if (u.searchParams.has("lang")) {
        u.searchParams.set("lang", lang);
        window.history.replaceState(null, "", u.toString());
      }
    } catch (_) {}
    syncStaticCopy();
  });

  document.querySelectorAll(".im-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      installKey = btn.getAttribute("data-im");
      document.querySelectorAll(".im-btn").forEach(function (b) {
        b.classList.toggle("active", b === btn);
      });
      document.getElementById("hero-cmd").textContent = INSTALL_MAP[installKey];
    });
  });

  document.getElementById("hero-copy").addEventListener("click", function (e) {
    copyToClipboard(INSTALL_MAP[installKey], e.currentTarget);
  });

  document.querySelectorAll("#upper-tabbar .t-tab").forEach(function (btn) {
    btn.addEventListener("click", function () {
      userInteracted = true;
      upperTab = btn.getAttribute("data-upper");
      if (upperTab === "curve") {
        renderWorkbench();
        animateInteractiveCurve();
      } else {
        interactiveCurveProg = 1.0;
        renderWorkbench();
      }
    });
  });

  document.querySelectorAll("#lower-tabbar .t-tab").forEach(function (btn) {
    btn.addEventListener("click", function () {
      userInteracted = true;
      lowerTab = btn.getAttribute("data-lower");
      renderDetailPane(SCENARIOS[scenarioIdx]);
    });
  });

  document.querySelectorAll(".layer-card").forEach(function (el) {
    el.addEventListener("mouseenter", function () {
      archUserLocked = true;
      setTier(el.getAttribute("data-tier"));
    });
    el.addEventListener("click", function () {
      archUserLocked = true;
      setTier(el.getAttribute("data-tier"));
    });
  });

  document.querySelectorAll("#qs-tabs .q-tab").forEach(function (btn) {
    btn.addEventListener("click", function () {
      quickKey = btn.getAttribute("data-q");
      renderQuickstart(true);
    });
  });

  document.getElementById("qs-copy").addEventListener("click", function (e) {
    copyToClipboard(COPY[lang].snippets[quickKey].code, e.currentTarget);
  });

  const bibCopyBtn = document.getElementById("bib-copy");
  if (bibCopyBtn) {
    bibCopyBtn.addEventListener("click", function (e) {
      const bibEl = document.getElementById("bib-code");
      if (bibEl) copyToClipboard(bibEl.textContent, e.currentTarget);
    });
  }

  // Clickable upper tabs inside live walkthrough
  [["wt-utab-exp", 16.4], ["wt-utab-curve", 22.8], ["wt-utab-team", 24.0]].forEach(function (pair) {
    const el = document.getElementById(pair[0]);
    if (el) {
      el.style.cursor = "pointer";
      el.addEventListener("click", function () {
        wtTime = pair[1];
        wtLastTs = 0;
        renderWalkthroughFrame(wtTime);
      });
    }
  });

  function jumpToScenarioById(scId) {
    const idx = SCENARIOS.findIndex(function (s) { return s.id === scId; });
    if (idx < 0) return;
    userInteracted = true;
    stageMode = "interactive";
    scenarioIdx = idx;
    selectedNodeId = SCENARIOS[idx].defaultNode;
    upperTab = "dag";
    lowerTab = "overview";
    renderScenarioTabs();
    syncStageMode();
    renderWorkbench();
    const wb = document.getElementById("workbench");
    if (wb) wb.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  const jumpRsiBtn = document.getElementById("jump-rsi-wb");
  if (jumpRsiBtn) {
    jumpRsiBtn.addEventListener("click", function () {
      jumpToScenarioById("rsi");
    });
  }

  const jumpQuantumBtn = document.getElementById("jump-quantum-wb");
  if (jumpQuantumBtn) {
    jumpQuantumBtn.addEventListener("click", function (ev) {
      ev.preventDefault();
      jumpToScenarioById("quantum");
    });
  }

  // Animated Before/After Engineering Mechanism Dialog
  function mechBarColor(kind) {
    return kind === "useful" ? "#059669" : (kind === "gated" ? "#dc2626" : "#d97706");
  }

  function renderModalTimeline(m, wipe) {
    const box = document.getElementById("mm-svg-box");
    if (!box || !m) return;
    const zh = lang === "zh";
    const ox = 98;
    const scale = 2.02;
    const clipW = Math.max(4, Math.round(520 * wipe));

    function drawBars(list, y) {
      return list.map(function (b) {
        const bx = ox + b.x * scale;
        const bw = b.w * scale;
        const label = String(loc(b.label) || "");
        const estW = Array.from(label).reduce(function (acc, ch) {
          return acc + (ch.charCodeAt(0) > 127 ? 10.6 : 5.8);
        }, 12);
        const fits = bw >= estW;
        return (
          '<rect x="' + bx + '" y="' + y + '" width="' + bw + '" height="28" rx="4.5" fill="' + mechBarColor(b.kind) + '"/>' +
          '<text x="' + (fits ? bx + bw / 2 : bx + bw + 8) + '" y="' + (y + 18) + '" text-anchor="' + (fits ? "middle" : "start") + '" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="' + (fits ? "#ffffff" : "#0f172a") + '">' +
            esc(label) +
          "</text>"
        );
      }).join("");
    }

    const lastAfter = m.barsAfter[m.barsAfter.length - 1];
    const afterEndX = ox + (lastAfter ? (lastAfter.x + lastAfter.w) * scale : 0);
    const afterTagText = loc(m.afterTag);
    const callout = afterTagText && wipe > 0.72
      ? '<g opacity="' + clamp01((wipe - 0.72) / 0.28).toFixed(2) + '">' +
          '<line x1="' + (afterEndX + 6) + '" y1="57" x2="' + (afterEndX + 6) + '" y2="89" stroke="#0d9468" stroke-width="1.5"/>' +
          '<text x="' + (afterEndX + 14) + '" y="77.5" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="700" fill="#0b7a56">' + esc(afterTagText) + "</text>" +
        "</g>"
      : "";

    box.innerHTML =
      '<svg viewBox="0 0 620 104" role="img">' +
        '<defs><clipPath id="mm-wipe"><rect x="' + ox + '" y="0" width="' + clipW + '" height="104"/></clipPath></defs>' +
        '<text x="8" y="31" font-family="JetBrains Mono, monospace" font-size="10.6" font-weight="600" fill="#64748b">' + (zh ? "优化前" : "BEFORE") + "</text>" +
        '<text x="8" y="77" font-family="JetBrains Mono, monospace" font-size="10.6" font-weight="700" fill="#0d9468">' + (zh ? "优化后" : "AFTER") + "</text>" +
        '<rect x="' + ox + '" y="13" width="504" height="28" rx="4.5" fill="#f4f5f8" stroke="#e4e7ee"/>' +
        '<rect x="' + ox + '" y="59" width="504" height="28" rx="4.5" fill="#f4f5f8" stroke="#e4e7ee"/>' +
        '<g clip-path="url(#mm-wipe)">' + drawBars(m.barsBefore, 13) + drawBars(m.barsAfter, 59) + "</g>" +
        callout +
      "</svg>";
  }

  function animateModal(m) {
    window.cancelAnimationFrame(modalAnimId);
    let t0 = 0;
    function step(ts) {
      if (!t0) t0 = ts;
      const p = clamp01((ts - t0) / 700);
      renderModalTimeline(m, easeOut(p));
      if (p < 1) modalAnimId = window.requestAnimationFrame(step);
    }
    modalAnimId = window.requestAnimationFrame(step);
  }

  function openMechanismModal(idx) {
    const dlg = document.getElementById("mech-modal");
    const m = MECHS[idx] || MECHS[0];
    if (!dlg || !m) return;
    modalIdx = idx;
    document.getElementById("mm-kicker").textContent = m.kicker[lang];
    document.getElementById("mm-title").textContent = m.title[lang];
    document.getElementById("mm-before").textContent = m.before[lang];
    document.getElementById("mm-after").textContent = m.after[lang];
    const docLink = document.getElementById("mm-doc-link");
    if (docLink && COPY[lang].urls[m.docKey]) {
      docLink.href = COPY[lang].urls[m.docKey];
    }
    renderModalTimeline(m, 0);
    if (typeof dlg.showModal === "function" && !dlg.open) dlg.showModal();
    else dlg.setAttribute("open", "open");
    animateModal(m);
  }

  document.querySelectorAll("[data-mech]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      openMechanismModal(Number(btn.getAttribute("data-mech")) || 0);
    });
  });

  const mmDialog = document.getElementById("mech-modal");
  const mmClose = document.getElementById("mm-close");
  const mmReplay = document.getElementById("mm-replay");
  if (mmClose && mmDialog) {
    mmClose.addEventListener("click", function () { mmDialog.close(); });
  }
  if (mmDialog) {
    mmDialog.addEventListener("click", function (ev) {
      if (ev.target === mmDialog) mmDialog.close();
    });
  }
  if (mmReplay) {
    mmReplay.addEventListener("click", function () {
      animateModal(MECHS[modalIdx] || MECHS[0]);
    });
  }

  document.getElementById("workbench").addEventListener("pointerdown", function () {
    userInteracted = true;
  });

  // Native Vector Walkthrough Chapter & Scrub Controls
  (function () {
    const toggleBtn = document.getElementById("video-toggle");
    const trackEl = document.getElementById("wt-progress-track");
    const chaps = Array.prototype.slice.call(document.querySelectorAll("#video-chapters .v-chap"));

    chaps.forEach(function (btn) {
      btn.addEventListener("click", function () {
        wtTime = Number(btn.getAttribute("data-vtime")) || 0;
        wtPlaying = true;
        wtLastTs = 0;
        renderWalkthroughFrame(wtTime);
      });
    });

    if (toggleBtn) {
      toggleBtn.addEventListener("click", function () {
        wtPlaying = !wtPlaying;
        wtLastTs = 0;
        renderWalkthroughFrame(wtTime);
      });
    }

    if (trackEl) {
      trackEl.addEventListener("click", function (ev) {
        const rect = trackEl.getBoundingClientRect();
        if (rect.width > 0) {
          wtTime = clamp01((ev.clientX - rect.left) / rect.width) * WT_DURATION;
          wtLastTs = 0;
          renderWalkthroughFrame(wtTime);
        }
      });
    }
  })();

  const AUTO_STATES = [
    { upper: "dag", lower: "overview" },
    { upper: "dag", lower: "node" },
    { upper: "team", lower: "knowledge" },
  ];
  let autoStep = 0;
  setInterval(function () {
    if (userInteracted || stageMode !== "interactive") return;
    autoStep = (autoStep + 1) % AUTO_STATES.length;
    upperTab = AUTO_STATES[autoStep].upper;
    lowerTab = AUTO_STATES[autoStep].lower;
    renderWorkbench();
  }, 6500);

  syncStaticCopy();
  window.requestAnimationFrame(tickWalkthrough);

  /* Page-Wide Living Motion Controllers (Scroll Cascades, Metric Count-Up, 3-Layer Auto-Tour & Role Wave) */
  (function initLivingPageMotion() {
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    // 1. Role Pipeline Cross-Highlight (Hovering any role chip or bento card highlights both)
    const ROLE_ORDER = ["Coordinator", "Explorer", "Checker", "Experimenter", "Watchdog", "Supervisor"];
    let roleStepIdx = 0;
    let rolesInView = false;

    function highlightRole(roleName) {
      document.querySelectorAll("[data-role]").forEach(function (el) {
        el.classList.toggle("role-hi", Boolean(roleName) && el.getAttribute("data-role") === roleName);
      });
    }

    document.addEventListener("mouseover", function (ev) {
      const el = ev.target && ev.target.closest ? ev.target.closest("[data-role]") : null;
      if (el) {
        roleUserLocked = true;
        highlightRole(el.getAttribute("data-role"));
      }
    });
    document.addEventListener("mouseout", function (ev) {
      const el = ev.target && ev.target.closest ? ev.target.closest("[data-role]") : null;
      if (!el) return;
      const rel = ev.relatedTarget && ev.relatedTarget.closest ? ev.relatedTarget.closest("[data-role]") : null;
      if (rel === el) return;
      roleUserLocked = false;
      if (!reduced && rolesInView) {
        highlightRole(ROLE_ORDER[roleStepIdx % ROLE_ORDER.length]);
      } else {
        highlightRole("");
      }
    });

    if (reduced || !("IntersectionObserver" in window)) return;

    // 2. Below-the-Fold Section & Card Scroll Entrance
    const revealEls = document.querySelectorAll(
      "#results .section-intro, .compare-grid, .rsi-strip-card, #how-it-works .section-intro, .arch-layout, .standards-bento, #roles-workflows .section-intro, .wf-category-grid, .roles-bento, .cli-strip-card, .qs-layout, .launch-surface"
    );
    const vh = window.innerHeight || 900;
    const revealObs = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.remove("reveal-pending");
            revealObs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -32px 0px" }
    );
    revealEls.forEach(function (el) {
      el.classList.add("reveal-target");
      const rect = el.getBoundingClientRect();
      if (rect.top > vh * 0.96) {
        el.classList.add("reveal-pending");
        revealObs.observe(el);
      }
    });

    // 3. Empirical Trajectory Bar Cascade & Tabular Metric Count-Up
    function animateStatCount(el) {
      const target = parseFloat(el.getAttribute("data-count-to"));
      if (!target || isNaN(target)) return;
      const prefix = el.getAttribute("data-prefix") || "";
      const suffix = el.getAttribute("data-suffix") || "";
      let t0 = 0;
      function frame(ts) {
        if (!t0) t0 = ts;
        const p = clamp01((ts - t0) / 860);
        const cur = (target * easeOut(p)).toFixed(1);
        el.textContent = prefix + cur + suffix;
        if (p < 1) window.requestAnimationFrame(frame);
      }
      window.requestAnimationFrame(frame);
    }

    const trajCards = document.querySelectorAll(".traj-card");
    const trajObs = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("bars-in");
            const statEl = entry.target.querySelector("[data-count-to]");
            if (statEl) animateStatCount(statEl);
            trajObs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.22 }
    );
    trajCards.forEach(function (card) {
      const rect = card.getBoundingClientRect();
      if (rect.top > vh * 0.92) {
        card.classList.add("bars-armed");
        trajObs.observe(card);
      } else {
        card.classList.add("bars-in");
      }
    });

    // 4. Auto-Cycling 3-Layer RSI Tour (Pauses Immediately on User Hover/Interaction)
    const archLayout = document.querySelector(".arch-layout");
    let archInView = false;
    if (archLayout) {
      archLayout.addEventListener("mouseenter", function () {
        archUserLocked = true;
        archLayout.classList.remove("auto-touring");
      });
      archLayout.addEventListener("mouseleave", function () {
        archUserLocked = false;
        if (archInView) archLayout.classList.add("auto-touring");
      });
      const archObs = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            archInView = entry.isIntersecting;
            archLayout.classList.toggle("auto-touring", archInView && !archUserLocked);
          });
        },
        { threshold: 0.25 }
      );
      archObs.observe(archLayout);

      setInterval(function () {
        if (!archInView || archUserLocked) return;
        const nextTier = activeTier === "1" ? "2" : (activeTier === "2" ? "3" : "1");
        archLayout.classList.remove("auto-touring");
        setTier(nextTier);
        void archLayout.offsetWidth;
        archLayout.classList.add("auto-touring");
      }, 5400);
    }

    // 5. Calm Sequential Role Coordination Wave When #roles-workflows Is in View
    const rolesSection = document.getElementById("roles-workflows");
    if (rolesSection) {
      const rolesObs = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            rolesInView = entry.isIntersecting;
            if (!rolesInView && !roleUserLocked) highlightRole("");
            else if (rolesInView && !roleUserLocked) highlightRole(ROLE_ORDER[roleStepIdx % ROLE_ORDER.length]);
          });
        },
        { threshold: 0.18 }
      );
      rolesObs.observe(rolesSection);

      setInterval(function () {
        if (!rolesInView || roleUserLocked) return;
        roleStepIdx = (roleStepIdx + 1) % ROLE_ORDER.length;
        highlightRole(ROLE_ORDER[roleStepIdx]);
      }, 3400);
    }
  })();
})();
