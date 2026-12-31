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

  const INSTALL_MAP = {
    uv: "uv tool install --python 3.13 forersi",
    pip: "pip install forersi",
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
  let stageMode = "video"; // "video" (auto-playing native vector walkthrough) | "interactive" (live DAG inspector)
  let scenarioIdx = 0;
  let interactiveView = "wp"; // "wp" | "term"
  let upperTab = "dag"; // "dag" | "curve" | "team"
  let lowerTab = "overview"; // "overview" | "node" | "knowledge" | "cost"
  let selectedNodeId = SCENARIOS[0].defaultNode;
  let quickKey = "cpu";
  let interactiveCurveProg = 1.0;
  let curveAnimId = 0;

  /* Native 28-second walkthrough playback state (first paint shows active branches; honors reduced motion) */
  const prefersReducedMotion = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const narrowMq = window.matchMedia ? window.matchMedia("(max-width: 639px)") : null;
  function isNarrowViewport() {
    return narrowMq ? narrowMq.matches : window.innerWidth <= 639;
  }
  function setSvgViewBox(svgEl, w, h) {
    if (!svgEl) return;
    svgEl.setAttribute("viewBox", "0 0 " + w + " " + h);
  }
  function cleanColLabel(label) {
    return String(label || "").replace(/\s*[↑↓]\s*$/, "");
  }
  function buildTableCell(val, colLabel, cls) {
    const text = String(val);
    const isEmpty = text.trim() === "—" || text.trim() === "-";
    const classes = (cls ? cls + " " : "") + (isEmpty ? "is-empty" : "");
    return '<td class="' + classes.trim() + '" data-label="' + esc(cleanColLabel(colLabel)) + '">' + esc(text) + "</td>";
  }
  const WT_DURATION = 28.0;
  const WT_TERM_SWAP = 5.675;
  let wtTime = prefersReducedMotion ? 16.5 : 8.4;
  let wtPlaying = !prefersReducedMotion;
  let wtLastTs = 0;
  let wtRafId = 0;
  let wbInView = true;
  let wtDownNid = null;
  let lastWtSbHtml = "";
  let lastWtTermLogsHtml = "";
  let lastWtMhHtml = "";
  let lastWtLtabsHtml = "";
  let lastWtSvgHtml = "";
  let lastWtDetailHtml = "";
  const copyTimers = new WeakMap();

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

  function nodeAriaLabel(lines) {
    return (lines || []).filter(Boolean).join(" ");
  }

  const SIDEBAR_GROUP_ZH = {
    global: "全局",
    explorers: "探索池",
    checkers: "审查池",
    experimenters: "实验池",
    watchdogs: "巡检池",
    knowledge: "知识池",
    supervisors: "监督池",
  };

  const SIDEBAR_TAG_ZH = {
    review: "审查",
    "slot-0": "槽位-0",
    "slot-1": "槽位-1",
    "1 rev": "1 份报告",
    "2 rev": "2 份报告",
    "4 rev": "4 份报告",
    "2 art": "2 篇",
    "3 art": "3 篇",
    "4 art": "4 篇",
    "cpu-4t": "4 核 CPU",
  };

  function trSidebarGroup(name) {
    return lang === "zh" && SIDEBAR_GROUP_ZH[name] ? SIDEBAR_GROUP_ZH[name] : name;
  }

  function trSidebarTag(tag) {
    return lang === "zh" && SIDEBAR_TAG_ZH[tag] ? SIDEBAR_TAG_ZH[tag] : tag;
  }

  function copyToClipboard(text, btn) {
    if (!navigator.clipboard || !navigator.clipboard.writeText) return;
    navigator.clipboard.writeText(text).then(function () {
      const prevTimer = copyTimers.get(btn);
      if (prevTimer) window.clearTimeout(prevTimer);
      btn.textContent = COPY[lang].copied;
      copyTimers.set(btn, window.setTimeout(function () {
        copyTimers.delete(btn);
        btn.textContent = COPY[lang].copy;
      }, 1400));
    }).catch(function () {});
  }

  function highlightShell(raw) {
    return String(raw)
      .split("\n")
      .map(function (line) {
        if (/^\s*#/.test(line)) {
          return '<span class="sh-com">' + esc(line) + "</span>";
        }
        return esc(line)
          .replace(/^(\s*)(forersi)\b/, '$1<span class="sh-cmd">$2</span>')
          .replace(/(\s)(--?[a-zA-Z0-9_-]+)/g, '$1<span class="sh-flg">$2</span>')
          .replace(
            /(\s)((?:tasks|data|\/path)\/[^\s\\]+|house-prices-cpu(?:_zh)?)\b/g,
            '$1<span class="sh-pth">$2</span>'
          );
      })
      .join("\n");
  }

  function setLayerState(el, active, opacity) {
    if (!el) return;
    el.hidden = !active;
    el.inert = !active;
    el.setAttribute("aria-hidden", active ? "false" : "true");
    el.style.visibility = active ? "visible" : "hidden";
    el.style.opacity = active ? opacity.toFixed(3) : "0";
    el.style.pointerEvents = active ? "auto" : "none";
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

  /* Precision Vector Step-Frontier & Profiler-Grade Multi-Role Trace */
  function renderNarrowProgressCurveSvg(curveId, prog, selId, ns) {
    const p = ns || "curve";
    const C = CURVES[curveId] || CURVES.sglang;
    if (!C) return { svg: svgDefs(p), w: 326, h: 332 };
    const zh = lang === "zh";
    const W = 326;
    const padL = 48;
    const padR = 12;
    const topY = 58;
    const botY = 170;
    const plotW = W - padL - padR;
    const plotH = botY - topY;

    function xOf(t) {
      return Math.round((padL + clamp01(t) * plotW) * 10) / 10;
    }
    function yOf(val) {
      let norm = (val - C.yMin) / ((C.yMax - C.yMin) || 1);
      if (!C.higherBetter) norm = 1 - norm;
      norm = Math.max(0.08, Math.min(0.93, norm));
      return Math.round((botY - norm * plotH) * 10) / 10;
    }

    let out = svgDefs(p);
    out +=
      '<text x="10" y="17" font-size="11.5" font-weight="650" fill="#090d16">' + esc(C.title[lang]) + "</text>" +
      '<g transform="translate(10, 25)" font-family="JetBrains Mono, monospace" font-size="9.4" fill="#64748b">' +
        '<circle cx="4" cy="5.5" r="3" fill="#1668dc"/><text x="11" y="8.5">' + (zh ? "有效前沿" : "frontier") + "</text>" +
        '<rect x="' + (zh ? 72 : 76) + '" y="2.5" width="6.2" height="6.2" rx="1" fill="#0d9468" transform="rotate(45 ' + (zh ? 75.1 : 79.1) + ' 5.6)"/><text x="' + (zh ? 84 : 88) + '" y="8.5">' + (zh ? "合流最优" : "merged") + "</text>" +
        '<text x="' + (zh ? 148 : 146) + '" y="9" fill="#dc2626" font-weight="700">✕</text><text x="' + (zh ? 159 : 157) + '" y="8.5">' + (zh ? "拦截 / 归档" : "gated") + "</text>" +
      "</g>";

    out += '<rect x="' + padL + '" y="' + topY + '" width="' + plotW + '" height="' + plotH + '" rx="4" fill="url(#' + p + '-microGrid)" stroke="#e6e9f0" stroke-width="1"/>';
    for (let g = 1; g < 3; g++) {
      const gy = (topY + (plotH * g) / 3).toFixed(1);
      out += '<line x1="' + padL + '" y1="' + gy + '" x2="' + (W - padR) + '" y2="' + gy + '" stroke="#ebeef4" stroke-width="1"/>';
    }

    const baseY = yOf(C.baseVal);
    const shortTop = String(C.yTop).replace(/\s*tok\/s$/i, "");
    const shortBase = String(C.yBase).replace(/^#0\s+/, "");
    out +=
      '<text x="' + (padL - 5) + '" y="' + (topY + 7) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.2" fill="#64748b">' + esc(shortTop) + "</text>" +
      '<line x1="' + padL + '" y1="' + baseY + '" x2="' + (W - padR) + '" y2="' + baseY + '" stroke="#dc2626" stroke-opacity="0.55" stroke-width="1.1" stroke-dasharray="3.5 2.5"/>' +
      '<text x="' + (padL - 5) + '" y="' + (baseY + 3.5) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.2" font-weight="600" fill="#dc2626">' + esc(shortBase) + "</text>";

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

    gated.forEach(function (gp) {
      const gx = xOf(gp.t);
      const gy = Math.min(botY - 8, baseY + 12);
      out +=
        '<g class="g-node" data-nid="' + esc(gp.id) + '" tabindex="0" role="button" aria-label="' + esc(loc(gp.label)) + '" style="cursor:pointer">' +
          '<path d="M ' + (gx - 3.5) + " " + (gy - 3.5) + " L " + (gx + 3.5) + " " + (gy + 3.5) + " M " + (gx + 3.5) + " " + (gy - 3.5) + " L " + (gx - 3.5) + " " + (gy + 3.5) + '" stroke="#dc2626" stroke-width="1.6" stroke-linecap="round"/>' +
          '<text x="' + gx + '" y="' + (gy + 12.5) + '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.2" font-weight="600" fill="#dc2626" paint-order="stroke" stroke="#ffffff" stroke-width="3" stroke-linejoin="round">#' + esc(gp.id) + " ✕</text>" +
        "</g>";
    });

    valid.forEach(function (vp, idx) {
      const vx = xOf(vp.t);
      const vy = yOf(vp.val);
      const isWin = vp.kind === "win";
      const isSel = selId && vp.id === selId;
      const isPenultimate = idx === valid.length - 2 && valid.length >= 3;
      const anchor = isWin || isPenultimate ? "end" : (idx === 0 ? "start" : "middle");
      const tx = isWin
        ? (W - padR)
        : (isPenultimate ? (vx - 7) : (idx === 0 ? Math.max(padL + 2, vx - 2) : vx));
      const ty = isWin
        ? Math.min(topY - 5, vy - 10)
        : (isPenultimate ? Math.max(topY + 11, vy - 6) : Math.max(topY + 11, vy - 9));
      const fullLbl = String(loc(vp.label));
      const shortLbl = isWin ? fullLbl.replace(/\s+/g, " ") : ("#" + vp.id);
      out += '<g class="g-node" data-nid="' + esc(vp.id) + '" tabindex="0" role="button" aria-label="' + esc(fullLbl) + '" style="cursor:pointer">';
      if (isSel || isWin) {
        out += '<circle cx="' + vx + '" cy="' + vy + '" r="8" fill="' + (isWin ? "#0d9468" : "#1668dc") + '" opacity="0.15"/>';
      }
      if (isWin) {
        out += '<rect x="' + (vx - 4) + '" y="' + (vy - 4) + '" width="8" height="8" rx="1.2" fill="#0d9468" stroke="#ffffff" stroke-width="1.5" transform="rotate(45 ' + vx + " " + vy + ')"/>';
      } else {
        out += '<circle cx="' + vx + '" cy="' + vy + '" r="4" fill="' + (vp.kind === "base" ? "#090d16" : "#1668dc") + '" stroke="#ffffff" stroke-width="1.5"/>';
      }
      out +=
        '<text x="' + tx + '" y="' + ty + '" text-anchor="' + anchor + '" font-family="JetBrains Mono, monospace" font-size="9.4" font-weight="' + (isWin ? "700" : "600") + '" fill="' + (isWin ? "#0b7a56" : (vp.kind === "base" ? "#334155" : "#1668dc")) + '" paint-order="stroke" stroke="#ffffff" stroke-width="3" stroke-linejoin="round">' +
          esc(shortLbl) +
        "</text></g>";
    });

    const kindColor = {
      working: "#0284c7",
      measuring: "#0f766e",
      reviewing: "#16a34a",
      oversight: "#7c3aed",
      supervising: "#4f46e5",
    };
    const trackX = 10;
    const trackW = W - 20;
    function lxOf(t) {
      return Math.round((trackX + clamp01(t) * trackW) * 10) / 10;
    }

    const dividerY = botY + 16;
    out += '<line x1="10" y1="' + dividerY + '" x2="' + (W - 10) + '" y2="' + dividerY + '" stroke="#eaedf3" stroke-width="1"/>';
    let curY = dividerY + 16;
    C.lanes.forEach(function (lane, lIdx) {
      const lKind = lane[4] || (["working", "measuring", "reviewing", "oversight"][lIdx % 4]);
      const hasIntv = lane[1].some(function (s) { return s[3] === "intv"; });
      const dotCol = hasIntv ? "#ea580c" : (lKind === "working" ? "#1d4ed8" : (kindColor[lKind] || "#1d4ed8"));
      const actSummary = lane[2] ? loc(lane[2]) : "";
      const costSummary = lane[3] ? loc(lane[3]) : "";
      const rightSummary = [actSummary, costSummary].filter(Boolean).join(" · ");
      const barY = curY + 5;
      const barH = 12.5;
      out +=
        '<circle cx="14" cy="' + (curY - 3) + '" r="2.8" fill="' + dotCol + '"/>' +
        '<text x="21" y="' + curY + '" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="600" fill="#1e293b">' + esc(lane[0]) + "</text>" +
        '<text x="' + (W - 10) + '" y="' + curY + '" text-anchor="end" font-size="9.4" fill="' + (hasIntv ? "#c2410c" : "#475569") + '">' + esc(rightSummary) + "</text>" +
        '<rect x="' + trackX + '" y="' + barY + '" width="' + trackW + '" height="' + barH + '" rx="2.5" fill="' + (lIdx % 2 === 0 ? "#f1f5f9" : "#e9eff6") + '"/>';
      lane[1].forEach(function (seg) {
        const s0 = seg[0];
        const s1 = Math.min(seg[1], prog);
        if (s1 > s0) {
          const sx = lxOf(s0);
          const ex = lxOf(s1);
          const sw = Math.max(4, ex - sx);
          const nodeTag = seg[2] || "";
          const styleTag = seg[3] || "";
          if (styleTag === "lease") {
            out += '<rect x="' + sx + '" y="' + barY + '" width="' + sw + '" height="' + barH + '" rx="2" fill="#14b8a6" fill-opacity="0.28" stroke="#0f766e" stroke-opacity="0.55" stroke-width="0.8"/>';
          } else {
            const isIntv = styleTag === "intv";
            const barCol = isIntv
              ? "#ea580c"
              : (styleTag === "retired" ? "#64748b" : (styleTag === "mature" ? "#1d4ed8" : (kindColor[lKind] || "#0284c7")));
            out += '<rect x="' + sx + '" y="' + barY + '" width="' + sw + '" height="' + barH + '" rx="2" fill="' + barCol + '" fill-opacity="' + (isIntv ? "0.95" : "0.86") + '"/>';
          }
          if (nodeTag && sw >= 26) {
            out += '<text x="' + (sx + sw * 0.5).toFixed(1) + '" y="' + (barY + 9.4) + '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" font-weight="600" fill="' + (styleTag === "lease" ? "#0f766e" : "#ffffff") + '">' + esc(nodeTag) + "</text>";
          }
        }
      });
      curY += 32;
    });

    return { svg: out, w: W, h: curY + 2 };
  }

  function renderNarrowDagSvg(nodesList, edgesList, watchdogs, selId, ns) {
    const W = 326;
    let out = svgDefs(ns || "nd");
    let curY = 8;

    (watchdogs || []).forEach(function (wd) {
      if (!wd || wd.opacity <= 0.01) return;
      out +=
        '<g opacity="' + wd.opacity.toFixed(3) + '">' +
          '<rect x="10" y="' + curY + '" width="' + (W - 20) + '" height="22" rx="5" fill="#f7f8fb" stroke="#dfe3ec" stroke-width="1"/>' +
          '<text x="19" y="' + (curY + 14.5) + '" font-size="10.2" font-weight="600" fill="#334155">' + esc(wd.text) + "</text>" +
        "</g>";
      curY += 26;
    });
    if (watchdogs && watchdogs.length > 0) curY += 4;

    const cardX = 38;
    const cardW = W - cardX - 10;
    const cardH = 58;
    const gap = 9;
    const posMap = {};

    nodesList.forEach(function (n) {
      const rx = n.lane === 1 ? 26 : 15;
      const cy = curY + Math.round(cardH / 2);
      posMap[n.id] = { rx: rx, cy: cy, y: curY, node: n };
      curY += cardH + gap;
    });

    // Draw lineage rail edges underneath nodes
    (edgesList || []).forEach(function (e) {
      const a = posMap[e.fromId];
      const b = posMap[e.toId];
      if (!a || !b || e.opacity <= 0.01) return;
      const y1 = a.cy + 4;
      const y2 = b.cy - 4;
      let d;
      if (a.rx === b.rx) {
        d = "M " + a.rx + " " + y1 + " L " + b.rx + " " + y2;
      } else {
        const midY = Math.round((y1 + y2) * 0.5);
        d = "M " + a.rx + " " + y1 + " C " + a.rx + " " + midY + ", " + b.rx + " " + midY + ", " + b.rx + " " + y2;
      }
      out +=
        '<path d="' + d + '" fill="none" stroke="' + e.color + '" stroke-width="' + (e.isSynthesis ? "1.8" : "1.5") + '"' +
        (e.dashed ? ' stroke-dasharray="3 3"' : "") +
        ' opacity="' + e.opacity.toFixed(3) + '"/>';
    });

    // Draw rail ticks, anchors, and full-width crisp node cards
    nodesList.forEach(function (n) {
      const pos = posMap[n.id];
      const lines = n.lines;
      const isWin = !!n.isWin;
      const sel = selId && n.id === selId;
      const stroke =
        sel ? "#1668dc" :
        isWin ? "#0b7550" :
        n.kind === "active" ? "#1668dc" :
        n.kind === "rejected" ? "#f87171" :
        n.kind === "mature" ? "#cbd5e1" : "#e2e6ef";
      const bg =
        n.kind === "retired" ? "#fafbfc" :
        n.kind === "rejected" ? "#fffcfc" : "#ffffff";
      const bBg =
        isWin ? "#edf9f4" :
        n.kind === "mature" ? "#f4f6f9" :
        n.kind === "active" ? "#eff6ff" :
        n.kind === "rejected" ? "#fef2f2" : "#f5f6f9";
      const bFg =
        isWin ? "#0b7550" :
        n.kind === "mature" ? "#0b7550" :
        n.kind === "active" ? "#1d4ed8" :
        n.kind === "rejected" ? "#b91c1c" : "#475569";
      const dotColor =
        isWin ? "#0b7550" :
        n.kind === "mature" ? "#10b981" :
        n.kind === "active" ? "#1668dc" :
        n.kind === "rejected" ? "#dc2626" : "#64748b";
      const op = n.opacity !== undefined ? n.opacity : 1;

      out +=
        '<g opacity="' + op.toFixed(3) + '">' +
          '<line x1="' + (pos.rx + 3.5) + '" y1="' + pos.cy + '" x2="' + cardX + '" y2="' + pos.cy + '" stroke="' + dotColor + '" stroke-width="1.3"' + (n.kind === "retired" || n.kind === "rejected" ? ' stroke-dasharray="2.5 2"' : "") + "/>" +
          '<circle cx="' + pos.rx + '" cy="' + pos.cy + '" r="3.4" fill="#ffffff" stroke="' + dotColor + '" stroke-width="1.8"/>' +
        "</g>";

      out +=
        '<g class="g-node" data-nid="' + esc(n.id) + '" tabindex="0" role="button" aria-label="' + esc(nodeAriaLabel(lines)) + '" style="cursor:pointer" opacity="' + op.toFixed(3) + '" transform="translate(' + cardX + "," + pos.y + ')">' +
          '<rect y="1.4" width="' + cardW + '" height="' + cardH + '" rx="7" fill="#090d16" fill-opacity="0.032"/>' +
          (sel || isWin ? '<rect x="-2" y="-2" width="' + (cardW + 4) + '" height="' + (cardH + 4) + '" rx="8.5" fill="none" stroke="' + (sel ? "#1668dc" : "#0d9468") + '" stroke-width="1.25" opacity="0.32"/>' : "") +
          (n.kind === "active" ? '<rect class="wt-active-ring" x="-2" y="-2" width="' + (cardW + 4) + '" height="' + (cardH + 4) + '" rx="8.5" fill="none" stroke="#1668dc" stroke-width="1.2"/>' : "") +
          '<rect class="n-box" width="' + cardW + '" height="' + cardH + '" rx="7" fill="' + bg + '" stroke="' + stroke + '" stroke-width="' + (sel || isWin ? "1.5" : "1.1") + '"' + (n.kind === "rejected" ? ' stroke-dasharray="3.5 2.5"' : "") + "/>" +
          '<circle cx="11" cy="14.5" r="2.5" fill="' + dotColor + '"/>' +
          '<text x="19" y="18" font-size="11.4" font-weight="650" fill="#090d16">' + esc(lines[0]) + "</text>" +
          '<text x="11" y="31.5" font-family="JetBrains Mono, ui-monospace, monospace" font-size="9.5" fill="#64748b">' + esc(lines[1]) + "</text>" +
          '<line x1="9" y1="36" x2="' + (cardW - 9) + '" y2="36" stroke="#f1f3f8" stroke-width="1"/>' +
          '<rect x="7" y="38.5" width="' + (cardW - 14) + '" height="15.5" rx="3.5" fill="' + bBg + '"/>' +
          '<text x="12" y="49.5" font-family="JetBrains Mono, ui-monospace, monospace" font-size="9.8" font-weight="650" fill="' + bFg + '">' + esc(lines[2]) + "</text>" +
        "</g>";
    });

    const totalH = Math.max(80, curY + 2);
    return { svg: out, w: W, h: totalH };
  }

  function renderNarrowTeamSvg(groups, ns) {
    const W = 326;
    let out = svgDefs(ns || "nt");
    let curY = 6;
    groups.forEach(function (grp) {
      if (!grp.items || grp.items.length === 0) return;
      out += '<text x="12" y="' + (curY + 12) + '" font-size="10.8" font-weight="650" fill="#5c5a53">' + esc(grp.title) + "</text>";
      curY += 18;
      grp.items.forEach(function (it) {
        const op = it.opacity !== undefined ? it.opacity : 1;
        if (op <= 0.01) return;
        out +=
          '<g opacity="' + op.toFixed(3) + '" transform="translate(10,' + curY + ')">' +
            '<rect y="1.2" width="' + (W - 20) + '" height="44" rx="6.5" fill="#090d16" fill-opacity="0.028"/>' +
            '<rect width="' + (W - 20) + '" height="44" rx="6.5" fill="#ffffff" stroke="#dce0ea" stroke-width="1.1"/>' +
            '<circle cx="12" cy="14.5" r="2.8" fill="' + it.dot + '"/>' +
            '<text x="20" y="18" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.8" font-weight="650" fill="#090d16">' + esc(it.name) + "</text>" +
            '<text x="' + (W - 30) + '" y="18" text-anchor="end" font-family="JetBrains Mono, ui-monospace, monospace" font-size="9.3" fill="#5c5a53">' + esc(it.tag) + "</text>" +
            '<text x="12" y="34.5" font-size="10.1" fill="#475569">' + esc(it.desc) + "</text>" +
          "</g>";
        curY += 50;
      });
      curY += 6;
    });
    return { svg: out, w: W, h: Math.max(80, curY + 2) };
  }

  function renderProgressCurveSvg(curveId, prog, selId, ns) {
    const p = ns || "curve";
    const C = CURVES[curveId] || CURVES.sglang;
    if (!C) return svgDefs(p);
    const zh = lang === "zh";
    const padL = 138;
    const padR = 224;
    const topY = 40;
    const botY = 170;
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
      '<text x="20" y="21" font-size="13" font-weight="650" fill="#090d16">' + esc(C.title[lang]) + "</text>" +
      '<g transform="translate(642, 11)" font-family="JetBrains Mono, monospace" font-size="11.2" fill="#64748b">' +
        '<circle cx="0" cy="6" r="3.8" fill="#1668dc"/><text x="10" y="10">' + (zh ? "有效前沿" : "frontier") + "</text>" +
        '<rect x="92" y="2.2" width="7.8" height="7.8" rx="1.2" fill="#0d9468" transform="rotate(45 95.9 6.1)"/><text x="106" y="10">' + (zh ? "合流最优" : "merged") + "</text>" +
        '<text x="180" y="10.5" fill="#dc2626" font-weight="700">✕</text><text x="193" y="10">' + (zh ? "拦截 / 归档" : "gated / retired") + "</text>" +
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
      '<text x="' + (padL - 12) + '" y="' + (topY + 8) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11.2" fill="#64748b">' + esc(C.yTop) + "</text>" +
      '<line x1="' + padL + '" y1="' + baseY + '" x2="' + (1000 - padR) + '" y2="' + baseY + '" stroke="#dc2626" stroke-opacity="0.58" stroke-width="1.15" stroke-dasharray="4 3"/>' +
      '<text x="' + (padL - 12) + '" y="' + (baseY + 4) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11.2" font-weight="600" fill="#dc2626">' + esc(C.yBase) + "</text>";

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
      const gy = Math.min(botY - 12, baseY + 13);
      const isSel = selId && gp.id === selId;
      out +=
        '<g class="g-node" data-nid="' + esc(gp.id) + '" tabindex="0" role="button" aria-label="' + esc(loc(gp.label)) + '" style="cursor:pointer">' +
          (isSel ? '<circle cx="' + gx + '" cy="' + gy + '" r="9.5" fill="#dc2626" opacity="0.12"/>' : "") +
          '<path d="M ' + (gx - 4) + " " + (gy - 4) + " L " + (gx + 4) + " " + (gy + 4) + " M " + (gx + 4) + " " + (gy - 4) + " L " + (gx - 4) + " " + (gy + 4) + '" stroke="#dc2626" stroke-width="1.8" stroke-linecap="round"/>' +
          '<text x="' + gx + '" y="' + (gy + 14.5) + '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#dc2626" paint-order="stroke" stroke="#ffffff" stroke-width="3" stroke-linejoin="round">' + esc(loc(gp.label)) + "</text>" +
        "</g>";
    });

    // Valid frontier markers with subtle vertical reference drop-lines
    valid.forEach(function (vp, idx) {
      const vx = xOf(vp.t);
      const vy = yOf(vp.val);
      const isWin = vp.kind === "win";
      const isSel = selId && vp.id === selId;
      const isPenultimate = idx === valid.length - 2 && valid.length >= 3;
      const anchor = isWin || isPenultimate ? "end" : (idx === 0 ? "start" : "middle");
      const tx = isWin ? (vx + 10) : (isPenultimate ? (vx - 8) : (idx === 0 ? vx - 2 : vx));
      const ty = Math.max(35, vy - 11);
      out +=
        '<line x1="' + vx + '" y1="' + vy + '" x2="' + vx + '" y2="312" stroke="#1668dc" stroke-opacity="0.18" stroke-width="1" stroke-dasharray="2.5 2.5"/>' +
        '<g class="g-node" data-nid="' + esc(vp.id) + '" tabindex="0" role="button" aria-label="' + esc(loc(vp.label)) + '" style="cursor:pointer">';
      if (isSel || isWin) {
        out += '<circle cx="' + vx + '" cy="' + vy + '" r="9.5" fill="' + (isWin ? "#0d9468" : "#1668dc") + '" opacity="0.15"/>';
      }
      if (isWin) {
        out += '<rect x="' + (vx - 4.6) + '" y="' + (vy - 4.6) + '" width="9.2" height="9.2" rx="1.4" fill="#0d9468" stroke="#ffffff" stroke-width="1.8" transform="rotate(45 ' + vx + " " + vy + ')"/>';
      } else {
        out += '<circle cx="' + vx + '" cy="' + vy + '" r="4.6" fill="' + (vp.kind === "base" ? "#090d16" : "#1668dc") + '" stroke="#ffffff" stroke-width="1.8"/>';
      }
      out +=
        '<text x="' + tx + '" y="' + ty + '" text-anchor="' + anchor + '" font-family="JetBrains Mono, monospace" font-size="11.2" font-weight="' + (isWin ? "700" : "600") + '" fill="' + (isWin ? "#0b7a56" : (vp.kind === "base" ? "#334155" : "#1668dc")) + '" paint-order="stroke" stroke="#ffffff" stroke-width="3" stroke-linejoin="round">' +
          esc(loc(vp.label)) +
        "</text></g>";
    });

    // Time-aligned Member & Role Activity Lanes (shared visual language with report.md & TUI)
    const kindColor = {
      working: "#0284c7",
      measuring: "#0f766e",
      reviewing: "#16a34a",
      oversight: "#7c3aed",
      supervising: "#4f46e5",
    };
    const hasSup = C.lanes.some(function (l) { return l[4] === "supervising"; });
    const hasLease = C.lanes.some(function (l) { return l[1].some(function (s) { return s[3] === "lease"; }); });
    const legendItems = [];
    if (hasSup) legendItems.push(["#4f46e5", "0.88", zh ? "外层调度" : "Supervisor", false]);
    legendItems.push(["#1d4ed8", "0.92", zh ? "已采纳" : "Adopted", false]);
    legendItems.push(["#64748b", "0.72", zh ? "未采纳" : "Not adopted", false]);
    if (hasLease) legendItems.push(["#14b8a6", "0.26", zh ? "评测占用" : "Eval window", true]);
    legendItems.push(["#16a34a", "0.88", zh ? "独立审查" : "Review", false]);
    legendItems.push(["#7c3aed", "0.72", zh ? "定期巡检" : "Routine check", false]);
    legendItems.push(["#ea580c", "0.95", zh ? "巡检干预" : "Intervention", false]);

    out += '<line x1="20" y1="184" x2="990" y2="184" stroke="#eaedf3" stroke-width="1"/>';
    let lxCursor = padL;
    legendItems.forEach(function (it) {
      const lbl = it[2];
      out +=
        '<rect x="' + lxCursor + '" y="192.5" width="10" height="7.5" rx="1.5" fill="' + it[0] + '" fill-opacity="' + it[1] + '"' +
        (it[3] ? ' stroke="#0f766e" stroke-opacity="0.65" stroke-width="0.8"' : "") + "/>" +
        '<text x="' + (lxCursor + 13.5) + '" y="200" font-size="11" fill="#475569">' + esc(lbl) + "</text>";
      lxCursor += 22 + (zh ? lbl.length * 12.2 : lbl.length * 6.8);
    });

    C.lanes.forEach(function (lane, lIdx) {
      const ly = 222 + lIdx * 26;
      const lKind = lane[4] || (["working", "measuring", "reviewing", "oversight"][lIdx % 4]);
      const hasIntv = lane[1].some(function (s) { return s[3] === "intv"; });
      const dotCol = hasIntv ? "#ea580c" : (lKind === "working" ? "#1d4ed8" : (kindColor[lKind] || "#1d4ed8"));
      const actSummary = lane[2] ? loc(lane[2]) : "";
      const costSummary = lane[3] ? loc(lane[3]) : "";
      const railFill = lIdx % 2 === 0 ? "#f1f5f9" : "#e9eff6";
      out +=
        '<text x="' + (padL - 18) + '" y="' + (ly + 4) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11.2" font-weight="500" fill="#1e293b">' + esc(lane[0]) + "</text>" +
        '<circle cx="' + (padL - 9) + '" cy="' + ly + '" r="3.4" fill="' + dotCol + '"/>' +
        '<rect x="' + padL + '" y="' + (ly - 7) + '" width="' + plotW + '" height="14" rx="2.5" fill="' + railFill + '"/>';
      lane[1].forEach(function (seg) {
        const s0 = seg[0];
        const s1 = Math.min(seg[1], prog);
        if (s1 > s0) {
          const sx = xOf(s0);
          const ex = xOf(s1);
          const sw = Math.max(4, ex - sx);
          const nodeTag = seg[2] || "";
          const styleTag = seg[3] || "";
          if (styleTag === "lease") {
            out +=
              '<rect x="' + sx + '" y="' + (ly - 7) + '" width="' + sw + '" height="14" rx="2" fill="#14b8a6" fill-opacity="0.22" stroke="#0f766e" stroke-opacity="0.48" stroke-width="0.8"/>' +
              '<rect x="' + sx + '" y="' + (ly - 7) + '" width="' + Math.min(5, sw) + '" height="14" rx="1.2" fill="#0f766e" fill-opacity="0.9"/>' +
              (sw > 14 ? '<rect x="' + (ex - 4.5) + '" y="' + (ly - 7) + '" width="4.5" height="14" rx="1.2" fill="#0f766e" fill-opacity="0.92"/>' : "");
            if (nodeTag && sw >= 32) {
              out += '<text x="' + (sx + sw * 0.5).toFixed(1) + '" y="' + (ly + 3.8) + '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#0f766e">' + esc(nodeTag) + "</text>";
            }
          } else {
            const isIntv = styleTag === "intv";
            const barCol = isIntv
              ? "#ea580c"
              : (styleTag === "retired" ? "#64748b" : (styleTag === "mature" ? "#1d4ed8" : (kindColor[lKind] || "#0284c7")));
            const barOp = isIntv ? "0.95" : (styleTag === "retired" ? "0.72" : (lKind === "oversight" ? "0.72" : "0.90"));
            const barH = isIntv ? 15.6 : 14.4;
            out += '<rect x="' + sx + '" y="' + (ly - barH / 2).toFixed(1) + '" width="' + sw + '" height="' + barH + '" rx="2" fill="' + barCol + '" fill-opacity="' + barOp + '"/>';
            if (nodeTag && sw >= 32) {
              out += '<text x="' + (sx + sw * 0.5).toFixed(1) + '" y="' + (ly + 3.8) + '" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#ffffff">' + esc(nodeTag) + "</text>";
            }
          }
        }
      });
      if (actSummary) {
        out +=
          '<text x="' + (padL + plotW + 10) + '" y="' + (ly + 4) + '" text-anchor="start" font-size="11" font-weight="' + (hasIntv ? "600" : "450") + '" fill="' + (hasIntv ? "#c2410c" : "#475569") + '">' +
            esc(actSummary) +
          "</text>";
      }
      if (costSummary) {
        out +=
          '<text x="990" y="' + (ly + 4) + '" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" font-weight="500" fill="#334155">' +
            esc(costSummary) +
          "</text>";
      }
    });

    if (prog < 0.985) {
      const scanX = xOf(prog);
      out +=
        '<line x1="' + scanX + '" y1="' + topY + '" x2="' + scanX + '" y2="312" stroke="#1668dc" stroke-opacity="0.34" stroke-width="1.2" stroke-dasharray="3 2"/>' +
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

  function routedEdgePath(x1, y1, x2, y2, obstacles) {
    const endX = x2 - 2.2;
    const blockers = (obstacles || []).filter(function (o) {
      return o.x + o.w > x1 + 8 && o.x < endX - 8;
    });
    if (blockers.length > 0) {
      let minTop = Infinity;
      let maxBot = -Infinity;
      let minLeft = Infinity;
      let maxRight = -Infinity;
      blockers.forEach(function (o) {
        if (o.y < minTop) minTop = o.y;
        if (o.y + o.h > maxBot) maxBot = o.y + o.h;
        if (o.x < minLeft) minLeft = o.x;
        if (o.x + o.w > maxRight) maxRight = o.x + o.w;
      });
      const hitStraight = (y1 >= minTop - 10 && y1 <= maxBot + 10) || (y2 >= minTop - 10 && y2 <= maxBot + 10);
      if (hitStraight) {
        if (y1 < minTop - 8) {
          // Source sits clearly above blocker: glide horizontally above blocker then descend in right gutter
          const turnX = maxRight + 4;
          const dxR = Math.max(12, Math.round((endX - turnX) * 0.52));
          return (
            "M " + x1 + " " + y1 +
            " L " + turnX + " " + y1 +
            " C " + (turnX + dxR) + " " + y1 + ", " + (endX - dxR) + " " + y2 + ", " + endX + " " + y2
          );
        }
        // Source shares lane with blocker: drop in left gutter, glide cleanly below blocker to target
        const laneY = Math.max(y2, maxBot + 24);
        const turnX = Math.max(x1 + 22, minLeft - 4);
        const dxL = Math.max(12, Math.round((turnX - x1) * 0.55));
        if (Math.abs(laneY - y2) < 1.5) {
          return (
            "M " + x1 + " " + y1 +
            " C " + (x1 + dxL) + " " + y1 + ", " + (turnX - dxL) + " " + laneY + ", " + turnX + " " + laneY +
            " L " + endX + " " + y2
          );
        }
        const turnR = maxRight + 4;
        const dxR = Math.max(12, Math.round((endX - turnR) * 0.55));
        return (
          "M " + x1 + " " + y1 +
          " C " + (x1 + dxL) + " " + y1 + ", " + (turnX - dxL) + " " + laneY + ", " + turnX + " " + laneY +
          " L " + turnR + " " + laneY +
          " C " + (turnR + dxR) + " " + laneY + ", " + (endX - dxR) + " " + y2 + ", " + endX + " " + y2
        );
      }
    }
    return cubicEdgePath(x1, y1, x2, y2);
  }

  function drawEdge(x1, y1, x2, y2, color, dashed, pulse, obstacles) {
    const d = routedEdgePath(x1, y1, x2, y2, obstacles);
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

  function drawAnimatedEdge(x1, y1, x2, y2, color, progress, dashed, pulse, obstacles) {
    const p = easeOut(progress);
    if (p <= 0.01) return "";
    const d = routedEdgePath(x1, y1, x2, y2, obstacles);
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

    document.getElementById("wt-lbl-wp").textContent = W.wp;
    document.getElementById("wt-lbl-tm").textContent = W.term;
    document.getElementById("wt-utab-exp").textContent = W.tabExp;
    const wtCurveTab = document.getElementById("wt-utab-curve");
    if (wtCurveTab) wtCurveTab.textContent = W.tabCurve;
    document.getElementById("wt-utab-team").textContent = W.tabTeam;

    const isTerm = t < WT_TERM_SWAP;
    const wtNavTm = document.getElementById("wt-nav-tm");
    const wtNavWp = document.getElementById("wt-nav-wp");
    const wtMobTm = document.getElementById("wt-mob-tm");
    const wtMobWp = document.getElementById("wt-mob-wp");
    if (wtNavTm) {
      wtNavTm.className = "sb-nav" + (isTerm ? " active" : "");
      wtNavTm.setAttribute("aria-pressed", String(isTerm));
    }
    if (wtNavWp) {
      wtNavWp.className = "sb-nav" + (!isTerm ? " active" : "");
      wtNavWp.setAttribute("aria-pressed", String(!isTerm));
    }
    if (wtMobTm) {
      wtMobTm.textContent = ">_ " + W.term;
      wtMobTm.classList.toggle("active", isTerm);
      wtMobTm.setAttribute("aria-pressed", String(isTerm));
    }
    if (wtMobWp) {
      wtMobWp.textContent = W.wp;
      wtMobWp.classList.toggle("active", !isTerm);
      wtMobWp.setAttribute("aria-pressed", String(!isTerm));
    }
    document.getElementById("wt-sb-state").textContent = isTerm ? W.run1 : (t < 15.8 ? W.run2 : W.run3);

    const groups = [
      ["global", [["coordinator", true, "gemini-4-carbon"]]],
      ["explorers", [["explorer-1", true, "#87"], ["explorer-2", true, "#217"], ["explorer-3", true, t < 12.6 ? "#81" : "#222"], ["explorer-4", t > 15.2, "#231"]]],
      ["checkers", [["checker-1", true, "review"]]],
      ["experimenters", [["experimenter-1", true, "slot-0"], ["experimenter-2", true, "slot-1"]]],
      ["watchdogs", [["watchdog-1", t > 10.0, t > 15.5 ? "2 rev" : "1 rev"]]],
      ["knowledge", [["knowledge-1", t > 13.0, t > 15.8 ? "3 art" : "2 art"]]],
    ];
    const sbTreeHtml = groups.map(function (g) {
      const rows = g[1].map(function (m) {
        const dot = m[1] ? '<span class="d-on">●</span>' : '<span class="d-off">◌</span>';
        return '<div class="sb-mem"><span>' + dot + esc(m[0]) + '</span><span class="m-tag">' + esc(trSidebarTag(m[2])) + "</span></div>";
      }).join("");
      return '<div class="sb-grp">▾ ' + esc(trSidebarGroup(g[0])) + "</div>" + rows;
    }).join("");
    if (sbTreeHtml !== lastWtSbHtml) {
      document.getElementById("wt-sb-tree").innerHTML = sbTreeHtml;
      lastWtSbHtml = sbTreeHtml;
    }

    // Sequential fade-out -> swap hidden/inert -> fade-in so layers never overlap or double-expose to screen readers
    const termLayer = document.getElementById("wt-layer-term");
    const wpLayer = document.getElementById("wt-layer-wp");
    const termOpacity = prefersReducedMotion
      ? (isTerm ? 1 : 0)
      : (t < 5.4 ? 1 : (isTerm ? 1 - easeOut((t - 5.4) / 0.275) : 0));
    const wpOpacity = prefersReducedMotion
      ? (isTerm ? 0 : 1)
      : (isTerm ? 0 : (t < 5.95 ? easeOut((t - WT_TERM_SWAP) / 0.275) : 1));
    setLayerState(termLayer, isTerm, termOpacity);
    setLayerState(wpLayer, !isTerm, wpOpacity);

    // Act 1: Live terminal typing
    if (isTerm) {
      const chars = Math.floor(clamp01((t + 0.35) / 2.2) * W.cmd.length);
      document.getElementById("wt-typed-cmd").textContent = W.cmd.slice(0, chars);
      document.getElementById("wt-cursor").style.opacity = prefersReducedMotion || !wtPlaying
        ? "1"
        : (Math.floor(t * 2.6) % 2 === 0 ? "1" : "0.18");
      let logsHtml = "";
      [2.65, 3.4, 4.15].forEach(function (ts, idx) {
        const p = easeOut((t - ts) / 0.35);
        if (p > 0.01) {
          const cls = idx === 2 ? "wt-term-log hi" : "wt-term-log";
          logsHtml += '<div class="' + cls + '" style="opacity:' + p.toFixed(3) + ";transform:translateY(" + ((1 - p) * 6).toFixed(1) + 'px)">' + esc(W.logs[idx]) + "</div>";
        }
      });
      if (logsHtml !== lastWtTermLogsHtml) {
        document.getElementById("wt-term-logs").innerHTML = logsHtml;
        lastWtTermLogsHtml = logsHtml;
      }
    } else {
      // Acts 2-4: Live Work Progress Vector View
      const mh = t < 12.2 ? W.mhA : (t < 15.8 ? W.mhB : W.mhC);
      const mhHtml =
        '<span style="color:#0b7550">' + esc(mh[0]) + "</span>" +
        '<span style="color:#1d4ed8">' + esc(mh[1]) + "</span>" +
        '<span style="color:#475569">' + esc(mh[2]) + "</span>";
      if (mhHtml !== lastWtMhHtml) {
        document.getElementById("wt-mh-l").innerHTML = mhHtml;
        lastWtMhHtml = mhHtml;
      }
      document.getElementById("wt-mh-r").textContent = mh[3];

      const isTeam = t >= 23.8;
      const isCurve = t >= 20.2 && t < 23.8;
      const wtExpTab = document.getElementById("wt-utab-exp");
      const wtTeamTab = document.getElementById("wt-utab-team");
      if (wtExpTab) {
        wtExpTab.className = "t-tab" + (!isTeam && !isCurve ? " active" : "");
        wtExpTab.setAttribute("aria-selected", String(!isTeam && !isCurve));
      }
      if (wtCurveTab) {
        wtCurveTab.className = "t-tab" + (isCurve ? " active" : "");
        wtCurveTab.setAttribute("aria-selected", String(isCurve));
      }
      if (wtTeamTab) {
        wtTeamTab.className = "t-tab" + (isTeam ? " active" : "");
        wtTeamTab.setAttribute("aria-selected", String(isTeam));
      }

      const activeLowerIdx = isTeam ? 2 : 0;
      const nodePrefix = lang === "zh" ? "节点 " : "Node ";
      const visibleNodeLabel = t < 10.4
        ? nodePrefix + "#0"
        : (t < 11.8 ? nodePrefix + "#13" : (t < 13.4 ? nodePrefix + "#87" : (t < 15.8 ? nodePrefix + "#217" : W.dTabs[1])));
      const dTabsSynced = [
        ["overview", W.dTabs[0]],
        ["node", visibleNodeLabel],
        ["knowledge", W.dTabs[2]],
        ["cost", W.dTabs[3]],
      ];
      const ltabsHtml = dTabsSynced.map(function (pair, idx) {
        const isAct = idx === activeLowerIdx;
        return '<button type="button" class="t-tab' + (isAct ? " active" : "") + '" role="tab" aria-selected="' + String(isAct) + '" data-wt-lower="' + pair[0] + '">' + esc(pair[1]) + "</button>";
      }).join("");
      if (ltabsHtml !== lastWtLtabsHtml) {
        document.getElementById("wt-ltabs").innerHTML = ltabsHtml;
        lastWtLtabsHtml = ltabsHtml;
      }

      const svg = document.getElementById("wt-svg");
      const narrow = isNarrowViewport();
      let out = svgDefs("wt");
      let svgW = 1020;
      let svgH = 340;
      let detailHtml = "";

      function buildWtOverviewHtml(animateOpacity) {
        let rowsHtml = "";
        W.rows.forEach(function (r) {
          const rp = animateOpacity ? easeOut((t - r[6]) / 0.45) : 1;
          if (rp <= 0.01) return;
          const isBest = r[0].indexOf("#" + SCENARIOS[0].defaultNode) === 0;
          rowsHtml +=
            '<tr class="' + (isBest ? "row-best" : "") + '"' + (animateOpacity ? ' style="opacity:' + rp.toFixed(3) + '"' : "") + ">" +
              buildTableCell(r[0], W.cols[0], "") +
              buildTableCell(r[1], W.cols[1], "c-pos") +
              buildTableCell(r[2], W.cols[2], r[2].indexOf("+") !== -1 ? "c-pos" : "") +
              buildTableCell(r[3], W.cols[3], r[3].indexOf("+") !== -1 ? "c-pos" : "") +
              buildTableCell(r[4], W.cols[4], r[4].indexOf("+") !== -1 ? "c-pos" : "") +
              buildTableCell(r[5], W.cols[5], "c-pos") +
            "</tr>";
        });
        const ths = W.cols.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("");
        return (
          '<p class="detail-goal">' + esc(W.goal) + "</p>" +
          '<div class="table-wrap"><table class="tui-table"><thead><tr>' + ths + "</tr></thead><tbody>" + rowsHtml + "</tbody></table></div>"
        );
      }

      if (isCurve) {
        const cProg = clamp01(0.12 + ((t - 20.2) / 2.4) * 0.88);
        if (narrow) {
          const nr = renderNarrowProgressCurveSvg("sglang", cProg, SCENARIOS[0].defaultNode, "wt");
          out = nr.svg; svgW = nr.w; svgH = nr.h;
        } else {
          out = renderProgressCurveSvg("sglang", cProg, SCENARIOS[0].defaultNode, "wt");
        }
        detailHtml = buildWtOverviewHtml(false);
      } else if (!isTeam) {
        const w1p = easeOut((t - 10.0) / 0.45);
        const w2p = easeOut((t - 15.6) / 0.45);
        const N = [
          { idx: 0,  nid: "0",   x: 14,   y: 146, w: 164, h: 74, kind: "base",    t0: 5.6,  lane: 0 },
          { idx: 1,  nid: "1",   x: 208,  y: 58,  w: 168, h: 70, kind: "mature",  t0: 7.8,  lane: 0 },
          { idx: 2,  nid: "2",   x: 208,  y: 148, w: 168, h: 70, kind: "retired", t0: 8.3,  lane: 1 },
          { idx: 3,  nid: "4",   x: 208,  y: 238, w: 168, h: 70, kind: "mature",  t0: 8.8,  lane: 0 },
          { idx: 4,  nid: "13",  x: 406,  y: 146, w: 168, h: 74, kind: "mature",  t0: 10.4, lane: 0 },
          { idx: 5,  nid: "87",  x: 604,  y: 94,  w: 168, h: 74, kind: "mature",  t0: 11.8, lane: 0 },
          { idx: 6,  nid: "81",  x: 604,  y: 204, w: 168, h: 72, kind: "retired", t0: 12.4, lane: 1 },
          { idx: 7,  nid: "217", x: 802,  y: 94,  w: 168, h: 74, kind: t < 15.8 ? "active" : "mature", t0: 13.4, lane: 0 },
          { idx: 8,  nid: "222", x: 802,  y: 204, w: 168, h: 74, kind: "mature",  t0: 14.1, lane: 0 },
          { idx: 9,  nid: "231", x: 1000, y: 94,  w: 166, h: 76, kind: "win",     t0: 15.8, lane: 0 },
          { idx: 10, nid: "235", x: 1000, y: 204, w: 166, h: 72, kind: "retired", t0: 16.5, lane: 1 },
        ];

        if (narrow) {
          const wds = [];
          if (w1p > 0.01) wds.push({ text: W.wd1, opacity: w1p });
          if (w2p > 0.01) wds.push({ text: W.wd2, opacity: w2p });
          const visNodes = [];
          N.forEach(function (n) {
            const p = easeOut((t - n.t0) / 0.4);
            if (p <= 0.01) return;
            visNodes.push({
              id: n.nid,
              kind: n.kind,
              lines: W.nodes[n.idx],
              isWin: n.kind === "win",
              opacity: p,
              lane: n.lane,
            });
          });
          const visEdges = [
            { fromId: "0",   toId: "1",   color: "#64748b", dashed: false, isSynthesis: false, opacity: easeOut((t - N[1].t0) / 0.45) },
            { fromId: "0",   toId: "2",   color: "#94a3b8", dashed: true,  isSynthesis: false, opacity: easeOut((t - N[2].t0) / 0.45) },
            { fromId: "0",   toId: "4",   color: "#64748b", dashed: false, isSynthesis: false, opacity: easeOut((t - N[3].t0) / 0.45) },
            { fromId: "1",   toId: "13",  color: "#0b7550", dashed: false, isSynthesis: true,  opacity: easeOut((t - N[4].t0) / 0.45) },
            { fromId: "4",   toId: "13",  color: "#0b7550", dashed: false, isSynthesis: true,  opacity: easeOut((t - N[4].t0) / 0.45) },
            { fromId: "13",  toId: "87",  color: "#64748b", dashed: false, isSynthesis: false, opacity: easeOut((t - N[5].t0) / 0.45) },
            { fromId: "13",  toId: "81",  color: "#94a3b8", dashed: true,  isSynthesis: false, opacity: easeOut((t - N[6].t0) / 0.45) },
            { fromId: "87",  toId: "217", color: t < 15.8 ? "#1668dc" : "#64748b", dashed: false, isSynthesis: false, opacity: easeOut((t - N[7].t0) / 0.45) },
            { fromId: "87",  toId: "222", color: "#64748b", dashed: false, isSynthesis: false, opacity: easeOut((t - N[8].t0) / 0.45) },
            { fromId: "217", toId: "231", color: "#0b7550", dashed: false, isSynthesis: true,  opacity: easeOut((t - N[9].t0) / 0.45) },
            { fromId: "222", toId: "231", color: "#0b7550", dashed: false, isSynthesis: true,  opacity: easeOut((t - N[9].t0) / 0.45) },
            { fromId: "217", toId: "235", color: "#94a3b8", dashed: true,  isSynthesis: false, opacity: easeOut((t - N[10].t0) / 0.45) },
          ];
          const nd = renderNarrowDagSvg(visNodes, visEdges, wds, null, "wt");
          out = nd.svg; svgW = nd.w; svgH = nd.h;
        } else {
          svgW = 1180;
          svgH = 340;
          if (w1p > 0.01) {
            out +=
              '<g opacity="' + w1p.toFixed(3) + '" transform="translate(0,' + ((1 - w1p) * -5).toFixed(1) + ')">' +
                '<rect x="14" y="9.5" width="224" height="24" rx="5" fill="#090d16" fill-opacity="0.028"/>' +
                '<rect x="14" y="8" width="224" height="24" rx="5" fill="#f7f8fb" stroke="#dfe3ec" stroke-width="1.05"/>' +
                '<text x="25" y="23.5" font-size="10.6" font-weight="600" fill="#334155">' + esc(W.wd1) + "</text>" +
              "</g>";
          }
          if (w2p > 0.01) {
            out += drawAnimatedEdge(238, 20, 276, 20, "#94a3b8", (t - 15.6) / 0.4, true);
            out +=
              '<g opacity="' + w2p.toFixed(3) + '" transform="translate(0,' + ((1 - w2p) * -5).toFixed(1) + ')">' +
                '<rect x="276" y="9.5" width="228" height="24" rx="5" fill="#090d16" fill-opacity="0.028"/>' +
                '<rect x="276" y="8" width="228" height="24" rx="5" fill="#f7f8fb" stroke="#dfe3ec" stroke-width="1.05"/>' +
                '<text x="287" y="23.5" font-size="10.6" font-weight="600" fill="#334155">' + esc(W.wd2) + "</text>" +
              "</g>";
          }

          if (t >= N[1].t0)  out += drawAnimatedEdge(178, 183, 208, 93,  "#64748b", (t - N[1].t0) / 0.45, false, false);
          if (t >= N[2].t0)  out += drawAnimatedEdge(178, 183, 208, 183, "#94a3b8", (t - N[2].t0) / 0.45, true,  false);
          if (t >= N[3].t0)  out += drawAnimatedEdge(178, 183, 208, 273, "#64748b", (t - N[3].t0) / 0.45, false, false);
          if (t >= N[4].t0)  out += drawAnimatedEdge(376, 93,  406, 170, "#0b7550", (t - N[4].t0) / 0.45, false, true);
          if (t >= N[4].t0)  out += drawAnimatedEdge(376, 273, 406, 196, "#0b7550", (t - N[4].t0) / 0.45, false, true);
          if (t >= N[5].t0)  out += drawAnimatedEdge(574, 183, 604, 131, "#64748b", (t - N[5].t0) / 0.45, false, false);
          if (t >= N[6].t0)  out += drawAnimatedEdge(574, 183, 604, 240, "#94a3b8", (t - N[6].t0) / 0.45, true,  false);
          if (t >= N[7].t0)  out += drawAnimatedEdge(772, 131, 802, 131, t < 15.8 ? "#1668dc" : "#64748b", (t - N[7].t0) / 0.45, false, t < 15.8);
          if (t >= N[8].t0)  out += drawAnimatedEdge(772, 131, 802, 241, "#64748b", (t - N[8].t0) / 0.45, false, false);
          if (t >= N[9].t0)  out += drawAnimatedEdge(970, 131, 1000, 120, "#0b7550", (t - N[9].t0) / 0.45, false, true);
          if (t >= N[9].t0)  out += drawAnimatedEdge(970, 241, 1000, 145, "#0b7550", (t - N[9].t0) / 0.45, false, true);
          if (t >= N[10].t0) out += drawAnimatedEdge(970, 131, 1000, 240, "#94a3b8", (t - N[10].t0) / 0.45, true,  false);

          N.forEach(function (n) {
            const p = easeOut((t - n.t0) / 0.4);
            if (p <= 0.01) return;
            const lines = W.nodes[n.idx];
            const isWin = n.kind === "win";
            const stroke = isWin ? "#0b7550" : (n.kind === "active" ? "#1668dc" : (n.kind === "mature" ? "#cbd5e1" : "#e2e6ef"));
            const bg = n.kind === "retired" ? "#fafbfc" : "#ffffff";
            const bBg = isWin ? "#edf9f4" : (n.kind === "mature" ? "#f4f6f9" : (n.kind === "active" ? "#eff6ff" : "#f5f6f9"));
            const bFg = isWin ? "#0b7550" : (n.kind === "mature" ? "#0b7550" : (n.kind === "active" ? "#1d4ed8" : "#475569"));
            const dotColor = isWin ? "#0b7550" : (n.kind === "mature" ? "#10b981" : (n.kind === "active" ? "#1668dc" : "#64748b"));
            const yOff = ((1 - p) * 8).toFixed(1);

            out += '<g class="g-node" data-nid="' + n.nid + '" tabindex="0" role="button" aria-label="' + esc(nodeAriaLabel(lines)) + '" style="cursor:pointer" opacity="' + p.toFixed(3) + '" transform="translate(' + n.x + "," + (n.y + Number(yOff)) + ')">';
            out += '<rect y="1.6" width="' + n.w + '" height="' + n.h + '" rx="7" fill="#090d16" fill-opacity="0.032"/>';
            if (isWin) {
              out += '<rect x="-2.5" y="-2.5" width="' + (n.w + 5) + '" height="' + (n.h + 5) + '" rx="9" fill="none" stroke="#0d9468" stroke-width="1.35" opacity="0.28"/>';
            }
            if (n.kind === "active") {
              out += '<rect class="wt-active-ring" x="-2" y="-2" width="' + (n.w + 4) + '" height="' + (n.h + 4) + '" rx="8.5" fill="none" stroke="#1668dc" stroke-width="1.25"/>';
            }
            out +=
              '<rect width="' + n.w + '" height="' + n.h + '" rx="7" fill="' + bg + '" stroke="' + stroke + '" stroke-width="' + (isWin ? "1.6" : "1.15") + '"/>' +
              '<circle cx="13" cy="17.5" r="2.6" fill="' + dotColor + '"/>' +
              '<text x="21" y="21.5" font-size="11.8" font-weight="650" fill="#090d16">' + esc(lines[0]) + "</text> " +
              '<text x="12" y="38.5" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.3" fill="#64748b">' + esc(lines[1]) + "</text> " +
              '<line x1="10" y1="' + (n.h - 27) + '" x2="' + (n.w - 10) + '" y2="' + (n.h - 27) + '" stroke="#f1f3f8" stroke-width="1"/>' +
              '<rect x="8" y="' + (n.h - 23) + '" width="' + (n.w - 16) + '" height="16.5" rx="4" fill="' + bBg + '"/>' +
              '<text x="13" y="' + (n.h - 11.5) + '" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.4" font-weight="650" fill="' + bFg + '">' + esc(lines[2]) + "</text>" +
            "</g>";
          });
        }

        detailHtml = buildWtOverviewHtml(true);
      } else {
        // Act 4: Vector Agent Team + Knowledge
        if (narrow) {
          function mapWtTeamItem(item, idx) {
            const cp = easeOut((t - (23.8 + idx * 0.08)) / 0.45);
            return {
              name: String(item[0]).replace(/^[✓●○]\s*/, ""),
              tag: item[1],
              desc: item[2],
              dot: item[3] === "#52b788" ? "#0b7550" : (item[3] === "#60a5fa" ? "#1668dc" : (item[3] === "#a78bfa" ? "#6d48c7" : "#5c5a53")),
              opacity: cp,
            };
          }
          const nt = renderNarrowTeamSvg([
            { title: W.tCols[0], items: W.team.slice(0, 4).map(function (it, i) { return mapWtTeamItem(it, i); }) },
            { title: W.tCols[1], items: W.team.slice(4, 7).map(function (it, i) { return mapWtTeamItem(it, i + 4); }) },
            { title: W.tCols[2], items: W.team.slice(7).map(function (it, i) { return mapWtTeamItem(it, i + 7); }) },
          ], "wt");
          out = nt.svg; svgW = nt.w; svgH = nt.h;
        } else {
          const tp = easeOut((t - 23.8) / 0.45);
          out +=
            '<g opacity="' + tp.toFixed(3) + '">' +
              '<text x="20" y="24" font-size="11.8" font-weight="650" fill="#5c5a53">' + esc(W.tCols[0]) + "</text>" +
              '<text x="348" y="24" font-size="11.8" font-weight="650" fill="#5c5a53">' + esc(W.tCols[1]) + "</text>" +
              '<text x="712" y="24" font-size="11.8" font-weight="650" fill="#5c5a53">' + esc(W.tCols[2]) + "</text>" +
            "</g>";

          const coords = [
            [20, 38, 294, 58], [20, 108, 294, 58], [20, 178, 294, 58], [20, 248, 294, 58],
            [348, 42, 326, 66], [348, 126, 326, 66], [348, 210, 326, 66],
            [712, 62, 286, 66], [712, 162, 286, 66],
          ];
          W.team.forEach(function (item, idx) {
            const cp = easeOut((t - (23.8 + idx * 0.08)) / 0.45);
            if (cp <= 0.01) return;
            const xyw = coords[idx];
            if (!xyw) return;
            const cardH = xyw[3];
            const cleanName = String(item[0]).replace(/^[✓●○]\s*/, "");
            const dotCol = item[3] === "#52b788" ? "#0b7550" : (item[3] === "#60a5fa" ? "#1668dc" : (item[3] === "#a78bfa" ? "#6d48c7" : "#5c5a53"));
            const headY = cardH <= 60 ? 20 : 22;
            const lineY = cardH <= 60 ? 28 : 31;
            const descY = cardH <= 60 ? 44 : 48;
            out +=
              '<g opacity="' + cp.toFixed(3) + '" transform="translate(' + xyw[0] + "," + (xyw[1] + (1 - cp) * 7) + ')">' +
                '<rect y="1.6" width="' + xyw[2] + '" height="' + cardH + '" rx="7" fill="#090d16" fill-opacity="0.032"/>' +
                '<rect width="' + xyw[2] + '" height="' + cardH + '" rx="7" fill="#ffffff" stroke="#dce0ea" stroke-width="1.15"/>' +
                '<circle cx="13" cy="' + (headY - 4) + '" r="3" fill="' + dotCol + '"/>' +
                '<text x="22" y="' + headY + '" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11.4" font-weight="650" fill="#090d16">' + esc(cleanName) + "</text>" +
                '<text x="' + (xyw[2] - 12) + '" y="' + headY + '" text-anchor="end" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10" fill="#5c5a53">' + esc(item[1]) + "</text>" +
                '<line x1="10" y1="' + lineY + '" x2="' + (xyw[2] - 10) + '" y2="' + lineY + '" stroke="#f1f3f8" stroke-width="1"/>' +
                '<text x="12" y="' + descY + '" font-size="11.1" fill="#475569">' + esc(item[2]) + "</text>" +
              "</g>";
          });
          out += drawAnimatedEdge(314, 75, 348, 75, "#94a3b8", (t - 24.1) / 0.4, false);
          out += drawAnimatedEdge(674, 75, 712, 95, "#1668dc", (t - 24.2) / 0.4, false);
          out += drawAnimatedEdge(674, 159, 712, 195, "#0d9468", (t - 24.3) / 0.4, false);
        }

        let kHtml = '<div class="kb-list">';
        W.kb.forEach(function (entry, idx) {
          const kp = easeOut((t - (23.9 + idx * 0.25)) / 0.45);
          if (kp > 0.01) {
            kHtml +=
              '<div class="kb-card" style="opacity:' + kp.toFixed(3) + ";transform:translateY(" + ((1 - kp) * 6).toFixed(1) + 'px)">' +
                '<div class="kb-path">knowledge/' + esc(entry[0]) + "</div>" +
                '<div class="kb-text">' + esc(entry[1]) + "</div>" +
              "</div>";
          }
        });
        kHtml += "</div>";
        detailHtml = kHtml;
      }

      setSvgViewBox(svg, svgW, svgH);
      if (out !== lastWtSvgHtml) {
        svg.innerHTML = out;
        lastWtSvgHtml = out;
      }
      if (detailHtml !== lastWtDetailHtml) {
        document.getElementById("wt-detail-box").innerHTML = detailHtml;
        lastWtDetailHtml = detailHtml;
      }
    }

    // Update scrub progress bar & active chapter highlight
    const pct = clamp01(t / WT_DURATION) * 100;
    const fillEl = document.getElementById("wt-progress-fill");
    const trackEl = document.getElementById("wt-progress-track");
    if (fillEl) fillEl.style.width = pct.toFixed(2) + "%";
    if (trackEl) trackEl.setAttribute("aria-valuenow", t.toFixed(1));

    const activeChap = isTerm ? 0 : (t < 15.8 ? 1 : (t < 23.8 ? 2 : 3));
    document.querySelectorAll("#video-chapters .v-chap").forEach(function (b, idx) {
      const isAct = idx === activeChap;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-pressed", String(isAct));
    });
    const vidStage = document.getElementById("video-stage");
    if (vidStage) vidStage.classList.toggle("is-paused", !wtPlaying);
    updateLiveToggleUi();
  }

  function shouldTickWalkthrough() {
    return stageMode === "video" && wtPlaying && wbInView && !document.hidden;
  }

  function stopWalkthroughLoop() {
    if (wtRafId) {
      window.cancelAnimationFrame(wtRafId);
      wtRafId = 0;
    }
    wtLastTs = 0;
  }

  function ensureWalkthroughLoop() {
    if (shouldTickWalkthrough()) {
      if (!wtRafId) {
        wtLastTs = 0;
        wtRafId = window.requestAnimationFrame(tickWalkthrough);
      }
    } else {
      stopWalkthroughLoop();
    }
  }

  // Expose deterministic seek hook for testing and chapter jumps
  window.setWalkthroughTime = function (sec, pause) {
    wtTime = ((Number(sec) || 0) % WT_DURATION + WT_DURATION) % WT_DURATION;
    if (pause === true) wtPlaying = false;
    else if (pause === false) wtPlaying = true;
    wtLastTs = 0;
    renderWalkthroughFrame(wtTime);
    ensureWalkthroughLoop();
  };

  function tickWalkthrough(ts) {
    wtRafId = 0;
    if (!shouldTickWalkthrough()) {
      wtLastTs = 0;
      return;
    }
    if (wtLastTs > 0) {
      const dt = Math.min(0.1, (ts - wtLastTs) / 1000);
      wtTime = (wtTime + dt) % WT_DURATION;
    }
    wtLastTs = ts;
    renderWalkthroughFrame(wtTime);
    if (shouldTickWalkthrough()) {
      wtRafId = window.requestAnimationFrame(tickWalkthrough);
    }
  }

  function syncStaticCopy() {
    const L = COPY[lang];
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    if (L.pageTitle) document.title = L.pageTitle;
    const langBtn = document.getElementById("lang-toggle");
    if (langBtn) {
      langBtn.textContent = lang === "zh" ? "English" : "简体中文";
      langBtn.setAttribute("lang", lang === "zh" ? "en" : "zh-CN");
    }

    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      const k = el.getAttribute("data-i18n");
      if (L[k] !== undefined) el.textContent = L[k];
    });

    const a11yPairs = [
      ["primary-nav", L.a11yPrimaryNav],
      ["wt-progress-track", L.wtProgressLabel],
      ["wx-close", L.closeLabel],
      ["install-methods", L.a11yInstallMethods],
      ["scenario-tabs", L.a11yScenarioTabs],
      ["wt-mobile-view", L.a11yWorkspaceView],
      ["tui-mobile-view", L.a11yWorkspaceView],
      ["wt-upper-tabbar", L.a11yWtViews],
      ["wt-svg", L.a11yWtSvg],
      ["wt-ltabs", L.a11yDetailViews],
      ["upper-tabbar", L.a11yWpViews],
      ["tui-svg", L.a11yTuiSvg],
      ["lower-tabbar", L.a11yDetailViews],
      ["qs-tabs", L.a11yQsTabs],
      ["wx-thumb-btn", L.a11yWxThumb],
    ];
    a11yPairs.forEach(function (pair) {
      const el = document.getElementById(pair[0]);
      if (el && pair[1]) el.setAttribute("aria-label", pair[1]);
    });
    ["wx-thumb-img", "wx-qr-img"].forEach(function (imgId) {
      const img = document.getElementById(imgId);
      if (img && L.wxQrAlt) img.setAttribute("alt", L.wxQrAlt);
    });

    const heroTitleEl = document.getElementById("hero-title");
    if (heroTitleEl && L.heroTitleHtml) {
      heroTitleEl.innerHTML = L.heroTitleHtml;
    }

    const linkPairs = [
      ["link-tr-inf", L.urls.infTask],
      ["link-tr-cpu", L.urls.cpuTask],
      ["nav-docs", L.urls.docsIndex],
      ["nav-docs-mobile", L.urls.docsIndex],
      ["foot-docs", L.urls.docsIndex],
      ["hero-guide-link", L.urls.guide],
      ["link-guide", L.urls.guide],
      ["foot-guide", L.urls.guide],
      ["link-cli", L.urls.cli],
      ["foot-cli", L.urls.cli],
      ["link-wf", L.urls.wf],
      ["foot-wf", L.urls.wf],
      ["link-kb", L.urls.kb],
      ["foot-kb", L.urls.kb],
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
    renderQuickstart();
  }

  function updateLiveToggleUi() {
    const L = COPY[lang];
    const btn = document.getElementById("live-toggle");
    const txt = document.getElementById("live-toggle-text");
    if (!btn || !txt) return;
    if (scenarioIdx !== 0) {
      btn.hidden = true;
      return;
    }
    btn.hidden = false;
    const isActivelyPlaying = stageMode === "video" && wtPlaying;
    btn.classList.toggle("is-live", isActivelyPlaying);
    btn.setAttribute("aria-pressed", String(isActivelyPlaying));
    if (stageMode === "video") {
      txt.textContent = wtPlaying ? L.liveOn : L.livePaused;
    } else {
      txt.textContent = L.liveResume;
    }
  }

  function syncStageMode() {
    const vidStage = document.getElementById("video-stage");
    const tuiStage = document.getElementById("tui-interactive");
    if (stageMode === "video") {
      window.cancelAnimationFrame(curveAnimId);
      vidStage.hidden = false;
      tuiStage.hidden = true;
    } else {
      vidStage.hidden = true;
      tuiStage.hidden = false;
    }
    updateLiveToggleUi();
    ensureWalkthroughLoop();
  }

  function renderScenarioTabs() {
    const wrap = document.getElementById("scenario-tabs");
    wrap.innerHTML = SCENARIOS.map(function (sc, idx) {
      const isAct = idx === scenarioIdx;
      return (
        '<button type="button" class="sc-tab' + (isAct ? " active" : "") + '" role="tab" aria-selected="' + String(isAct) + '" data-sidx="' + idx + '">' +
          esc(sc.tab[lang]) +
        "</button>"
      );
    }).join("");

    wrap.querySelectorAll(".sc-tab").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const idx = Number(btn.getAttribute("data-sidx"));
        window.cancelAnimationFrame(curveAnimId);
        scenarioIdx = idx;
        if (idx === 0) {
          stageMode = "video";
          upperTab = "dag";
          interactiveCurveProg = 1.0;
          wtPlaying = !prefersReducedMotion;
          wtLastTs = 0;
          renderScenarioTabs();
          syncStageMode();
          renderWalkthroughFrame(wtTime);
          return;
        }
        stageMode = "interactive";
        wtPlaying = false;
        interactiveView = "wp";
        selectedNodeId = SCENARIOS[idx].defaultNode;
        upperTab = "dag";
        lowerTab = "overview";
        interactiveCurveProg = 1.0;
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

    const shiftedNodes = sc.nodes.map(function (node) {
      return { id: node.id, x: node.x, y: node.y + yShift, w: node.w, h: node.h };
    });

    let edges = "";
    sc.nodes.forEach(function (n) {
      const parents = n.parents || [];
      const isSynthesis = parents.length > 1;
      const parentsTopDown = parents.slice().sort(function (a, b) {
        return (map[a] ? map[a].y : 0) - (map[b] ? map[b].y : 0);
      });
      parentsTopDown.forEach(function (pid, idx) {
        const p = map[pid];
        if (!p) return;
        const x1 = p.x + p.w;
        const y1 = p.y + yShift + Math.round(p.h / 2);
        const x2 = n.x;
        const obstacles = shiftedNodes.filter(function (o) {
          return o.id !== p.id && o.id !== n.id;
        });
        const blockedSameRow = obstacles.some(function (o) {
          return o.x + o.w > x1 + 8 && o.x < x2 - 8 && y1 >= o.y - 10 && y1 <= o.y + o.h + 10;
        });
        let portRatio = 0.5;
        if (isSynthesis) {
          // If an intermediate node blocks this parent's lane, route below to lower port; otherwise upper port
          portRatio = blockedSameRow ? 0.72 : (idx === 0 ? 0.34 : 0.68);
          if (idx === 1 && parentsTopDown.length === 2) {
            const p0 = map[parentsTopDown[0]];
            const p0x1 = p0 ? p0.x + p0.w : 0;
            const p0y1 = p0 ? p0.y + yShift + Math.round(p0.h / 2) : 0;
            const p0Blocked = obstacles.some(function (o) {
              return o.x + o.w > p0x1 + 8 && o.x < x2 - 8 && p0y1 >= o.y - 10 && p0y1 <= o.y + o.h + 10;
            });
            if (p0Blocked) portRatio = 0.34;
          }
        }
        const y2 = n.y + yShift + Math.round(n.h * portRatio);
        const color =
          isSynthesis ? "#0b7550" :
          n.kind === "mature" ? "#64748b" :
          n.kind === "active" ? "#1668dc" :
          n.kind === "rejected" ? "#dc2626" : "#94a3b8";
        edges += drawEdge(x1, y1, x2, y2, color, n.kind === "retired" || n.kind === "rejected", isSynthesis || n.kind === "active", obstacles);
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
        isWin ? "#0b7550" :
        n.kind === "mature" ? "#0b7550" :
        n.kind === "active" ? "#1d4ed8" :
        n.kind === "rejected" ? "#b91c1c" : "#475569";
      const dotColor =
        isWin ? "#0b7550" :
        n.kind === "mature" ? "#10b981" :
        n.kind === "active" ? "#1668dc" :
        n.kind === "rejected" ? "#dc2626" : "#64748b";
      const lines = n.card[lang];

      nodes +=
        '<g class="g-node" data-nid="' + esc(n.id) + '" tabindex="0" role="button" aria-label="' + esc(nodeAriaLabel(lines)) + '" transform="translate(' + n.x + "," + ny + ')">' +
          '<rect y="1.6" width="' + n.w + '" height="' + n.h + '" rx="7" fill="#090d16" fill-opacity="0.032"/>' +
          (sel ? '<rect x="-2.5" y="-2.5" width="' + (n.w + 5) + '" height="' + (n.h + 5) + '" rx="9" fill="none" stroke="#1668dc" stroke-width="1.35" stroke-opacity="0.32"/>' : "") +
          '<rect class="n-box" width="' + n.w + '" height="' + n.h + '" rx="7" fill="' + bg + '" stroke="' + stroke + '" stroke-width="' + (sel || isWin ? "1.6" : "1.15") + '"' + (n.kind === "rejected" ? ' stroke-dasharray="3.5 2.5"' : "") + "/>" +
          '<circle cx="13" cy="17" r="2.6" fill="' + dotColor + '"/>' +
          '<text x="21" y="21" font-size="11.8" font-weight="650" fill="#090d16">' + esc(lines[0]) + "</text> " +
          '<text x="12" y="38" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.3" fill="#64748b">' + esc(lines[1]) + "</text> " +
          '<line x1="10" y1="' + (n.h - 27) + '" x2="' + (n.w - 10) + '" y2="' + (n.h - 27) + '" stroke="#f1f3f8" stroke-width="1"/>' +
          '<rect x="8" y="' + (n.h - 23) + '" width="' + (n.w - 16) + '" height="16.5" rx="4" fill="' + badgeBg + '"/>' +
          '<text x="13" y="' + (n.h - 11.5) + '" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.4" font-weight="650" fill="' + metricFg + '">' + esc(lines[2]) + "</text>" +
        "</g>";
    });

    return svgDefs("tui") + topWatchdogs + edges + nodes;
  }

  function mapLightTeamDot(hex) {
    if (hex === "#1f6f43") return "#0b7550";
    if (hex === "#1d5fa3") return "#1668dc";
    if (hex === "#5b4699") return "#6d48c7";
    return "#5c5a53";
  }

  function renderTeam(sc) {
    const T = sc.team;
    const cols = T.cols[lang];
    let svg =
      svgDefs("tui") +
      '<text x="20" y="24" font-size="11.6" font-weight="650" fill="#5c5a53">' + esc(cols[0]) + "</text>" +
      '<text x="348" y="24" font-size="11.6" font-weight="650" fill="#5c5a53">' + esc(cols[1]) + "</text>" +
      '<text x="706" y="24" font-size="11.6" font-weight="650" fill="#5c5a53">' + esc(cols[2]) + "</text>";

    function colCards(list, x, w, y0, step) {
      const compact = list.length >= 4;
      const cardH = compact ? 58 : 64;
      const startY = compact ? 38 : y0;
      const pitch = compact ? 70 : step;
      const headY = compact ? 20 : 21.5;
      const lineY = compact ? 28 : 30.5;
      const descY = compact ? 44 : 46.5;
      list.forEach(function (item, idx) {
        const y = startY + idx * pitch;
        const dot = mapLightTeamDot(item[3]);
        const cleanName = String(item[0]).replace(/^[✓●○]\s*/, "");
        svg +=
          '<g transform="translate(' + x + "," + y + ')">' +
            '<rect y="1.6" width="' + w + '" height="' + cardH + '" rx="7" fill="#090d16" fill-opacity="0.032"/>' +
            '<rect width="' + w + '" height="' + cardH + '" rx="7" fill="#ffffff" stroke="#dce0ea" stroke-width="1.15"/>' +
            '<circle cx="13" cy="' + (headY - 4) + '" r="3" fill="' + dot + '"/>' +
            '<text x="22" y="' + headY + '" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11.4" font-weight="650" fill="#090d16">' + esc(cleanName) + "</text>" +
            '<text x="' + (w - 12) + '" y="' + headY + '" text-anchor="end" font-family="JetBrains Mono, ui-monospace, monospace" font-size="10" fill="#5c5a53">' + esc(item[1]) + "</text>" +
            '<line x1="10" y1="' + lineY + '" x2="' + (w - 10) + '" y2="' + lineY + '" stroke="#f1f3f8" stroke-width="1"/>' +
            '<text x="12" y="' + descY + '" font-size="11.1" fill="#475569">' + esc(item[2][lang]) + "</text>" +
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
      lang === "zh" ? "节点 #" + nodeObj.id : "Node #" + nodeObj.id;

    document.querySelectorAll("#lower-tabbar .t-tab").forEach(function (b) {
      const isAct = b.getAttribute("data-lower") === lowerTab;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-selected", String(isAct));
    });

    if (lowerTab === "overview") {
      const colNames = sc.overviewCols[lang];
      const ths = colNames.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("");
      const trs = sc.overviewRows[lang].map(function (r) {
        const best = r[r.length - 1] === true;
        const cells = r.slice(0, -1).map(function (v, cIdx) {
          const s = String(v);
          let cls = "";
          if (s.indexOf("+") !== -1 || s === "PASS" || s === "通过" || s === "VALID" || s === "有效" || (s.indexOf("(-") !== -1 && sc.id === "kaggle")) cls = "c-pos";
          else if (s.indexOf("Reject") !== -1 || s.indexOf("驳回") !== -1 || s.indexOf("leak") !== -1 || s.indexOf("泄漏") !== -1 || s === "Blocked" || s === "已拦截") cls = "c-rej";
          else if (s.indexOf("Not adopted") !== -1 || s.indexOf("未采纳") !== -1 || s.indexOf("Skip") !== -1 || s.indexOf("未跑") !== -1) cls = "c-muted";
          return buildTableCell(s, colNames[cIdx], cls);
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
            '<strong class="node-notes-title">' + esc(nodeObj.title[lang]) + "</strong>" +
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
                '<div class="kb-path">knowledge/' + esc(k[0]) + "</div>" +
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
      return "<tr>" + r.map(function (v, cIdx) { return buildTableCell(v, cols[cIdx], ""); }).join("") + "</tr>";
    }).join("");
    detail.innerHTML =
      '<div class="cost-kpis">' + kpiHtml + "</div>" +
      '<div class="table-wrap"><table class="tui-table tui-table-cost"><thead><tr>' + ths + "</tr></thead><tbody>" + trs + "</tbody></table></div>";
  }

  function syncInteractiveView(sc) {
    const isTerm = interactiveView === "term";
    const wpBtn = document.getElementById("tui-nav-wp");
    const tmBtn = document.getElementById("tui-nav-tm");
    const mobWpBtn = document.getElementById("tui-mob-wp");
    const mobTmBtn = document.getElementById("tui-mob-tm");
    const wpPanel = document.getElementById("tui-wp-panel");
    const tmPanel = document.getElementById("tui-term-panel");
    [wpBtn, mobWpBtn].forEach(function (btn) {
      if (!btn) return;
      btn.classList.toggle("active", !isTerm);
      btn.setAttribute("aria-pressed", String(!isTerm));
    });
    [tmBtn, mobTmBtn].forEach(function (btn) {
      if (!btn) return;
      btn.classList.toggle("active", isTerm);
      btn.setAttribute("aria-pressed", String(isTerm));
    });
    if (wpPanel) {
      wpPanel.hidden = isTerm;
      wpPanel.inert = isTerm;
      wpPanel.setAttribute("aria-hidden", String(isTerm));
    }
    if (tmPanel) {
      tmPanel.hidden = !isTerm;
      tmPanel.inert = !isTerm;
      tmPanel.setAttribute("aria-hidden", String(!isTerm));
    }
    if (sc && sc.terminal) {
      const termData = loc(sc.terminal);
      const cmdEl = document.getElementById("tui-term-cmd");
      const logsEl = document.getElementById("tui-term-logs");
      if (cmdEl && termData) cmdEl.textContent = termData.cmd;
      if (logsEl && termData) {
        logsEl.innerHTML = termData.logs.map(function (line, idx) {
          const cls = idx === termData.logs.length - 1 ? "wt-term-log hi" : "wt-term-log";
          return '<div class="' + cls + '">' + esc(line) + "</div>";
        }).join("");
      }
    }
  }

  function renderWorkbench() {
    const sc = SCENARIOS[scenarioIdx];
    document.getElementById("sb-session").textContent = sc.session;
    const mobSess = document.getElementById("tui-mob-session");
    if (mobSess) mobSess.textContent = sc.session;
    document.getElementById("sb-state").textContent = sc.state[lang];

    document.getElementById("sb-tree").innerHTML = sc.sidebar.map(function (g) {
      const rows = g[1].map(function (m) {
        const dot = m[1] ? '<span class="d-on">●</span>' : '<span class="d-off">◌</span>';
        return '<div class="sb-mem"><span>' + dot + esc(m[0]) + '</span><span class="m-tag">' + esc(trSidebarTag(m[2])) + "</span></div>";
      }).join("");
      return '<div class="sb-grp">▾ ' + esc(trSidebarGroup(g[0])) + "</div>" + rows;
    }).join("");

    function statusColorForCount(label) {
      const s = String(label || "").trim();
      if (s.indexOf("✓") === 0) return "#0b7550";
      if (s.indexOf("●") === 0) return "#1d4ed8";
      if (s.indexOf("✕") === 0) return "#b91c1c";
      return "#475569";
    }
    document.getElementById("mh-counts").innerHTML = sc.counts[lang].map(function (c) {
      return '<span style="color:' + statusColorForCount(c) + '">' + esc(c) + "</span>";
    }).join("");
    document.getElementById("mh-summary").textContent = loc(sc.summary);

    document.querySelectorAll("#upper-tabbar .t-tab").forEach(function (b) {
      const isAct = b.getAttribute("data-upper") === upperTab;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-selected", String(isAct));
    });

    const svg = document.getElementById("tui-svg");
    if (isNarrowViewport()) {
      if (upperTab === "dag") {
        const L = COPY[lang];
        const wds = sc.id !== "rsi" ? [{ text: L.wd1, opacity: 1 }, { text: L.wd2, opacity: 1 }] : [];
        const nNodes = sc.nodes.map(function (n) {
          return {
            id: n.id,
            kind: n.kind,
            lines: n.card[lang],
            isWin: n.id === sc.defaultNode && n.kind === "mature",
            opacity: 1,
            lane: n.kind === "retired" || n.kind === "rejected" || n.y > 160 ? 1 : 0,
          };
        });
        const nEdges = [];
        sc.nodes.forEach(function (n) {
          const parents = n.parents || [];
          const isSynth = parents.length > 1;
          const color =
            isSynth ? "#0b7550" :
            n.kind === "mature" ? "#64748b" :
            n.kind === "active" ? "#1668dc" :
            n.kind === "rejected" ? "#dc2626" : "#94a3b8";
          parents.forEach(function (pid) {
            nEdges.push({
              fromId: pid,
              toId: n.id,
              color: color,
              dashed: n.kind === "retired" || n.kind === "rejected",
              isSynthesis: isSynth,
              opacity: 1,
            });
          });
        });
        const nd = renderNarrowDagSvg(nNodes, nEdges, wds, selectedNodeId, "tui");
        setSvgViewBox(svg, nd.w, nd.h);
        svg.innerHTML = nd.svg;
      } else if (upperTab === "curve") {
        const nr = renderNarrowProgressCurveSvg(sc.id, interactiveCurveProg, selectedNodeId, "tui");
        setSvgViewBox(svg, nr.w, nr.h);
        svg.innerHTML = nr.svg;
      } else {
        const T = sc.team;
        const cols = T.cols[lang];
        function mapScTeam(list) {
          return list.map(function (item) {
            return {
              name: String(item[0]).replace(/^[✓●○]\s*/, ""),
              tag: item[1],
              desc: item[2][lang],
              dot: mapLightTeamDot(item[3]),
              opacity: 1,
            };
          });
        }
        const nt = renderNarrowTeamSvg([
          { title: cols[0], items: mapScTeam(T.c0) },
          { title: cols[1], items: mapScTeam(T.c1) },
          { title: cols[2], items: mapScTeam(T.c2) },
        ], "tui");
        setSvgViewBox(svg, nt.w, nt.h);
        svg.innerHTML = nt.svg;
      }
    } else {
      const dagW = (upperTab === "dag" && sc.viewBoxW) ? sc.viewBoxW : 1000;
      const dagH = (upperTab === "dag" && sc.viewBoxH) ? sc.viewBoxH : 330;
      setSvgViewBox(svg, dagW, dagH);
      svg.innerHTML =
        upperTab === "dag"
          ? renderDag(sc)
          : upperTab === "curve"
            ? renderProgressCurveSvg(sc.id, interactiveCurveProg, selectedNodeId, "tui")
            : renderTeam(sc);
    }

    renderDetailPane(sc);
    syncInteractiveView(sc);
  }

  function animateInteractiveCurve() {
    window.cancelAnimationFrame(curveAnimId);
    if (prefersReducedMotion) {
      interactiveCurveProg = 1.0;
      renderWorkbench();
      return;
    }
    let t0 = 0;
    interactiveCurveProg = 0.08;
    function step(ts) {
      if (!t0) t0 = ts;
      const p = clamp01((ts - t0) / 720);
      interactiveCurveProg = 0.08 + 0.92 * easeOut(p);
      if (upperTab === "curve" && stageMode === "interactive") {
        const sc = SCENARIOS[scenarioIdx];
        const svg = document.getElementById("tui-svg");
        if (svg) {
          if (isNarrowViewport()) {
            const nr = renderNarrowProgressCurveSvg(sc.id, interactiveCurveProg, selectedNodeId, "tui");
            setSvgViewBox(svg, nr.w, nr.h);
            svg.innerHTML = nr.svg;
          } else {
            const dagW = (upperTab === "dag" && sc.viewBoxW) ? sc.viewBoxW : 1000;
      const dagH = (upperTab === "dag" && sc.viewBoxH) ? sc.viewBoxH : 330;
      setSvgViewBox(svg, dagW, dagH);
            svg.innerHTML = renderProgressCurveSvg(sc.id, interactiveCurveProg, selectedNodeId, "tui");
          }
        }
      }
      if (p < 1 && upperTab === "curve" && stageMode === "interactive") {
        curveAnimId = window.requestAnimationFrame(step);
      }
    }
    curveAnimId = window.requestAnimationFrame(step);
  }

  function renderQuickstart(animate) {
    const snip = COPY[lang].snippets[quickKey];
    document.querySelectorAll("#qs-tabs .q-tab").forEach(function (b) {
      const isAct = b.getAttribute("data-q") === quickKey;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-selected", String(isAct));
    });
    document.getElementById("qs-summary").textContent = snip.summary;
    const codeEl = document.getElementById("qs-code");
    codeEl.innerHTML = highlightShell(snip.code);
    if (animate && !prefersReducedMotion && codeEl.parentElement) {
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
        const isAct = b === btn;
        b.classList.toggle("active", isAct);
        b.setAttribute("aria-selected", String(isAct));
      });
      document.getElementById("hero-cmd").textContent = INSTALL_MAP[installKey];
    });
  });

  document.getElementById("hero-copy").addEventListener("click", function (e) {
    copyToClipboard(INSTALL_MAP[installKey], e.currentTarget);
  });

  document.querySelectorAll("#upper-tabbar .t-tab").forEach(function (btn) {
    btn.addEventListener("click", function () {
      window.cancelAnimationFrame(curveAnimId);
      upperTab = btn.getAttribute("data-upper");
      if (upperTab === "curve") {
        interactiveCurveProg = prefersReducedMotion ? 1.0 : 0.08;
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
      lowerTab = btn.getAttribute("data-lower");
      renderDetailPane(SCENARIOS[scenarioIdx]);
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

  // Clickable controls inside live walkthrough (pause auto-play on manual tab/nav clicks on fully settled frames)
  [["wt-utab-exp", 18.0], ["wt-utab-curve", 23.0], ["wt-utab-team", 26.2]].forEach(function (pair) {
    const el = document.getElementById(pair[0]);
    if (el) {
      el.addEventListener("click", function () {
        wtTime = pair[1];
        wtPlaying = false;
        wtLastTs = 0;
        renderWalkthroughFrame(wtTime);
        ensureWalkthroughLoop();
      });
    }
  });

  ["wt-nav-wp", "wt-mob-wp"].forEach(function (id) {
    const btn = document.getElementById(id);
    if (!btn) return;
    btn.addEventListener("click", function () {
      if (wtTime < WT_TERM_SWAP) wtTime = 18.0;
      wtPlaying = false;
      wtLastTs = 0;
      renderWalkthroughFrame(wtTime);
      ensureWalkthroughLoop();
    });
  });
  ["wt-nav-tm", "wt-mob-tm"].forEach(function (id) {
    const btn = document.getElementById(id);
    if (!btn) return;
    btn.addEventListener("click", function () {
      wtTime = 4.8;
      wtPlaying = false;
      wtLastTs = 0;
      renderWalkthroughFrame(wtTime);
      ensureWalkthroughLoop();
    });
  });

  // Clickable Work progress / Terminal sidebar & mobile switcher inside interactive workbench
  ["tui-nav-wp", "tui-mob-wp"].forEach(function (id) {
    const btn = document.getElementById(id);
    if (!btn) return;
    btn.addEventListener("click", function () {
      interactiveView = "wp";
      syncInteractiveView(SCENARIOS[scenarioIdx]);
    });
  });
  ["tui-nav-tm", "tui-mob-tm"].forEach(function (id) {
    const btn = document.getElementById(id);
    if (!btn) return;
    btn.addEventListener("click", function () {
      interactiveView = "term";
      syncInteractiveView(SCENARIOS[scenarioIdx]);
    });
  });

  const tuiSvgEl = document.getElementById("tui-svg");
  if (tuiSvgEl) {
    function activateInteractiveNode(nid, restoreFocus) {
      if (nid === null || nid === undefined) return;
      window.cancelAnimationFrame(curveAnimId);
      selectedNodeId = nid;
      lowerTab = "node";
      interactiveCurveProg = 1.0;
      renderWorkbench();
      if (restoreFocus) {
        const nextNode = tuiSvgEl.querySelector('.g-node[data-nid="' + String(nid).replace(/"/g, "") + '"]');
        if (nextNode && typeof nextNode.focus === "function") nextNode.focus();
      }
    }
    tuiSvgEl.addEventListener("focusin", function (ev) {
      if (upperTab === "curve" && interactiveCurveProg < 1) {
        const nodeEl = ev.target && ev.target.closest ? ev.target.closest(".g-node") : null;
        const focusedNid = nodeEl ? nodeEl.getAttribute("data-nid") : null;
        window.cancelAnimationFrame(curveAnimId);
        curveAnimId = 0;
        interactiveCurveProg = 1.0;
        if (isNarrowViewport()) {
          const nr = renderNarrowProgressCurveSvg(SCENARIOS[scenarioIdx].id, 1.0, selectedNodeId, "tui");
          setSvgViewBox(tuiSvgEl, nr.w, nr.h);
          tuiSvgEl.innerHTML = nr.svg;
        } else {
          setSvgViewBox(tuiSvgEl, 1000, 330);
          tuiSvgEl.innerHTML = renderProgressCurveSvg(SCENARIOS[scenarioIdx].id, 1.0, selectedNodeId, "tui");
        }
        if (focusedNid !== null) {
          const nextNode = tuiSvgEl.querySelector('.g-node[data-nid="' + String(focusedNid).replace(/"/g, "") + '"]');
          if (nextNode && typeof nextNode.focus === "function") nextNode.focus();
        }
      }
    });
    tuiSvgEl.addEventListener("click", function (ev) {
      const nodeEl = ev.target && ev.target.closest ? ev.target.closest(".g-node") : null;
      if (!nodeEl) return;
      activateInteractiveNode(nodeEl.getAttribute("data-nid"), false);
    });
    tuiSvgEl.addEventListener("keydown", function (ev) {
      if (ev.key !== "Enter" && ev.key !== " ") return;
      const nodeEl = ev.target && ev.target.closest ? ev.target.closest(".g-node") : null;
      if (!nodeEl) return;
      ev.preventDefault();
      activateInteractiveNode(nodeEl.getAttribute("data-nid"), true);
    });
  }

  function currentWalkthroughUpperTab() {
    if (wtTime >= 23.8) return "team";
    if (wtTime >= 20.2) return "curve";
    return "dag";
  }

  function enterInteractiveFromWalkthrough(targetNodeId, targetLower) {
    window.cancelAnimationFrame(curveAnimId);
    wtPlaying = false;
    stopWalkthroughLoop();
    stageMode = "interactive";
    scenarioIdx = 0;
    interactiveView = "wp";
    selectedNodeId = targetNodeId;
    upperTab = currentWalkthroughUpperTab();
    lowerTab = targetLower;
    interactiveCurveProg = 1.0;
    renderScenarioTabs();
    syncStageMode();
    renderWorkbench();
  }

  const wtSvgEl = document.getElementById("wt-svg");
  if (wtSvgEl) {
    wtSvgEl.addEventListener("focusin", function (ev) {
      const nodeEl = ev.target && ev.target.closest ? ev.target.closest(".g-node") : null;
      if (nodeEl && wtPlaying) {
        wtPlaying = false;
        stopWalkthroughLoop();
        const vidStage = document.getElementById("video-stage");
        if (vidStage) vidStage.classList.add("is-paused");
        updateLiveToggleUi();
      }
    });
    wtSvgEl.addEventListener("pointerdown", function (ev) {
      const nodeEl = ev.target && ev.target.closest ? ev.target.closest(".g-node") : null;
      wtDownNid = nodeEl ? nodeEl.getAttribute("data-nid") : null;
    });
    wtSvgEl.addEventListener("click", function (ev) {
      const nodeEl = ev.target && ev.target.closest ? ev.target.closest(".g-node") : null;
      const nid = nodeEl ? nodeEl.getAttribute("data-nid") : wtDownNid;
      wtDownNid = null;
      if (nid === null || nid === undefined) return;
      enterInteractiveFromWalkthrough(nid, "node");
    });
    wtSvgEl.addEventListener("keydown", function (ev) {
      if (ev.key !== "Enter" && ev.key !== " ") return;
      const nodeEl = ev.target && ev.target.closest ? ev.target.closest(".g-node") : null;
      if (!nodeEl) return;
      ev.preventDefault();
      const nid = nodeEl.getAttribute("data-nid");
      if (nid === null || nid === undefined) return;
      enterInteractiveFromWalkthrough(nid, "node");
      if (tuiSvgEl) {
        const nextNode = tuiSvgEl.querySelector('.g-node[data-nid="' + String(nid).replace(/"/g, "") + '"]');
        if (nextNode && typeof nextNode.focus === "function") nextNode.focus();
      }
    });
  }

  const wtLowerTabsEl = document.getElementById("wt-ltabs");
  if (wtLowerTabsEl) {
    wtLowerTabsEl.addEventListener("click", function (ev) {
      const tabEl = ev.target && ev.target.closest ? ev.target.closest("[data-wt-lower]") : null;
      if (!tabEl) return;
      const targetLower = tabEl.getAttribute("data-wt-lower");
      const activeNid = wtTime < 10.4 ? "0" : (wtTime < 11.8 ? "13" : (wtTime < 13.4 ? "87" : (wtTime < 15.8 ? "217" : SCENARIOS[0].defaultNode)));
      enterInteractiveFromWalkthrough(activeNid, targetLower);
      const nextTab = document.querySelector('#lower-tabbar [data-lower="' + String(targetLower).replace(/"/g, "") + '"]');
      if (ev.detail === 0 && nextTab && typeof nextTab.focus === "function") nextTab.focus();
    });
  }

  function jumpToScenarioById(scId, targetUpper) {
    const idx = SCENARIOS.findIndex(function (s) { return s.id === scId; });
    if (idx < 0) return;
    window.cancelAnimationFrame(curveAnimId);
    wtPlaying = false;
    stopWalkthroughLoop();
    stageMode = "interactive";
    scenarioIdx = idx;
    interactiveView = "wp";
    selectedNodeId = SCENARIOS[idx].defaultNode;
    upperTab = targetUpper || "dag";
    lowerTab = "overview";
    interactiveCurveProg = upperTab === "curve" && !prefersReducedMotion ? 0.08 : 1.0;
    renderScenarioTabs();
    syncStageMode();
    renderWorkbench();
    if (upperTab === "curve") animateInteractiveCurve();
    const wb = document.getElementById("workbench");
    if (wb) wb.scrollIntoView({ behavior: prefersReducedMotion ? "auto" : "smooth", block: "start" });
  }

  document.querySelectorAll("[data-jump-sc]").forEach(function (link) {
    link.addEventListener("click", function (ev) {
      ev.preventDefault();
      jumpToScenarioById(link.getAttribute("data-jump-sc"), link.getAttribute("data-jump-tab"));
    });
  });

  const wxDialog = document.getElementById("wechat-modal");
  const wxClose = document.getElementById("wx-close");
  function closeWechatModal() {
    if (!wxDialog) return;
    if (typeof wxDialog.close === "function") wxDialog.close();
    else wxDialog.removeAttribute("open");
  }
  document.querySelectorAll("[data-wechat-open]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      if (!wxDialog) return;
      if (typeof wxDialog.showModal === "function" && !wxDialog.open) wxDialog.showModal();
      else wxDialog.setAttribute("open", "open");
    });
  });
  if (wxClose && wxDialog) {
    wxClose.addEventListener("click", closeWechatModal);
  }
  if (wxDialog) {
    wxDialog.addEventListener("click", function (ev) {
      if (ev.target === wxDialog) closeWechatModal();
    });
  }

  // Live Toggle, Chapter & Scrub Controls
  (function () {
    const liveToggle = document.getElementById("live-toggle");
    const trackEl = document.getElementById("wt-progress-track");
    const chaps = Array.prototype.slice.call(document.querySelectorAll("#video-chapters .v-chap"));

    const settledChapTimes = [4.8, 13.5, 18.0, 26.2];
    chaps.forEach(function (btn, idx) {
      btn.addEventListener("click", function () {
        if (prefersReducedMotion) {
          wtTime = settledChapTimes[idx] || 0;
          wtPlaying = false;
        } else {
          wtTime = Number(btn.getAttribute("data-vtime")) || 0;
          wtPlaying = true;
        }
        wtLastTs = 0;
        renderWalkthroughFrame(wtTime);
        ensureWalkthroughLoop();
      });
    });

    if (liveToggle) {
      liveToggle.addEventListener("click", function () {
        if (stageMode === "interactive") {
          stageMode = "video";
          wtPlaying = true;
          wtLastTs = 0;
          syncStageMode();
          renderWalkthroughFrame(wtTime);
          return;
        }
        wtPlaying = !wtPlaying;
        wtLastTs = 0;
        renderWalkthroughFrame(wtTime);
        ensureWalkthroughLoop();
      });
    }

    if (trackEl) {
      trackEl.addEventListener("click", function (ev) {
        const rect = trackEl.getBoundingClientRect();
        if (rect.width > 0) {
          wtTime = clamp01((ev.clientX - rect.left) / rect.width) * WT_DURATION;
          wtPlaying = false;
          wtLastTs = 0;
          renderWalkthroughFrame(wtTime);
          ensureWalkthroughLoop();
        }
      });
    }
  })();

  syncStaticCopy();
  if (narrowMq) {
    const onViewportChange = function () {
      lastWtSvgHtml = "";
      lastWtDetailHtml = "";
      renderWalkthroughFrame(wtTime);
      renderWorkbench();
    };
    if (typeof narrowMq.addEventListener === "function") narrowMq.addEventListener("change", onViewportChange);
    else if (typeof narrowMq.addListener === "function") narrowMq.addListener(onViewportChange);
  }
  if ("IntersectionObserver" in window) {
    const wbEl = document.getElementById("workbench");
    if (wbEl) {
      const wbObs = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            wbInView = entry.isIntersecting;
            ensureWalkthroughLoop();
          });
        },
        { threshold: 0.01 }
      );
      wbObs.observe(wbEl);
    }
  }
  document.addEventListener("visibilitychange", ensureWalkthroughLoop);
  ensureWalkthroughLoop();
})();
