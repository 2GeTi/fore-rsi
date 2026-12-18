/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
 *
 * Interactive controller for the ForeRSI documentation portal:
 * - Code block & full-page Markdown clipboard copy (fixed-width buttons, zero jitter)
 * - Right-hand Table of Contents live scroll-spy
 * - Instant client-side full-text search modal (Cmd+K / Ctrl+K / /)
 * - Language preference persistence & mobile sidebar drawer
 */

(function () {
  "use strict";

  const meta = window.FORERSI_DOC_META || {
    lang: "en",
    rootPrefix: "../",
    searchUrl: "search-en.json",
    copyLabel: "Copy",
    copiedLabel: "Copied",
    copyMdLabel: "Copy Markdown",
    copiedMdLabel: "Copied Markdown",
    emptySearch: "No matching documentation sections found.",
  };

  try {
    localStorage.setItem("forersi_lang", meta.lang);
  } catch (_) {}

  function esc(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  const flashTimers = new WeakMap();

  function flashButton(btn, activeText, idleText) {
    const prevTimer = flashTimers.get(btn);
    if (prevTimer) window.clearTimeout(prevTimer);
    btn.textContent = activeText;
    flashTimers.set(btn, window.setTimeout(function () {
      flashTimers.delete(btn);
      btn.textContent = idleText;
    }, 1400));
  }

  /* 1. Code Block Copy & Copy Full Markdown */
  document.querySelectorAll(".code-copy-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const card = btn.closest(".code-card");
      const code = card ? card.querySelector("pre code") : null;
      if (!code || !navigator.clipboard) return;
      navigator.clipboard.writeText(code.textContent || "").then(function () {
        flashButton(btn, meta.copiedLabel, meta.copyLabel);
      });
    });
  });

  const copyMdBtn = document.getElementById("copy-md-btn");
  if (copyMdBtn && meta.rawMarkdown) {
    copyMdBtn.addEventListener("click", function () {
      if (!navigator.clipboard) return;
      navigator.clipboard.writeText(meta.rawMarkdown).then(function () {
        flashButton(copyMdBtn, meta.copiedMdLabel, meta.copyMdLabel);
      });
    });
  }

  /* 2. Mobile Navigation Drawer */
  const menuBtn = document.getElementById("mobile-menu-btn");
  const sidebar = document.getElementById("docs-sidebar");
  if (menuBtn && sidebar) {
    function syncMenuExpanded() {
      menuBtn.setAttribute("aria-expanded", String(sidebar.classList.contains("open")));
    }
    menuBtn.addEventListener("click", function () {
      sidebar.classList.toggle("open");
      syncMenuExpanded();
    });
    document.addEventListener("click", function (e) {
      if (
        sidebar.classList.contains("open") &&
        !sidebar.contains(e.target) &&
        !menuBtn.contains(e.target)
      ) {
        sidebar.classList.remove("open");
        syncMenuExpanded();
      }
    });
  }

  /* 3. Table of Contents Scroll-Spy */
  const tocLinks = Array.prototype.slice.call(document.querySelectorAll(".toc-list a"));
  if (tocLinks.length > 0) {
    const headings = tocLinks
      .map(function (a) {
        const id = decodeURIComponent((a.getAttribute("href") || "").replace(/^#/, ""));
        return id ? document.getElementById(id) : null;
      })
      .filter(Boolean);

    function syncToc() {
      let currentId = headings[0] ? headings[0].id : "";
      const threshold = 110;
      for (let i = 0; i < headings.length; i++) {
        if (headings[i].getBoundingClientRect().top <= threshold) {
          currentId = headings[i].id;
        } else {
          break;
        }
      }
      tocLinks.forEach(function (a) {
        const target = decodeURIComponent((a.getAttribute("href") || "").replace(/^#/, ""));
        a.classList.toggle("active", target === currentId);
      });
    }

    window.addEventListener("scroll", syncToc, { passive: true });
    syncToc();
  }

  /* 4. Instant Full-Text Search Modal (Cmd+K / Ctrl+K / /) */
  const backdrop = document.getElementById("search-backdrop");
  const trigger = document.getElementById("search-trigger");
  const input = document.getElementById("search-input");
  const resultsBox = document.getElementById("search-results");
  const docsTopbar = document.querySelector(".docs-topbar");
  const docsShell = document.querySelector(".docs-shell");
  let indexCache = null;
  let lastFocusedEl = null;

  function ensureIndex() {
    if (indexCache) return Promise.resolve(indexCache);
    return fetch(meta.searchUrl)
      .then(function (r) { return r.json(); })
      .then(function (data) {
        indexCache = Array.isArray(data) ? data : [];
        return indexCache;
      })
      .catch(function () {
        indexCache = [];
        return indexCache;
      });
  }

  function renderHits(query, items) {
    const q = query.trim().toLowerCase();
    const matches = (q
      ? items.filter(function (it) {
          return (
            it.title.toLowerCase().indexOf(q) !== -1 ||
            it.section.toLowerCase().indexOf(q) !== -1 ||
            it.text.toLowerCase().indexOf(q) !== -1
          );
        })
      : items
    ).slice(0, 14);

    if (matches.length === 0) {
      resultsBox.innerHTML = '<div class="search-empty">' + esc(meta.emptySearch) + "</div>";
      return;
    }

    resultsBox.innerHTML = matches
      .map(function (it, idx) {
        const href = meta.rootPrefix + it.url;
        const label = it.section && it.section !== it.title ? it.title + " / " + it.section : it.title;
        return (
          '<a class="search-hit' + (idx === 0 ? " focused" : "") + '" href="' + esc(href) + '">' +
            '<div class="search-hit-title">' +
              esc(label) +
              '<span class="search-hit-crumb">' + esc(it.group) + "</span>" +
            "</div>" +
            '<div class="search-hit-snip">' + esc(it.text) + "</div>" +
          "</a>"
        );
      })
      .join("");

    resultsBox.querySelectorAll(".search-hit").forEach(function (a) {
      a.addEventListener("click", function () {
        closeSearch();
      });
    });
  }

  function openSearch() {
    if (!backdrop || !input) return;
    if (backdrop.hidden) {
      lastFocusedEl = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    }
    backdrop.hidden = false;
    if (docsTopbar) docsTopbar.inert = true;
    if (docsShell) docsShell.inert = true;
    input.value = "";
    input.focus();
    ensureIndex().then(function (items) {
      if (!backdrop.hidden) {
        renderHits(input.value, items);
      }
    });
  }

  function closeSearch() {
    if (!backdrop || backdrop.hidden) return;
    backdrop.hidden = true;
    if (docsTopbar) docsTopbar.inert = false;
    if (docsShell) docsShell.inert = false;
    const restoreTarget = lastFocusedEl && lastFocusedEl.isConnected ? lastFocusedEl : trigger;
    lastFocusedEl = null;
    if (restoreTarget && typeof restoreTarget.focus === "function") {
      restoreTarget.focus();
    }
  }

  if (trigger) {
    trigger.addEventListener("click", openSearch);
  }
  if (backdrop) {
    backdrop.addEventListener("click", function (e) {
      if (e.target === backdrop) closeSearch();
    });
  }
  if (input) {
    input.addEventListener("input", function () {
      ensureIndex().then(function (items) {
        renderHits(input.value, items);
      });
    });
    input.addEventListener("keydown", function (e) {
      if (e.key === "Escape") {
        closeSearch();
      } else if (e.key === "Enter") {
        const first = resultsBox.querySelector(".search-hit");
        if (first) window.location.href = first.getAttribute("href");
      }
    });
  }

  document.addEventListener("keydown", function (e) {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (backdrop && !backdrop.hidden) closeSearch();
      else openSearch();
    } else if (
      e.key === "/" &&
      backdrop &&
      backdrop.hidden &&
      !/^(INPUT|TEXTAREA)$/.test((document.activeElement && document.activeElement.tagName) || "")
    ) {
      e.preventDefault();
      openSearch();
    } else if (e.key === "Escape" && backdrop && !backdrop.hidden) {
      closeSearch();
    }
  });
})();
