/* MetalSci docs: theme, navigation, copy buttons, table-of-contents tracking and search.
   No dependencies. Everything degrades to plain links without JavaScript. */
(function () {
  "use strict";
  var root = (document.querySelector('meta[name="site-root"]') || {}).content || "./";
  var doc = document.documentElement;

  /* ---------- theme ---------- */
  var themeBtn = document.querySelector(".theme-btn");
  var mq = window.matchMedia("(prefers-color-scheme: dark)");
  function effectiveTheme() { return doc.dataset.theme || (mq.matches ? "dark" : "light"); }
  function syncThemeLabel() {
    if (!themeBtn) return;
    var next = effectiveTheme() === "dark" ? "light" : "dark";
    themeBtn.setAttribute("aria-label", "Switch to " + next + " theme");
    themeBtn.title = "Switch to " + next + " theme";
  }
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var next = effectiveTheme() === "dark" ? "light" : "dark";
      doc.dataset.theme = next;
      syncThemeLabel();
      try { localStorage.setItem("metalsci-theme", next); }
      catch { themeBtn.title += " (preference not saved)"; }
    });
    if (mq.addEventListener) mq.addEventListener("change", syncThemeLabel);
    syncThemeLabel();
  }

  /* ---------- mobile navigation ---------- */
  var menuBtn = document.querySelector(".menu-btn");
  var scrim = document.querySelector(".scrim");
  var sidebar = document.getElementById("sidebar");
  function setNav(open) {
    document.body.classList.toggle("nav-open", open);
    menuBtn.setAttribute("aria-expanded", String(open));
    menuBtn.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
    scrim.hidden = !open;
    document.querySelector("main").inert = open;
    document.querySelector(".toc-col").inert = open;
    if (open) {
      var cur = sidebar.querySelector('[aria-current="page"]') || sidebar.querySelector("a");
      if (cur) cur.focus();
    }
  }
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", function () { setNav(!document.body.classList.contains("nav-open")); });
    scrim.addEventListener("click", function () { setNav(false); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && document.body.classList.contains("nav-open")) { setNav(false); menuBtn.focus(); }
    });
    window.matchMedia("(min-width: 901px)").addEventListener("change", function (e) { if (e.matches) setNav(false); });
  }

  /* ---------- tables scroll horizontally on small screens ---------- */
  document.querySelectorAll(".prose table").forEach(function (t, i) {
    if (t.parentElement.classList.contains("table-wrap")) return;
    var w = document.createElement("div");
    w.className = "table-wrap";
    w.tabIndex = 0;
    w.setAttribute("role", "region");
    w.setAttribute("aria-label", t.getAttribute("aria-label") || "Table " + (i + 1));
    t.parentNode.insertBefore(w, t);
    w.appendChild(t);
  });

  /* ---------- copy ---------- */
  function copyText(text, btn) {
    function done(copied) {
      var old = btn.textContent;
      btn.textContent = copied ? "Copied" : "Copy failed";
      btn.toggleAttribute("data-copied", copied);
      setTimeout(function () { btn.textContent = old; btn.removeAttribute("data-copied"); }, 1600);
    }
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(fallback(text)); });
    } else { done(fallback(text)); }
  }
  function fallback(text) {
    var ta = document.createElement("textarea");
    ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    try { return document.execCommand("copy"); }
    catch { return false; }
    finally { ta.remove(); }
  }
  document.querySelectorAll(".code").forEach(function (block) {
    var head = block.querySelector(".code-head");
    var code = block.querySelector("pre code");
    if (!head || !code) return;
    var b = document.createElement("button");
    b.type = "button"; b.className = "copy-btn"; b.textContent = "Copy";
    var what = block.dataset.lang === "text" ? "output" : "code";
    b.setAttribute("aria-label", "Copy " + what + " to clipboard");
    b.addEventListener("click", function () { copyText(code.textContent, b); });
    head.appendChild(b);
  });
  document.querySelectorAll("[data-copy-target]").forEach(function (b) {
    b.addEventListener("click", function () {
      var el = document.getElementById(b.dataset.copyTarget);
      var code = el && el.querySelector("pre code");
      if (code) copyText(code.textContent, b);
    });
  });

  /* ---------- table of contents scrollspy ---------- */
  document.querySelectorAll('.mobile-toc a').forEach(function (a) {
    a.addEventListener('click', function () { a.closest('details').open = false; });
  });
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll(".toc-col .toc a"));
  if (tocLinks.length && "IntersectionObserver" in window) {
    var byId = {};
    tocLinks.forEach(function (a) { byId[a.getAttribute("href").slice(1)] = a; });
    var io = new IntersectionObserver(function () {
      var heads = Object.keys(byId).map(function (id) { return document.getElementById(id); }).filter(Boolean);
      var current = null;
      for (var i = 0; i < heads.length; i++) {
        if (heads[i].getBoundingClientRect().top < window.innerHeight * 0.35) current = heads[i].id;
      }
      tocLinks.forEach(function (a) { a.classList.remove("active"); a.removeAttribute("aria-current"); });
      if (current && byId[current]) { byId[current].classList.add("active"); byId[current].setAttribute("aria-current", "location"); }
    }, { rootMargin: "0px 0px -60% 0px" });
    Object.keys(byId).forEach(function (id) { var h = document.getElementById(id); if (h) io.observe(h); });
  }

  /* ---------- search ---------- */
  var dlg = document.getElementById("search");
  var input = document.getElementById("search-input");
  var list = document.getElementById("search-results");
  var status = dlg && dlg.querySelector(".search-status");
  var openBtn = document.querySelector(".search-btn");
  var index = null, loading = false, sel = -1, results = [], lastFocus = null;

  function loadIndex(cb) {
    if (index) return cb();
    if (window.__METALSCI_SEARCH__) { index = window.__METALSCI_SEARCH__; return cb(); }
    if (loading) return;
    loading = true;
    status.textContent = "Loading search index…";
    var s = document.createElement("script");
    s.src = root + "search-index.js";
    s.onload = function () { index = window.__METALSCI_SEARCH__ || []; loading = false; cb(); };
    s.onerror = function () { loading = false; status.textContent = "The search index could not be loaded."; };
    document.head.appendChild(s);
  }
  function terms(q) { return q.toLowerCase().replace(/\bms\./g, "metalsci.").replace(/\(\)/g, "").split(/[\s,]+/).filter(function (t) { return t.length > 0; }); }
  function markedSpan(cls, text, ts) {
    var out = document.createElement("span");
    out.className = cls;
    var lower = text.toLowerCase(), pos = 0;
    while (pos < text.length) {
      var start = text.length, length = 0;
      ts.forEach(function (term) {
        var at = lower.indexOf(term, pos);
        if (at >= 0 && (at < start || (at === start && term.length > length))) {
          start = at; length = term.length;
        }
      });
      out.append(text.slice(pos, start));
      if (!length) break;
      var mark = document.createElement("mark");
      mark.textContent = text.slice(start, start + length);
      out.append(mark);
      pos = start + length;
    }
    return out;
  }
  function snippet(text, ts) {
    var lo = text.toLowerCase(), at = -1;
    for (var i = 0; i < ts.length && at < 0; i++) at = lo.indexOf(ts[i]);
    if (at < 0) return text.slice(0, 150);
    var start = Math.max(0, at - 50);
    return (start ? "…" : "") + text.slice(start, start + 170) + (start + 170 < text.length ? "…" : "");
  }
  function search(q) {
    var qualified = q.replace(/^ms\./, "metalsci.").replace(/\(\)$/, "");
    var ts = terms(q);
    if (!ts.length) return [];
    var scored = [];
    index.forEach(function (e) {
      var t = e.t.toLowerCase(), h = e.h.toLowerCase(), x = e.x.toLowerCase(), score = 0;
      for (var i = 0; i < ts.length; i++) {
        var term = ts[i], s = 0;
        if (h === term) s += 100;
        else if (h.endsWith("." + term)) s += 50;
        if (t === term && !h) s += 80;
        if (t.indexOf(term) >= 0) s += 6;
        if (h.indexOf(term) >= 0) s += 8;
        if (x.indexOf(term) >= 0) s += 1 + Math.min(3, x.split(term).length - 2);
        if (!s) return; // every term must match somewhere
        score += s;
      }
      if (e.h === qualified) score += 120;
      if (!e.h) score += 1;
      scored.push({ e: e, s: score });
    });
    scored.sort(function (a, b) { return b.s - a.s; });
    return scored.map(function (r) { return r.e; });
  }
  function render() {
    var q = input.value.trim();
    var ts = terms(q);
    results = q ? search(q) : [];
    sel = results.length ? 0 : -1;
    var rows = document.createDocumentFragment();
    results.forEach(function (e, i) {
      var item = document.createElement("li");
      item.id = "sr-" + i;
      item.setAttribute("role", "option");
      item.setAttribute("aria-selected", String(i === sel));
      var link = document.createElement("a");
      link.href = root + e.u;
      link.tabIndex = -1;
      var title = markedSpan("r-title", e.h || e.t, ts);
      if (e.h) {
        var page = document.createElement("span");
        page.className = "r-page";
        page.textContent = "· " + e.t;
        title.append(" ", page);
      }
      link.append(title, markedSpan("r-snip", snippet(e.x, ts), ts));
      item.append(link);
      rows.append(item);
    });
    list.replaceChildren(rows);
    list.scrollTop = 0;
    input.setAttribute("aria-expanded", String(results.length > 0));
    if (sel >= 0) input.setAttribute("aria-activedescendant", "sr-0"); else input.removeAttribute("aria-activedescendant");
    status.textContent = !q ? "Type to search. ↑ ↓ to move, Enter to open." :
      results.length ? results.length + " result" + (results.length === 1 ? "" : "s") : "No results for “" + q + "”.";
  }
  function move(d) {
    if (!results.length) return;
    var items = list.children;
    items[sel].setAttribute("aria-selected", "false");
    sel = (sel + d + results.length) % results.length;
    items[sel].setAttribute("aria-selected", "true");
    input.setAttribute("aria-activedescendant", "sr-" + sel);
    items[sel].scrollIntoView({ block: "nearest" });
  }
  function openSearch() {
    if (!dlg || dlg.open) return;
    lastFocus = document.body.classList.contains("nav-open") ? menuBtn : document.activeElement;
    if (document.body.classList.contains("nav-open")) setNav(false);
    dlg.showModal();
    input.focus();
    input.select();
    loadIndex(render);
  }
  if (dlg) {
    openBtn.addEventListener("click", openSearch);
    input.addEventListener("input", function () { if (index) render(); });
    input.addEventListener("keydown", function (e) {
      // A non-empty type=search input would otherwise swallow the first Escape.
      if (e.key === "Escape") { e.preventDefault(); dlg.close(); }
      else if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
      else if (e.key === "Enter") {
        e.preventDefault();
        if (sel >= 0) { var a = list.children[sel].querySelector("a"); dlg.close(); location.href = a.href; }
      }
    });
    list.addEventListener("click", function (e) { if (e.target.closest("a")) dlg.close(); });
    dlg.addEventListener("click", function (e) { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener("close", function () { if (lastFocus && lastFocus.focus) lastFocus.focus(); });
    document.addEventListener("keydown", function (e) {
      var tag = (e.target.tagName || "").toLowerCase();
      var typing = tag === "input" || tag === "textarea" || e.target.isContentEditable;
      if ((e.key === "/" && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k")) {
        e.preventDefault();
        openSearch();
      }
    });
  }
})();
