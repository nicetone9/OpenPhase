/* OpenPhase site: theme and navigation helpers shared by every page (the shell, and the pages it embeds). */
(function () {
  var root = document.documentElement, KEY = "openphase-theme";
  var embedded = window.self !== window.top;
  if (embedded) root.classList.add("embed");
  var SITE_ROOT = document.currentScript ? document.currentScript.src.replace(/assets\/site\.js.*$/, "") : "./";   // the shell's folder

  function sysTheme() { return window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"; }
  function stored() { try { var v = localStorage.getItem(KEY); return v === "light" || v === "dark" ? v : null; } catch (e) { return null; } }
  function setTheme(t, save) {
    root.setAttribute("data-theme", t);
    if (save) { try { localStorage.setItem(KEY, t); } catch (e) {} }
    window.dispatchEvent(new CustomEvent("openphase-theme", { detail: t }));
  }
  setTheme(stored() || sysTheme(), false);

  // the shell tells embedded pages when the theme changes
  window.addEventListener("message", function (e) {
    var d = e.data;
    if (d && d.openphase === "theme" && (d.theme === "light" || d.theme === "dark")) setTheme(d.theme, false);
  });

  // an embedded page reports its content height, so that the shell can size the frame (pages that fill the frame do not need this)
  if (embedded) {
    var lastH = 0;
    var report = function () {
      var h = Math.ceil(document.documentElement.getBoundingClientRect().height);
      if (h !== lastH) { lastH = h; parent.postMessage({ openphase: "height", h: h }, "*"); }
    };
    window.addEventListener("load", report);
    window.addEventListener("resize", report);
    if (window.ResizeObserver) document.addEventListener("DOMContentLoaded", function () { new ResizeObserver(report).observe(document.body); });
  }

  window.OP = {
    embedded: embedded,
    theme: function () { return root.getAttribute("data-theme"); },
    setTheme: function (t) { setTheme(t, true); },
    /* Jump to another place of the site, e.g. OP.goto("#/atlas/na=RNA&csat=hide") or OP.goto("#/data/coverage").
       In an embedded page the shell does the navigation; standalone, the page links to the shell. */
    goto: function (route) {
      if (embedded) parent.postMessage({ openphase: "goto", route: route }, "*");
      else location.href = SITE_ROOT + route;
    },
    /* CSS variable of the current theme, for canvas drawing */
    css: function (name) { return getComputedStyle(root).getPropertyValue(name).trim(); }
  };
})();
