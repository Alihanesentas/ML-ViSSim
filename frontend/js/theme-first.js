// Runs before anything is drawn, so that a page in the light look does not flash up dark first. js/core/theme.js does the rest.
try { if (localStorage.getItem("theme") === "light") document.documentElement.dataset.theme = "light"; } catch { /* Then it stays dark. */ }
