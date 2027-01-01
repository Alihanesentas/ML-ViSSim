// Runs before anything is drawn, so that a page in the light look does not flash up dark first. js/core/theme.js does the rest.
try { if (localStorage.getItem("theme") === "light") document.documentElement.dataset.theme = "light"; } catch { /* Then it stays dark. */ }

// The lab is the place for every simulation that can take the data of its desk. One that is opened by its own address is shown there, as large as the window.
// The others, such as a maze, are pages of their own, and so is one whose address says what it was set to or which step of the introduction it is.
// In a frame, which is how the lab itself shows it, it stays as it is, and with ?alone too.
try {
  const mine = /^(borders|network|gan|diffusion|clusters)\.html$/, labs = /^(curves|twice|formula|nearness|unusual|making|asking|flow|dimensions|forecast|law)$/;
  const file = location.pathname.split("/").at(-1), bare = !file && !location.search && !location.hash;
  if (self === top && (bare || mine.test(file) || (file === "lab.html" && labs.test(new URLSearchParams(location.search).get("page") ?? "curves"))) && !/[?&](alone|way)\b/.test(location.search) && !location.hash && !(bare && !localStorage.getItem("intro")))
    location.replace(bare ? "playground.html" : `playground.html?show=${encodeURIComponent(`${file}${location.search}`)}`);
} catch { /* Then the page is shown by itself. */ }
