// Runs before anything is drawn, so that a page in the light look does not flash up dark first. js/core/theme.js does the rest.
try { if (localStorage.getItem("theme") === "light") document.documentElement.dataset.theme = "light"; } catch { /* Then it stays dark. */ }

// Shown inside the lab, a page has a little less around it.
if (self !== top) document.documentElement.classList.add("inside");

// The lab is the place for every simulation. One that is opened by its own address is shown there, as large as the window and with all that its address says.
// In a frame, which is how the lab itself shows it, it stays as it is, and with ?alone too.
try {
  const file = location.pathname.split("/").at(-1), bare = !file && !location.search && !location.hash;
  if (self === top && /^(|(index|race|compare-surfaces|borders|network|attention|gan|diffusion|clusters|maze|physics|lab)\.html)$/.test(file) && !/[?&]alone\b/.test(location.search) && !(bare && !localStorage.getItem("intro")))
    location.replace(bare ? "playground.html" : `playground.html?show=${encodeURIComponent(`${file || "index.html"}${location.search}`)}${location.hash}`);
} catch { /* Then the page is shown by itself. */ }
