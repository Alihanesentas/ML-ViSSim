// Runs before anything is drawn, so that a page in the light look does not flash up dark first. js/core/theme.js does the rest.
try { if (localStorage.getItem("theme") === "light") document.documentElement.dataset.theme = "light"; } catch { /* Then it stays dark. */ }

// Shown inside the lab, a page has a little less around it.
if (self !== top) document.documentElement.classList.add("inside");

// The lab is the place for every simulation that can take the data of its desk. One that is opened by its own address is shown there, as large as the window.
// The others, such as a maze, are pages of their own, and so is one whose address says what it was set to or which step of the introduction it is.
// In a frame, which is how the lab itself shows it, it stays as it is, and with ?alone too.
try {
  const file = location.pathname.split("/").at(-1), bare = !file && !location.search && !location.hash, only = `${file}${location.search}`;
  const mine = /^((borders|network|gan|diffusion|clusters)\.html|lab\.html(\?page=(curves|twice|formula|nearness|unusual|making|asking|flow|dimensions|forecast|law))?)$/;
  if (self === top && !location.hash && (bare ? localStorage.getItem("intro") : mine.test(only))) location.replace(bare ? "playground.html" : `playground.html?show=${encodeURIComponent(only)}`);
} catch { /* Then the page is shown by itself. */ }
