// The introduction. In a wide window the picture stands beside the words that go by. On a phone every part is a page of its own.
const phone = matchMedia(document.getElementById("on-phone").media);

try { localStorage.setItem("intro", "seen"); } catch { /* Then it comes again next time. */ }
phone.addEventListener("change", () => location.reload());
await import(phone.matches ? "./pages.js" : "./scroll.js");
