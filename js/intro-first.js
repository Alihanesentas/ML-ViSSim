// Somebody who opens the bare address for the first time is led through the introduction. Every other link goes where it says.
try {
  if (location.pathname.endsWith("/") && !location.search && !location.hash && !localStorage.getItem("intro")) location.replace("intro.html");
} catch { /* A browser that remembers nothing would show it every time. */ }
