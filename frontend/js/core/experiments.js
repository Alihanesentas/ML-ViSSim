// Compare only controls visible to the person running the experiment.
// Text fields, filenames and uploaded samples never enter this summary.
export function parameters(root) {
  const result = {};
  for (const input of root.querySelectorAll(".setting input[type=number], select#method")) {
    if (input.closest("[hidden]") || input.disabled) continue;
    const label = input.getAttribute("aria-label") || input.id;
    const value = input.tagName === "SELECT" ? input.selectedOptions[0]?.textContent : input.value;
    if (!label || value == null) continue;
    let name = label;
    for (let i=2; Object.hasOwn(result,name); i++) name = label+" "+i;
    result[name] = value;
  }
  return result;
}

export function differences(saved, current) {
  const names = new Set([...Object.keys(saved), ...Object.keys(current)]);
  return [...names].filter(name => saved[name] !== current[name])
    .map(name => [name, saved[name] ?? "–", current[name] ?? "–"]);
}

export function namesForTabs(saved, title) {
  const names = new Set(saved.map(([name]) => name));
  for (let i=1; ; i++) {
    const candidate = title+" · "+i;
    if (!names.has(candidate)) return candidate;
  }
}

export function samePage(target, here) {
  return target.origin === here.origin && target.protocol === here.protocol &&
    target.pathname === here.pathname && ["page","goal"].every(k =>
      target.searchParams.get(k) === here.searchParams.get(k));
}

// Capture the labels and numbers the user saw. Keep the step alongside them:
// a comparison of two different steps should be apparent at a glance.
export function readings(root) {
  const results = {};
  const step = root.querySelector("#now")?.textContent?.trim();
  if (step) results.Position = step;
  for (const entry of root.querySelectorAll("#scores > div")) {
    const label = entry.querySelector("span")?.textContent?.trim();
    const value = entry.querySelector("strong")?.textContent?.trim();
    if (label && value) results[label] = value;
  }
  return results;
}
