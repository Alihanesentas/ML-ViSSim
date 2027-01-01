// The steps of an algorithm on a cost surface, line by line. The backend walks them again for that: backend/recipes/worked.py.
import { ApiError, post } from "./api.js";
import { tell } from "./told.js";

const MANY = 20; // steps that are asked for at once
const parts = new WeakMap(); // for every run: the parts of its steps that are here or on their way

/** The part with the lines of a step: { first, steps, can_show, told }. `asked` is what walks the same way again. */
export function partOf(run, asked, step) {
  if (!parts.has(run)) parts.set(run, new Map());
  const known = parts.get(run), first = Math.floor((step - 1) / MANY) * MANY;
  if (!known.has(first)) {
    const part = post("worked_steps", { ...asked, first, count: MANY }).then((answer) => ({ first, ...answer }));
    part.catch(() => known.delete(first));
    known.set(first, part);
  }
  return known.get(first);
}

const RAISED = "⁰¹²³⁴⁵⁶⁷⁸⁹", GRAD = { slope: "∇f", cost: "f", curvature: "∇²f" };

/** A line as it stands in a book. What the page shows in words has a sign of its own there. */
function formal(formula) {
  return formula.replaceAll("m̂", "m_hat").replaceAll("ŝ", "s_hat").replace(/\brate\b/g, "η").replaceAll("larger of (", "max(").replaceAll("smaller of (", "min(").replaceAll("normal()", "ξ")
    .replace(/\b(slope|cost|curvature) at (\([^()]*\)|[\p{L}_][\p{L}\p{Nd}_]*)/gu, (_, what, where) => `${GRAD[what]}(${where.replace(/^\(|\)$/g, "")})`)
    .replace(/10⁻([⁰-⁹¹²³]+)/g, (_, power) => `10^(-${[...power].map((sign) => RAISED.indexOf(sign)).join("")})`);
}

/** The lines for w0, and below them those that are others for w1. */
function equationsOf(lines) {
  return ["w0", "w1"].map((lead, k) => ({
    lead,
    rows: lines.filter(({ parts }) => parts.length > k).map(({ name, formula, numbers, parts }) => {
      const sign = formal(name), own = numbers[numbers.length > 1 ? k : 0] ?? "";
      // A question to the surface is told with the place in the formula, and needs no second line.
      return { text: /^[\p{L}\d(−]/u.test(formula) ? `${sign} ← ${formal(formula)}` : sign, value: parts[k], numbers: numbers.length > 1 || (k === 0 && !/ at \(/.test(own)) ? own : "" };
    }),
  })).filter(({ rows }) => rows.length);
}

let latest = 0;
/** Says the equations of the step that led to `step` for the lab. */
export async function tellStep(run, asked, step, name = "") {
  const mine = ++latest;
  // Nobody reads them outside of the lab.
  if (window.parent === window) return;
  if (!step || !run.steps) return tell(null);
  const k = Math.min(step, run.steps);
  try {
    const part = await partOf(run, asked, k);
    if (mine !== latest) return;
    const equations = part.can_show ? equationsOf(part.steps[k - 1 - part.first] ?? []) : part.told[k - 1 - part.first];
    tell(equations?.map((one) => ({ ...one, lead: name && one === equations[0] ? `${name}, ${one.lead}` : one.lead })), k);
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    if (mine === latest) tell(null);
  }
}
