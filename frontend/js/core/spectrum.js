import { isLight } from "./theme.js";
// Height as a redshift. Light from a source that moves away is stretched towards red, and light from one that comes
// closer is pressed together towards violet. So the places far above the lowest cost are red, and the nearer a place
// comes to it, the shorter is its wave.
//
// An eye sees hardly any change between 700 and 640 nm or below 440 nm, and nearly all of it in between. So the colours
// follow each other in equal steps for the eye, and the wavelengths beside the scale are those of the colours.
//
// They are deep where the page is dark and the paths are light, and lighter where the page is light and the paths are dark.
const WAVES = [700, 610, 580, 535, 490, 460, 400];
const DEEP = ["d02a3c", "e2662a", "e6a92e", "3fa75c", "1497a8", "2b5fd0", "6d2fc0"];
const PALE = ["ee5a63", "f58d56", "f7c95c", "7ccb86", "4dbfc9", "6a9af0", "9d74e4"];

const linear = (part) => (part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4);
const encoded = (part) => (part <= 0.0031308 ? 12.92 * part : 1.055 * part ** (1 / 2.4) - 0.055);

// OKLab: here a colour halfway between two others also looks halfway between them.
const mixed = (rows, [a, b, c]) => rows.map(([x, y, z]) => x * a + y * b + z * c);
const seen = (rgb) => mixed([[0.2104542553, 0.793617785, -0.0040720468], [1.9779984951, -2.428592205, 0.4505937099], [0.0259040371, 0.7827717662, -0.808675766]],
  mixed([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], rgb).map(Math.cbrt));
const shown = (lab) => mixed([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965], [-0.0041960863, -0.7034186147, 1.7076147010]],
  mixed([[1, 0.3963377774, 0.2158037573], [1, -0.1055613458, -0.0638541728], [1, -0.0894841775, -1.291485548]], lab).map((part) => part ** 3)).map((part) => Math.min(Math.max(part, 0), 1));

const stopsOf = (colors) => colors.map((color, k) => ({ nm: WAVES[k], lab: seen([0, 2, 4].map((at) => linear(parseInt(color.slice(at, at + 2), 16) / 255))) }));
const STOPS = { deep: stopsOf(DEEP), pale: stopsOf(PALE) };
const between = (depth, read) => {
  const stops = isLight() ? STOPS.pale : STOPS.deep, at = Math.min(Math.max(depth, 0), 1) * (WAVES.length - 1), k = Math.min(Math.floor(at), WAVES.length - 2);
  return read(stops[k], stops[k + 1], at - k);
};

/** The wavelength in nm of the colour at a depth between 0 (highest) and 1 (lowest). */
export const wavelengthAt = (depth) => between(depth, (a, b, part) => a.nm + part * (b.nm - a.nm));

/** The colour at a depth, as [red, green, blue] in linear light. */
export const lightAt = (depth) => between(depth, (a, b, part) => shown(a.lab.map((value, k) => value + part * (b.lab[k] - value))));

/** The same colour as a screen wants it, each part from 0 to 255. */
export const rgbLight = (depth) => lightAt(depth).map((part) => Math.round(255 * encoded(part)));
export const cssLight = (depth) => `rgb(${rgbLight(depth).join(" ")})`;

// How much the share of the surface counts beside the height itself. By the height alone a narrow valley would be a
// violet dot on a red plain, and by the share alone a steep wall would have hardly any colour.
const SHARE = 0.6;

/** Gives every part of the full height its depth on the scale, so that a surface shows all of it. heights: from 0 to 1 */
export function spread(heights) {
  const sorted = Float64Array.from(heights).sort(), steps = 256, below = new Float64Array(steps);
  for (let k = 0, at = 0; k < steps; k++) {
    while (at < sorted.length && sorted[at] <= k / (steps - 1)) at++;
    below[k] = at / sorted.length;
  }
  const low = below[0], room = 1 - low || 1;
  return (part) => {
    const at = Math.min(Math.max(part, 0), 1) * (steps - 1), k = Math.min(Math.floor(at), steps - 2);
    const share = (below[k] + (at - k) * (below[k + 1] - below[k]) - low) / room;
    return 1 - SHARE * share - (1 - SHARE) * part;
  };
}
