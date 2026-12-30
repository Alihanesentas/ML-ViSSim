// Depth as the colour of light. Light that falls into a valley gains energy: red at the highest place, it is violet at
// the lowest. Climbing out again it loses the same energy, which is the red shift.
//
// An eye sees hardly any change between 700 and 640 nm or below 440 nm, and nearly all of it in between. With equal
// steps of the frequency most of a surface had one colour. So every colour of the spectrum has the same share of the
// depth here, and the wavelengths beside the scale are those of the colours.
const SPECTRUM = [
  [700, 0xe8, 0x10, 0x10], // red
  [610, 0xff, 0x7a, 0x00], // orange
  [580, 0xff, 0xe0, 0x00], // yellow
  [535, 0x1e, 0xc8, 0x28], // green
  [490, 0x00, 0xc4, 0xdc], // between green and blue
  [460, 0x1c, 0x50, 0xff], // blue
  [400, 0x96, 0x14, 0xe6], // violet
];

const linear = (part) => (part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4);
const encoded = (part) => (part <= 0.0031308 ? 12.92 * part : 1.055 * part ** (1 / 2.4) - 0.055);

// OKLab: here a colour halfway between two others also looks halfway between them.
const mixed = (rows, [a, b, c]) => rows.map(([x, y, z]) => x * a + y * b + z * c);
const seen = (rgb) => mixed([[0.2104542553, 0.793617785, -0.0040720468], [1.9779984951, -2.428592205, 0.4505937099], [0.0259040371, 0.7827717662, -0.808675766]],
  mixed([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], rgb).map(Math.cbrt));
const shown = (lab) => mixed([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965], [-0.0041960863, -0.7034186147, 1.7076147010]],
  mixed([[1, 0.3963377774, 0.2158037573], [1, -0.1055613458, -0.0638541728], [1, -0.0894841775, -1.291485548]], lab).map((part) => part ** 3)).map((part) => Math.min(Math.max(part, 0), 1));

const STOPS = SPECTRUM.map(([nm, ...rgb]) => ({ nm, lab: seen(rgb.map((part) => linear(part / 255))) }));
const between = (depth, read) => {
  const at = Math.min(Math.max(depth, 0), 1) * (STOPS.length - 1), k = Math.min(Math.floor(at), STOPS.length - 2);
  return read(STOPS[k], STOPS[k + 1], at - k);
};

/** The wavelength in nm of the colour at a depth between 0 (highest) and 1 (lowest). */
export const wavelengthAt = (depth) => between(depth, (a, b, part) => a.nm + part * (b.nm - a.nm));

/** The colour at a depth, as [red, green, blue] in linear light. */
export const lightAt = (depth) => between(depth, (a, b, part) => shown(a.lab.map((value, k) => value + part * (b.lab[k] - value))));

export const cssLight = (depth) => `rgb(${lightAt(depth).map((part) => Math.round(255 * encoded(part))).join(" ")})`;
