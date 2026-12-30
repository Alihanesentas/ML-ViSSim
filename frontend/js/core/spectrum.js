// Depth as the colour of light. Light that falls into a valley gains energy, and its frequency grows in proportion to
// the depth: f = f0 (1 + depth). Light that is red at the highest place is violet at the lowest. Climbing out again it
// loses the same energy, which is the red shift. All colours are those of real light of that wavelength.

/** The wavelengths in nm at the highest and at the lowest place: the two ends of what an eye sees well. */
export const RED = 700, VIOLET = 400;

/** The wavelength in nm at a depth between 0 (highest) and 1 (lowest). Equal depths are equal steps of the frequency. */
export const wavelengthAt = (depth) => 1 / (1 / RED + depth * (1 / VIOLET - 1 / RED));

// How strongly light from 400 to 700 nm, in steps of 10, speaks to the three senses of the eye (CIE 1931, 2 degrees).
const X = [0.01431, 0.04351, 0.13438, 0.2839, 0.34828, 0.3362, 0.2908, 0.19536, 0.09564, 0.03201, 0.0049, 0.0093, 0.06327, 0.1655, 0.2904, 0.43345, 0.5945, 0.7621, 0.9163, 1.0263, 1.0622, 1.0026, 0.85445, 0.6424, 0.4479, 0.2835, 0.1649, 0.0874, 0.04677, 0.0227, 0.01136];
const Y = [0.0004, 0.00121, 0.004, 0.0116, 0.023, 0.038, 0.06, 0.09098, 0.13902, 0.20802, 0.323, 0.503, 0.71, 0.862, 0.954, 0.99495, 0.995, 0.952, 0.87, 0.757, 0.631, 0.503, 0.381, 0.265, 0.175, 0.107, 0.061, 0.032, 0.017, 0.00821, 0.0041];
const Z = [0.06785, 0.2074, 0.6456, 1.3856, 1.74706, 1.77211, 1.6692, 1.28764, 0.81295, 0.46518, 0.272, 0.1582, 0.07825, 0.04216, 0.0203, 0.00875, 0.0039, 0.0021, 0.00165, 0.0011, 0.0008, 0.00034, 0.00019, 0.00005, 0.00002, 0, 0, 0, 0, 0, 0];
const read = (table, nm) => {
  const at = Math.min(Math.max((nm - 400) / 10, 0), 30), k = Math.min(Math.floor(at), 29);
  return table[k] + (at - k) * (table[k + 1] - table[k]);
};

/** The colour of light of one wavelength as [red, green, blue] in linear light, each up to 1. No screen can show pure
 * light, so this is the nearest it has: what would be less than nothing is left out. The eye hardly sees both ends of the
 * spectrum. Every colour is as bright as the screen allows, or the highest and the lowest places would be black. */
export function lightOf(nm) {
  const [x, y, z] = [X, Y, Z].map((table) => read(table, nm));
  const raw = [3.2406 * x - 1.5372 * y - 0.4986 * z, -0.9689 * x + 1.8758 * y + 0.0415 * z, 0.0557 * x - 0.204 * y + 1.057 * z];
  const most = Math.max(...raw);
  return raw.map((part) => Math.max(part, 0) / most);
}

const encoded = (part) => Math.round(255 * (part <= 0.0031308 ? 12.92 * part : 1.055 * part ** (1 / 2.4) - 0.055));
export const cssLight = (nm) => `rgb(${lightOf(nm).map(encoded).join(" ")})`;
