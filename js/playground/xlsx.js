// Reads the first sheet of an Excel file. Such a file is a ZIP with texts in it, and the browser can unpack those itself.
const text = (bytes) => new TextDecoder().decode(bytes), parsed = (bytes) => new DOMParser().parseFromString(text(bytes), "text/xml"), all = (node, name) => [...node.getElementsByTagNameNS("*", name)];
/** More than this is no table somebody meant to open here. */
const MOST = 60e6;

/** What lies in a ZIP: its names, each with a way to unpack it. */
function filesOf(buffer) {
  const view = new DataView(buffer), bytes = new Uint8Array(buffer);
  let end = buffer.byteLength - 22;
  while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw new Error("This is no Excel file.");
  const files = new Map();
  for (let at = view.getUint32(end + 16, true), k = view.getUint16(end + 10, true); k > 0; k--) {
    const way = view.getUint16(at + 10, true), size = view.getUint32(at + 20, true), long = view.getUint32(at + 24, true), name = view.getUint16(at + 28, true), from = view.getUint32(at + 42, true);
    files.set(text(bytes.subarray(at + 46, at + 46 + name)), async () => {
      if (long > MOST) throw new Error("This Excel file is too large.");
      const begin = from + 30 + view.getUint16(from + 26, true) + view.getUint16(from + 28, true), packed = bytes.subarray(begin, begin + size);
      return way === 0 ? packed : new Uint8Array(await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer());
    });
    at += 46 + name + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
  }
  return files;
}

const columnOf = (place) => [...place.replace(/\d/g, "")].reduce((k, letter) => 26 * k + letter.charCodeAt(0) - 64, 0) - 1;

/** The cells of the first sheet as text parted by tabs, as if they had been copied from it. */
export async function textOfExcel(buffer) {
  const files = filesOf(buffer), names = [...files.keys()].filter((name) => /^xl\/worksheets\/sheet\d+\.xml$/.test(name)).sort((a, b) => a.length - b.length || a.localeCompare(b));
  if (!names.length) throw new Error("There is no sheet in this Excel file.");
  const shared = files.has("xl/sharedStrings.xml") ? all(parsed(await files.get("xl/sharedStrings.xml")()), "si").map((one) => all(one, "t").map((part) => part.textContent).join("")) : [];
  // A number is a day if its style says so.
  const days = new Set();
  if (files.has("xl/styles.xml")) {
    const styles = parsed(await files.get("xl/styles.xml")()), own = new Set(all(styles, "numFmt").filter((one) => /[ymd]/i.test(one.getAttribute("formatCode").replace(/"[^"]*"|\[[^\]]*\]/g, ""))).map((one) => Number(one.getAttribute("numFmtId"))));
    all(all(styles, "cellXfs")[0] ?? styles, "xf").forEach((one, k) => { const id = Number(one.getAttribute("numFmtId")); if ((id >= 14 && id <= 22) || own.has(id)) days.add(k); });
  }
  const rows = all(parsed(await files.get(names[0])()), "row").map((row) => {
    const cells = [];
    for (const cell of all(row, "c")) {
      const kind = cell.getAttribute("t"), value = all(cell, "v")[0]?.textContent ?? "";
      let said = kind === "s" ? shared[Number(value)] ?? "" : kind === "inlineStr" ? all(cell, "t").map((part) => part.textContent).join("") : value;
      if ((!kind || kind === "n") && value && days.has(Number(cell.getAttribute("s")))) said = new Date(Math.round((Number(value) - 25569) * 86400000)).toISOString().slice(0, 10);
      cells[columnOf(cell.getAttribute("r") ?? `${"A"}1`)] = said.replace(/[\t\n\r]+/g, " ");
    }
    return Array.from(cells, (one) => one ?? "").join("\t");
  });
  return rows.join("\n");
}
