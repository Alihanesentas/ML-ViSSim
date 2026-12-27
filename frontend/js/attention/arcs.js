// Draws where every head looks: curved lines over the symbols, or one map per head.
import { prepare } from "../core/neurons.js";

const FAINTEST = 0.02; // a weight below 2 % gets no line

/** A colour of the style sheet, as the canvas can read it. */
export const tone = (canvas, name) => getComputedStyle(canvas).getPropertyValue(name).trim();

/** Where everything stands. `top` and `low` are the space that the controls need. */
export function layout(width, height, { layers, places }, top, low) {
  const side = width < 640 ? 10 : 22, pitch = Math.min((width - 2 * side) / (places + 1), 62);
  const band = (height - top - low) / layers, tile = Math.min(pitch * 0.84, band * 0.3, 40);
  const left = (width - pitch * places) / 2;
  return { width, height, layers, places, pitch, tile, band, x: (place) => left + place * pitch, y: (layer) => top + (layer + 1) * band - tile / 2 - 26 };
}

/**
 * view: { attention, layers, heads, places, on, place, all, idle, colours }
 * `attention` holds the weights in the order layer, head, reading place, place looked at.
 * What the first `idle` places find in the last layer is never used, so their lines are pale.
 */
export function drawLines(canvas, at, view) {
  const { pen } = prepare(canvas), { attention, layers, heads, places, on, place, all, idle, colours } = view;
  const font = getComputedStyle(canvas).fontFamily, edge = tone(canvas, "--page"), soft = tone(canvas, "--soft");
  pen.lineCap = "round";
  const room = at.band - at.tile - 44, span = at.pitch * (places - 1);
  for (let layer = 0; layer < layers; layer++) {
    const y = at.y(layer) - at.tile / 2 - 4, found = [];
    for (let head = 0; head < heads; head++) {
      if (!on[layer][head]) continue;
      for (let from = 0; from < places; from++) {
        const chosen = from === place || (all && (from >= idle || layer < layers - 1));
        for (let to = 0; to <= from; to++) {
          const weight = attention[((layer * heads + head) * places + from) * places + to];
          if (weight >= FAINTEST) found.push({ head, from, to, weight, chosen });
        }
      }
    }
    // Faint lines first, so that strong ones lie on top.
    found.sort((a, b) => a.chosen - b.chosen || a.weight - b.weight);
    for (const { head, from, to, weight, chosen } of found) {
      const shift = (head - (heads - 1) / 2) * Math.min(3.2, at.tile / (heads + 1));
      const x0 = at.x(from) + shift, x1 = at.x(to) + shift;
      const high = from === to ? at.tile * 0.5 : Math.max(12, room * ((x0 - x1) / span) ** 0.75) + head * 2;
      const wide = from === to ? at.tile * 0.3 : 0;
      pen.beginPath();
      pen.moveTo(x0 + wide, y);
      pen.bezierCurveTo(x0 + 2 * wide, y - 1.33 * high, x1 - 2 * wide, y - 1.33 * high, x1 - wide, y);
      const strength = !chosen ? 0.1 * weight : all ? 0.1 + 0.8 * weight : 0.2 + 0.7 * Math.sqrt(weight), thick = (chosen ? 0.8 : 0.6) + 4.2 * weight * Math.min(1, at.pitch / 30);
      if (chosen && weight > 0.25) {
        pen.globalAlpha = 0.75 * weight;
        pen.strokeStyle = edge;
        pen.lineWidth = thick + 2.4;
        pen.stroke();
      }
      pen.globalAlpha = strength;
      pen.strokeStyle = pen.fillStyle = colours[head];
      pen.lineWidth = thick;
      pen.stroke();
      if (!chosen || from === to) continue;
      // A dot on the symbol that is looked at.
      pen.beginPath();
      pen.arc(x1, y, 1 + 2.4 * weight, 0, 7);
      pen.fill();
    }
    pen.globalAlpha = 1;
    label(pen, font, `Layer ${layer + 1}`, 16, at.y(layer) - at.tile / 2 - room - 6, soft);
  }
}

function label(pen, font, text, x, y, colour) {
  pen.fillStyle = colour;
  pen.font = `13px ${font}`;
  pen.textAlign = "left";
  pen.fillText(text, x, y);
}

/**
 * The sequence below the lines of every layer, and under the last one what would have been right.
 * row: [{ text, told, wrong, later, reading, next, right }]
 */
export function drawTiles(canvas, at, row) {
  const pen = canvas.getContext("2d"), side = at.tile, round = side * 0.28, mono = "ui-monospace, Menlo, Consolas, monospace";
  const [given, told, wrong, ink, bad, net, fine] = ["--given", "--told", "--wrong", "--ink", "--bad", "--net", "--run-3"].map((name) => tone(canvas, name));
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  for (let layer = 0; layer < at.layers; layer++) {
    row.forEach((tile, k) => {
      const x = at.x(k), y = at.y(layer);
      pen.globalAlpha = tile.later ? 0.32 : 1;
      pen.fillStyle = tile.wrong ? wrong : tile.told ? told : given;
      pen.beginPath();
      pen.roundRect(x - side / 2, y - side / 2, side, side, round);
      pen.fill();
      pen.fillStyle = ink;
      pen.font = `${Math.max(9, Math.min(side * 0.52, 19))}px ${mono}`;
      pen.fillText(tile.text, x, y + 1);
      if (tile.right && layer === at.layers - 1) {
        pen.fillStyle = tile.wrong ? bad : fine;
        pen.font = `600 ${side < 22 ? 11 : 13}px ${mono}`;
        pen.fillText(tile.wrong ? tile.right : "✓", x, y + side / 2 + 13);
      }
      if (!tile.reading && !tile.next) return;
      pen.strokeStyle = net;
      pen.lineWidth = 2;
      pen.setLineDash(tile.next ? [4, 3] : []);
      pen.beginPath();
      pen.roundRect(x - side / 2 - 2, y - side / 2 - 2, side + 4, side + 4, round + 2);
      pen.stroke();
      pen.setLineDash([]);
    });
  }
  pen.globalAlpha = 1;
  pen.textBaseline = "alphabetic";
}

/** One map per head: a row for every reading place, a column for every place it looks at. */
export function drawMaps(canvas, top, low, view, signs) {
  const { pen, width, height } = prepare(canvas), { attention, layers, heads, places, on, place, all, colours } = view;
  const font = getComputedStyle(canvas).fontFamily, [paper, net, ink, soft] = ["--given", "--net", "--ink", "--soft"].map((name) => tone(canvas, name));
  const across = width / heads, down = (height - top - low) / layers;
  const cell = Math.min((across - 34) / places, (down - 48) / places), side = cell * places, boxes = [];
  const written = cell >= 8;
  for (let layer = 0; layer < layers; layer++) {
    for (let head = 0; head < heads; head++) {
      const x = across * head + (across - side) / 2 + (written ? 6 : 0), y = top + down * layer + (down - side) / 2 + 12;
      boxes.push({ layer, head, x, y, cell, side });
      pen.globalAlpha = on[layer][head] ? 1 : 0.25;
      pen.fillStyle = paper;
      pen.beginPath();
      pen.roundRect(x - 2, y - 2, side + 4, side + 4, 5);
      pen.fill();
      pen.fillStyle = colours[head];
      const shown = pen.globalAlpha, gap = cell > 9 ? 1 : 0;
      for (let from = 0; from < places; from++) {
        for (let to = 0; to <= from; to++) {
          pen.globalAlpha = shown * attention[((layer * heads + head) * places + from) * places + to];
          pen.fillRect(x + to * cell, y + from * cell, cell - gap, cell - gap);
        }
      }
      pen.globalAlpha = shown;
      if (!all) {
        pen.strokeStyle = net;
        pen.lineWidth = 1.5;
        pen.beginPath();
        pen.roundRect(x - 2, y + place * cell - 1.5, side + 4, cell + 2, 3);
        pen.stroke();
      }
      label(pen, font, `${across > 170 ? "Layer" : "L"} ${layer + 1} · ${across > 170 ? "head" : "h"} ${head + 1}`, x - 2, y - (written ? 20 : 9), ink);
      if (written) {
        pen.fillStyle = soft;
        pen.font = `${Math.min(12, cell)}px ui-monospace, Menlo, monospace`;
        pen.textAlign = "center";
        for (let k = 0; k < places; k++) {
          pen.fillText(signs[k], x + (k + 0.5) * cell, y - 6);
          pen.fillText(signs[k], x - 10, y + (k + 0.5) * cell + 4);
        }
      }
      pen.globalAlpha = 1;
    }
  }
  return boxes;
}
