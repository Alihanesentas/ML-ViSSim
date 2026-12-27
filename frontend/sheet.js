// Several scenes as one picture, in the form that film.js takes: the panes as they stand on the page,
// each with its name and its numbers, and a free strip above them for the words of the film.

/** The words of a text in lines that are not wider than a given width. */
function linesOf(pen, text, width) {
  const lines = [""];
  for (const word of text.split(" ")) {
    const longer = `${lines.at(-1)} ${word}`.trim();
    if (lines.at(-1) && pen.measureText(longer).width > width) lines.push(word);
    else lines[lines.length - 1] = longer;
  }
  return lines;
}

export class Sheet {
  /**
   * canvas: lies unseen over all panes and the strip above them
   * panes: returns the panes in sight, each { root, scene, labels, dot, name, texts } with elements of the page
   * draw: asks for a new picture of all scenes. After each one the page calls painted().
   */
  constructor(canvas, { panes, draw }) {
    Object.assign(this, { canvas, panes, draw, ondrawn: null });
    this.labels = {
      append: (probe) => canvas.parentElement.append(probe),
      get children() { return panes().flatMap(({ labels }) => [...labels.children].filter((label) => label.offsetWidth)); },
    };
  }

  /** Take the size that the panes have now. A film asks for it once, at its start. */
  fit() {
    const { canvas } = this, sharp = Math.min(devicePixelRatio, 2);
    Object.assign(canvas, { width: canvas.clientWidth * sharp, height: canvas.clientHeight * sharp });
  }

  /** Copy the scenes. They can only be read in the same task that has drawn them. */
  painted() {
    const { canvas } = this;
    if (!this.ondrawn) return void (canvas.width > 1 && Object.assign(canvas, { width: 1, height: 1 }));
    const pen = canvas.getContext("2d"), box = canvas.getBoundingClientRect(), scale = canvas.width / box.width;
    pen.setTransform(scale, 0, 0, scale, 0, 0);
    pen.clearRect(0, 0, box.width, box.height);
    const placeOf = (part) => {
      const { left, top, width, height } = part.getBoundingClientRect();
      return { x: left - box.left, y: top - box.top, width, height };
    };
    for (const pane of this.panes()) {
      const { x, y, width, height } = placeOf(pane.root);
      pen.fillStyle = getComputedStyle(pane.root).backgroundColor;
      pen.beginPath();
      pen.roundRect(x, y, width, height, 14);
      pen.fill();
      pen.drawImage(pane.scene.canvas, x, y, width, height);
      const dot = placeOf(pane.dot);
      pen.fillStyle = getComputedStyle(pane.dot).backgroundColor;
      pen.beginPath();
      pen.arc(dot.x + dot.width / 2, dot.y + dot.height / 2, dot.width / 2, 0, 7);
      pen.fill();
      for (const text of [pane.name, ...pane.texts]) this.#write(pen, text, placeOf(text));
    }
    this.ondrawn();
  }

  #write(pen, part, { x, y, width, height }) {
    if (!part.textContent) return;
    const { fontWeight, fontSize, fontFamily, color } = getComputedStyle(part);
    Object.assign(pen, { font: `${fontWeight} ${fontSize} ${fontFamily}`, fillStyle: color, textBaseline: "middle" });
    const lines = linesOf(pen, part.textContent, width + 1), step = height / lines.length;
    lines.forEach((line, k) => pen.fillText(line, x, y + step * (k + 0.5)));
  }
}
