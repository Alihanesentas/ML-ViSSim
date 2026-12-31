// Films what the stage shows, with its labels and a line of numbers, and hands over the video as a file.
import { element } from "./format.js";

// The first one that a browser knows is taken. Phones and most programs open MP4.
const KINDS = ["video/mp4;codecs=avc1.640033", "video/mp4;codecs=avc1.42E01E", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
const LONGEST = 1920; // pixels of the longer side
const REST = 900; // so many milliseconds the last picture stays

const kind = () => KINDS.find((name) => globalThis.MediaRecorder?.isTypeSupported(name));
export const canFilm = () => "captureStream" in HTMLCanvasElement.prototype && !!kind();

/**
 * scene: has a canvas, or several `layers` of them on top of each other, its labels, draw() and calls
 * ondrawn() after every picture
 * words: returns the lines at the upper left, each { color, text }
 * play: starts what is to be seen. It is called when the camera runs, so a slow browser misses nothing.
 * over: tells whether that has ended
 * gone: tells whether something else is shown by now, which ends the film as well. The words stay as they were.
 * done: gets the name of the file, or null when it failed
 * Returns a function that ends the film before its time.
 */
export function film({ scene, words, play, over, gone = () => false }, done) {
  const { canvas: from, labels, layers = [from] } = scene, share = Math.min(1, LONGEST / Math.max(from.width, from.height));
  // Video formats want an even number of pixels.
  const even = (size) => 2 * Math.round((size * share) / 2);
  const canvas = element("canvas", { width: even(from.width), height: even(from.height) }), pen = canvas.getContext("2d");
  const paint = (name) => {
    const probe = element("i", { style: `color:var(${name})` });
    labels.append(probe);
    const { color, fontFamily } = getComputedStyle(probe);
    probe.remove();
    return { color, fontFamily };
  };
  const { color: ink, fontFamily: font } = paint("--ink"), [soft, panel, page] = ["--soft", "--panel", "--stage"].map((name) => paint(name).color), colors = new Map();
  const colorOf = (name) => colors.get(name) ?? colors.set(name, paint(name).color).get(name);

  const picture = (lines) => {
    const scale = canvas.width / from.clientWidth, box = from.getBoundingClientRect();
    const write = (text, x, y, color, { bold = false, size = 13, right = false } = {}) => {
      Object.assign(pen, { font: `${bold ? 600 : 400} ${size * scale}px ${font}`, fillStyle: color, textAlign: right ? "right" : "left" });
      pen.fillText(text, x * scale, y * scale);
    };
    pen.textBaseline = "middle";
    pen.fillStyle = page;
    pen.fillRect(0, 0, canvas.width, canvas.height);
    // An empty layer has no size to speak of.
    for (const layer of layers) if (layer.width > 1 && layer.height > 1) pen.drawImage(layer, 0, 0, canvas.width, canvas.height);
    for (const label of labels.children) {
      const at = label.getBoundingClientRect(), x = at.left - box.left, y = at.top - box.top, mark = label.className === "mark";
      if (mark) {
        pen.fillStyle = panel;
        pen.fillRect(x * scale, y * scale, at.width * scale, at.height * scale);
      }
      write(label.textContent, x + (mark ? 6 : 0), y + at.height / 2, label.className ? ink : soft, { bold: label.className === "axis" });
    }
    // The numbers of a step that was clicked, with their brackets and the ring around its dot.
    for (const part of scene.note?.host.querySelectorAll(".step-note.on :is(span, b, .step-dot)") ?? []) {
      const at = part.getBoundingClientRect(), x = at.left - box.left, y = at.top - box.top, own = getComputedStyle(part);
      if (part.localName === "span") { write(part.textContent, x, y + at.height / 2, own.color, { size: parseFloat(own.fontSize) }); continue; }
      Object.assign(pen, { strokeStyle: own.color, lineWidth: scale });
      pen.beginPath();
      if (part.localName === "i") pen.arc((x + at.width / 2) * scale, (y + at.height / 2) * scale, (at.width / 2) * scale, 0, 7);
      else for (const [edge, way] of [[x, 1], [x + at.width, -1]]) [[edge + 4 * way, y], [edge, y], [edge, y + at.height], [edge + 4 * way, y + at.height]].forEach(([a, b], k) => pen[k ? "lineTo" : "moveTo"](a * scale, b * scale));
      pen.stroke();
    }
    lines.forEach(({ color, text }, k) => {
      const y = 24 + 22 * k;
      pen.fillStyle = colorOf(color);
      pen.beginPath();
      pen.arc(20 * scale, y * scale, 5 * scale, 0, 7);
      pen.fill();
      write(text, 32, y, ink, { size: 14 });
    });
    write("ML-ViSSim", from.clientWidth - 14, from.clientHeight - 16, soft, { right: true });
  };

  let shown = words(), begun = false, rolling = false, ended = 0, frame;
  const parts = [], type = kind(), recorder = new MediaRecorder(canvas.captureStream(60), { mimeType: type, videoBitsPerSecond: 10e6 });
  const finish = (name) => {
    cancelAnimationFrame(frame);
    scene.ondrawn = null;
    recorder.stream.getTracks().forEach((track) => track.stop());
    done(name);
  };
  recorder.addEventListener("start", () => { rolling = true; play(); });
  recorder.addEventListener("dataavailable", ({ data }) => { if (data.size) parts.push(data); });
  recorder.addEventListener("error", () => finish(null));
  recorder.addEventListener("stop", () => {
    if (!parts.length) return finish(null);
    const name = `ml-vissim.${type.startsWith("video/mp4") ? "mp4" : "webm"}`;
    const link = element("a", { href: URL.createObjectURL(new Blob(parts, { type: type.split(";")[0] })), download: name });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
    finish(name);
  });
  const stop = () => { if (recorder.state === "recording") recorder.stop(); };
  scene.ondrawn = () => {
    const other = gone();
    if (rolling && (other || over())) ended ||= performance.now();
    // Also at the end, or a slow browser would leave the number of an earlier step below the last picture.
    if (!other) shown = words();
    picture(shown);
    if (!begun) recorder.start();
    begun = true;
    if (ended && performance.now() - ended > REST) stop();
  };
  // A picture in every frame, also while nothing moves.
  const go = () => { scene.draw(); frame = requestAnimationFrame(go); };
  go();
  return stop;
}

/**
 * A button that films. A second click ends the film early.
 * begin: goes to the start and returns the first argument of film(), or null when there is nothing to show
 * tell: shows a message, tell(text, bad)
 */
export function filmButton(button, begin, tell) {
  if (!canFilm()) return void Object.assign(button, { disabled: true, textContent: "Video not supported", title: "This browser cannot record video. Current versions of Chrome, Edge, Firefox and Safari can." });
  let end = null;
  button.addEventListener("click", () => {
    if (end) return end();
    const story = begin();
    if (!story) return;
    button.textContent = "Stop and save";
    button.setAttribute("aria-pressed", "true");
    end = film(story, (name) => {
      end = null;
      button.textContent = "Save video";
      button.removeAttribute("aria-pressed");
      tell(name ? `${name} was saved to your downloads.` : "The video could not be recorded in this browser.", !name);
    });
  });
}
