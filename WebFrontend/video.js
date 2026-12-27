// Saves what the stage shows, as a picture or as a video of the playback.
import { element } from "./format.js";

const KINDS = ["video/mp4;codecs=avc1.42E01E", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
const kind = () => KINDS.find((name) => globalThis.MediaRecorder?.isTypeSupported(name));

/** The canvas of the points is clear, so it is drawn on the colour behind it, with a line of text. */
function copier(cloud, caption) {
  const from = cloud.canvas, style = getComputedStyle(from.parentElement);
  // Video formats want an even number of pixels.
  const canvas = element("canvas", { width: from.width & ~1, height: from.height & ~1 }), pen = canvas.getContext("2d");
  const size = Math.round(canvas.height / 42);
  return { canvas, copy() {
    pen.fillStyle = style.backgroundColor;
    pen.fillRect(0, 0, canvas.width, canvas.height);
    pen.drawImage(from, 0, 0);
    pen.fillStyle = style.color;
    pen.font = `${size}px ${style.fontFamily}`;
    pen.globalAlpha = 0.7;
    pen.fillText(caption(), size * 1.5, canvas.height - size * 1.5);
    pen.globalAlpha = 1;
  } };
}

function save(blob, name) {
  const link = element("a", { href: URL.createObjectURL(blob), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

export const record = {
  get possible() { return !!kind(); },

  picture(cloud, caption) {
    const { canvas, copy } = copier(cloud, caption);
    cloud.ondrawn = () => {
      cloud.ondrawn = () => {};
      copy();
      canvas.toBlob((blob) => save(blob, "diffusion.png"));
    };
    cloud.draw();
  },

  /** Records everything that is drawn until the returned function is called. */
  video(cloud, caption, ondone) {
    const { canvas, copy } = copier(cloud, caption), parts = [], type = kind();
    const recorder = new MediaRecorder(canvas.captureStream(60), { mimeType: type, videoBitsPerSecond: 12e6 });
    recorder.addEventListener("dataavailable", (event) => parts.push(event.data));
    recorder.addEventListener("stop", () => {
      cloud.ondrawn = () => {};
      save(new Blob(parts, { type }), type.startsWith("video/mp4") ? "diffusion.mp4" : "diffusion.webm");
      ondone();
    });
    copy();
    cloud.ondrawn = copy;
    recorder.start();
    return () => recorder.stop();
  },
};
