// Trains the network of the diffusion model on the graphics card, with WebGPU. The rules are those of
// backend/models/layers.py. Everything that is left to chance still comes from Python: the first numbers,
// the points of every step and the noise in them. So both ways end at the same place, up to the
// rounding of 4-byte numbers.

import { post } from "../core/api.js";
import { floats, packed } from "../core/page.js";

const PART = 100; // steps that are handed over at once
const SLOT = 256; // bytes between the settings of two steps, as WebGPU wants it

/** The state of the training as `train_diffusion` gives it, or nothing if there is no card for it. */
export async function trainOnCard(job, onstep, stopped, imitated = false) {
  const card = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!card || (isImitated(card) && !imitated)) return null;
  const device = await card.requestDevice();
  let wrong = null;
  device.addEventListener("uncapturederror", ({ error }) => { wrong ??= error; });
  try {
    const ask = (since) => post("lessons_diffusion", { id: job.id, since, count: PART });
    const first = await ask(0), net = new Net(device, first, job), networks = [];
    let lessons = first;
    for (let since = 0; since < job.steps; since += PART) {
      if (stopped()) return null;
      const next = since + PART < job.steps ? ask(since + PART) : null;
      networks.push(...net.learn(since, lessons));
      await device.queue.onSubmittedWorkDone();
      onstep(Math.min(since + PART, job.steps));
      lessons = await next;
    }
    const losses = await net.read(net.losses), all = await Promise.all(networks.map((one) => net.read(one)));
    if (wrong) throw wrong;
    const together = new Float32Array(all.length * net.count);
    all.forEach((one, k) => together.set(one, k * net.count));
    return await post("take_diffusion", { id: job.id, losses: packed(losses), networks: packed(together) });
  } finally {
    device.destroy();
  }
}

/** Without a card a browser can imitate one on the processor. That is slower than Python. */
const isImitated = ({ isFallbackAdapter, info }) => isFallbackAdapter || info?.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(`${info?.architecture} ${info?.description}`);

class Net {
  constructor(device, { begin, sizes, waves, turns, moments, time, rate }, { steps }) {
    Object.assign(this, { device, sizes, waves, turns, steps, rate, moments: new Set(moments) });
    const numbers = floats(begin), last = sizes.length - 1;
    this.count = numbers.length;
    this.batch = floats(time).length / Math.min(PART, steps);
    const table = (size) => this.store(size), like = (width) => table(width * this.batch);
    const [weights, slope, speed, size, mean] = Array.from({ length: 5 }, () => table(this.count));
    for (const one of [weights, mean]) device.queue.writeBuffer(one, 0, numbers);
    const seen = like(sizes[0] * PART), noise = like(2 * PART);
    const levels = sizes.map((width, k) => (k ? like(width) : seen)), bends = sizes.map(like), pulls = sizes.map(like);
    Object.assign(this, { mean, seen, noise, losses: table(steps) });
    this.paces = device.createBuffer({ size: SLOT * PART, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.jobs = [];
    let at = 0;
    const cuts = sizes.slice(1).map((out, k) => { const begins = at; at += (sizes[k] + 1) * out; return begins; });
    for (let k = 0; k < last; k++) this.forward(k, cuts[k], weights, levels, bends, pulls);
    this.measure(pulls[last]);
    for (let k = last - 1; k >= 0; k--) {
      this.gather(k, cuts[k], levels[k], pulls[k + 1], slope);
      if (k) this.back(k, cuts[k], weights, pulls[k + 1], bends[k], pulls[k]);
    }
    this.move(slope, speed, size, weights, mean);
  }

  store(size) {
    return this.device.createBuffer({ size: 4 * size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  }

  /** One calculation for each of `many` numbers i. `buffers` holds by name what it reads and, with a +, writes. */
  job(many, buffers, body) {
    const names = Object.keys(buffers), code = `
      struct Pace { rate: f32, size: f32, share: f32, step: u32, slot: u32 }
      @group(0) @binding(0) var<uniform> pace: Pace;
      ${names.map((name, k) => `@group(0) @binding(${k + 1}) var<storage, ${name[0] === "+" ? "read_write" : "read"}> ${name.replace("+", "")}: array<f32>;`).join("\n")}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
        let i = id.x;
        let now = pace.slot;
        if (i >= ${many}u) { return; }
        ${body}
      }`;
    const { device } = this, pipeline = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }) } });
    const groups = Array.from({ length: PART }, (_, slot) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.paces, offset: SLOT * slot, size: 32 } }, ...Object.values(buffers).map((buffer, k) => ({ binding: k + 1, resource: { buffer } }))],
    }));
    this.jobs.push({ pipeline, groups, many: Math.ceil(many / 64) });
  }

  /** Where the rows of a step begin in what goes into layer k. Only the first layer has all steps of a part. */
  place(k) {
    return k ? "0u" : `now * ${this.batch * this.sizes[0]}u`;
  }

  forward(k, cut, weights, levels, bends, pulls) {
    const { sizes: { [k]: a, [k + 1]: b, length }, batch } = this, last = k === length - 2;
    this.job(batch * b, { weights, given: levels[k], ...(last ? { noise: this.noise, "+pull": pulls[k + 1] } : { "+level": levels[k + 1], "+bend": bends[k + 1] }) }, `
      let row = ${this.place(k)} + i / ${b}u * ${a}u;
      let j = i % ${b}u;
      var z = weights[${cut + a * b}u + j];
      for (var q = 0u; q < ${a}u; q++) { z += given[row + q] * weights[${cut}u + q * ${b}u + j]; }
      ${last ? `pull[i] = (z - noise[now * ${batch * b}u + i]) * ${2 / (batch * b)};` : `
      let gate = 1.0 / (1.0 + exp(-max(z, -80.0)));
      level[i] = z * gate;
      bend[i] = gate * (1.0 + z * (1.0 - gate));`}`);
  }

  /** The mean squared error, from the pulls: they are the errors, times 2 / many. */
  measure(pull) {
    const many = 2 * this.batch;
    this.job(1, { pull, "+losses": this.losses }, `
      var all = 0.0;
      for (var q = 0u; q < ${this.batch}u; q++) {
        let off = vec2f(pull[2u * q], pull[2u * q + 1u]) * ${many / 2}.0;
        all += dot(off, off);
      }
      losses[pace.step] = all / ${many}.0;`);
  }

  /** The slope in the weights and shifts of layer k. */
  gather(k, cut, given, pull, slope) {
    const { sizes: { [k]: a, [k + 1]: b }, batch } = this;
    this.job((a + 1) * b, { given, pull, "+slope": slope }, `
      let from0 = ${this.place(k)} + i / ${b}u;
      let j = i % ${b}u;
      var all = 0.0;
      if (i < ${a * b}u) {
        for (var q = 0u; q < ${batch}u; q++) { all += given[from0 + q * ${a}u] * pull[q * ${b}u + j]; }
      } else {
        for (var q = 0u; q < ${batch}u; q++) { all += pull[q * ${b}u + j]; }
      }
      slope[${cut}u + i] = all;`);
  }

  back(k, cut, weights, pull, bend, before) {
    const { sizes: { [k]: a, [k + 1]: b }, batch } = this;
    this.job(batch * a, { weights, pull, bend, "+before": before }, `
      let row = i / ${a}u * ${b}u;
      let from0 = ${cut}u + i % ${a}u * ${b}u;
      var all = 0.0;
      for (var j = 0u; j < ${b}u; j++) { all += pull[row + j] * weights[from0 + j]; }
      before[i] = all * bend[i];`);
  }

  /** A step after Adam, and the running mean of all numbers on the way. */
  move(slope, speed, size, weights, mean) {
    this.job(this.count, { slope, "+speed": speed, "+size": size, "+weights": weights, "+mean": mean }, `
      speed[i] += 0.1 * (slope[i] - speed[i]);
      size[i] += 0.001 * (slope[i] * slope[i] - size[i]);
      weights[i] -= pace.rate * speed[i] / (sqrt(size[i] / pace.size) + 1e-8);
      mean[i] += pace.share * (weights[i] - mean[i]);`);
  }

  /** Hands over the steps after `since`. Gives a copy of the mean network for every moment among them. */
  learn(since, { x, time, noise }) {
    const { device, steps } = this, many = Math.min(PART, steps - since), kept = [];
    device.queue.writeBuffer(this.seen, 0, this.look(floats(x), floats(time)));
    device.queue.writeBuffer(this.noise, 0, floats(noise));
    const settings = new ArrayBuffer(SLOT * PART);
    for (let slot = 0; slot < many; slot++) {
      const n = since + slot + 1, now = this.rate * (1 - 0.95 * (n - 1) / steps);
      new Float32Array(settings, SLOT * slot, 3).set([now / (1 - 0.9 ** n), 1 - 0.999 ** n, Math.max(9 / (10 + n), 0.005)]);
      new Uint32Array(settings, SLOT * slot + 12, 2).set([n - 1, slot]);
    }
    device.queue.writeBuffer(this.paces, 0, settings);
    const orders = device.createCommandEncoder();
    let pass = orders.beginComputePass();
    for (let slot = 0; slot < many; slot++) {
      for (const { pipeline, groups, many: parts } of this.jobs) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, groups[slot]);
        pass.dispatchWorkgroups(parts);
      }
      if (!this.moments.has(since + slot + 1)) continue;
      pass.end();
      kept.push(this.store(this.count));
      orders.copyBufferToBuffer(this.mean, 0, kept.at(-1), 0, 4 * this.count);
      pass = orders.beginComputePass();
    }
    pass.end();
    device.queue.submit([orders.finish()]);
    return kept;
  }

  /** What the first layer is given, as `Denoiser.look` has it. The waves of a card would be too rough. */
  look(x, time) {
    const { turns, waves, sizes: [wide] } = this, seen = new Float32Array(wide * time.length), T = turns.length, W = waves.length;
    for (let row = 0, at = 0; row < time.length; row++, at += wide) {
      const place = [x[2 * row], x[2 * row + 1]], begins = at + 2 + 2 * T;
      seen.set(place, at);
      for (let k = 0; k < T; k++) {
        const angle = Math.fround(Math.fround(time[row]) * Math.fround(turns[k]));
        seen[at + 2 + k] = Math.sin(angle);
        seen[at + 2 + T + k] = Math.cos(angle);
      }
      for (let side = 0; side < 2; side++) {
        for (let k = 0; k < W; k++) {
          const angle = Math.fround(place[side] * waves[k]);
          seen[begins + side * W + k] = Math.sin(angle);
          seen[begins + (2 + side) * W + k] = Math.cos(angle);
        }
      }
    }
    return seen;
  }

  async read(buffer) {
    const { device } = this, out = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), orders = device.createCommandEncoder();
    orders.copyBufferToBuffer(buffer, 0, out, 0, buffer.size);
    device.queue.submit([orders.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    return new Float32Array(out.getMappedRange().slice(0));
  }
}
