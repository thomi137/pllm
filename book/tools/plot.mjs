// Redraws every M6 figure in book/src/img/ from the CSVs in book/src/data/.
//
//   node book/tools/plot.mjs .        (argument: the repository root)
//
// Node only, no packages: each figure is a hand-built SVG string.
// Inputs:  book/src/data/runs/*.csv   one `pllm train --log` file per run
//          book/src/data/temperature.csv, repetition.csv, nucleus.csv
//                                      written by examples/sampler_experiments
//          book/src/data/corpus.csv    printed by examples/corpus_compare
// A figure whose inputs are missing is skipped, not drawn empty.
import fs from "node:fs";
import path from "node:path";

const ROOT = process.argv[2] ?? ".";
const DATA = path.join(ROOT, "book/src/data");
const LOGS = path.join(DATA, "runs");
const SAMPLER = DATA;
const IMG = path.join(ROOT, "book/src/img");

const FONT = "Inter, 'Liberation Sans', 'Noto Sans', Arial, sans-serif";
const INK = "#191919", INK2 = "#666666", GRID = "#e7e7e7", AXIS = "#c2c2c2";
const BLUE = "#257de0", ORANGE = "#f47230";
const RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]; // sequential blue 250..700
const BIGRAM = 4.58;

// ---------- data ----------
function csv(file) {
  const [head, ...rows] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return rows.map((r) => {
    const v = r.split(",");
    const o = {};
    cols.forEach((c, i) => (o[c] = isNaN(+v[i]) || v[i] === "" ? v[i] : +v[i]));
    return o;
  });
}
const exists = (f) => fs.existsSync(f);
const log = (name) => csv(path.join(LOGS, name + ".csv"));
const finalVal = (name) => log(name).at(-1).val;
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

// ---------- svg helpers ----------
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
function text(x, y, s, o = {}) {
  const a = o.anchor ?? "start", c = o.color ?? INK2, sz = o.size ?? 12, w = o.weight ?? 400;
  return `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${a}" fill="${c}" font-size="${sz}" font-weight="${w}">${esc(s)}</text>`;
}
function svg(w, h, body, title, desc) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" font-family="${FONT}" role="img" aria-labelledby="t d">
<title id="t">${esc(title)}</title><desc id="d">${esc(desc)}</desc>
<rect x="0.5" y="0.5" width="${w - 1}" height="${h - 1}" rx="8" fill="#ffffff" stroke="${GRID}"/>
${body}
</svg>
`;
}
function linear(d0, d1, r0, r1) {
  const f = (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  return f;
}
function frame(p, x, y, xticks, yticks, xfmt, yfmt, xlabel, ylabel) {
  let s = "";
  for (const t of yticks) {
    s += `<line x1="${p.l}" x2="${p.r}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}" stroke="${GRID}"/>`;
    s += text(p.l - 8, y(t) + 4, yfmt(t), { anchor: "end", size: 11 });
  }
  s += `<line x1="${p.l}" x2="${p.r}" y1="${p.b}" y2="${p.b}" stroke="${AXIS}"/>`;
  for (const t of xticks) s += text(x(t), p.b + 18, xfmt(t), { anchor: "middle", size: 11 });
  s += text((p.l + p.r) / 2, p.b + 38, xlabel, { anchor: "middle" });
  s += `<text transform="translate(${p.l - 48},${(p.t + p.b) / 2}) rotate(-90)" text-anchor="middle" fill="${INK2}" font-size="12">${esc(ylabel)}</text>`;
  return s;
}
const poly = (pts, color, w = 2, extra = "") =>
  `<polyline fill="none" stroke="${color}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round" ${extra} points="${pts.map(([a, b]) => `${a.toFixed(1)},${b.toFixed(1)}`).join(" ")}"/>`;
const dot = (cx, cy, color, r = 4.5) =>
  `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${color}" stroke="#ffffff" stroke-width="2"/>`;
function refline(p, yv, label, left = false) {
  return `<line x1="${p.l}" x2="${p.r}" y1="${yv.toFixed(1)}" y2="${yv.toFixed(1)}" stroke="${INK2}" stroke-dasharray="4 4"/>` +
    text(left ? p.l + 4 : p.r - 4, yv - 6, label, { anchor: left ? "start" : "end", size: 11 });
}
function write(name, s) {
  fs.writeFileSync(path.join(IMG, name), s);
  console.log("written", name);
}

// ---------- E1a: loss against temperature ----------
function temperature() {
  const f = path.join(SAMPLER, "temperature.csv");
  if (!exists(f)) return;
  const d = csv(f);
  const W = 640, H = 360, p = { l: 72, r: 610, t: 40, b: 300 };
  const x = linear(0.3, 2.0, p.l, p.r);
  const lo = Math.floor(Math.min(...d.map((r) => r.val_loss)) * 2) / 2;
  const hi = Math.ceil(Math.max(...d.map((r) => r.val_loss)) * 2) / 2;
  const y = linear(lo, hi, p.b, p.t);
  const yt = []; for (let v = lo; v <= hi + 1e-9; v += 0.5) yt.push(v);
  let b = frame(p, x, y, [0.3, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2], yt, (t) => t.toFixed(2).replace(/0$/, ""), (t) => t.toFixed(1), "temperature τ", "val loss (nats/token)");
  b += poly(d.map((r) => [x(r.temperature), y(r.val_loss)]), BLUE);
  const best = d.reduce((a, r) => (r.val_loss < a.val_loss ? r : a));
  const one = d.find((r) => Math.abs(r.temperature - 1) < 1e-9);
  b += dot(x(one.temperature), y(one.val_loss), BLUE);
  b += text(x(one.temperature), y(one.val_loss) + 22, `τ = 1: ${one.val_loss.toFixed(3)}`, { anchor: "middle", color: INK });
  if (Math.abs(best.temperature - 1) > 1e-9) {
    b += dot(x(best.temperature), y(best.val_loss), BLUE);
    b += text(x(best.temperature), y(best.val_loss) - 12, `minimum ${best.val_loss.toFixed(3)} at τ = ${best.temperature.toFixed(2)}`, { anchor: "middle", color: INK });
  }
  b += text(p.l, 24, "Val loss of softmax(logits / τ), same 102,400 predictions at every τ", { color: INK, size: 13 });
  write("m6-temperature.svg", svg(W, H, b, "Val loss against sampling temperature", `Loss is ${one.val_loss.toFixed(3)} at temperature 1 and lowest, ${best.val_loss.toFixed(3)}, at ${best.temperature.toFixed(2)}.`));
}

// ---------- E1b: repetition per sampler ----------
function repetition() {
  const f = path.join(SAMPLER, "repetition.csv");
  if (!exists(f)) return;
  const d = csv(f);
  const real = d.find((r) => r.sampler === "real text").repeated_4grams;
  const rows = d.filter((r) => r.sampler !== "real text");
  const W = 640, bh = 22, gap = 8, p = { l: 110, r: 590, t: 64 };
  const H = p.t + rows.length * (bh + gap) + 50;
  const max = Math.max(...rows.map((r) => r.repeated_4grams), real);
  const top = Math.ceil(max * 10) / 10;
  const x = linear(0, top, p.l, p.r);
  let b = text(20, 24, "Share of 4-grams that already occurred earlier in the same 200-token sample", { color: INK, size: 13 });
  const bottom = p.t + rows.length * (bh + gap);
  for (let t = 0; t <= top + 1e-9; t += 0.1) {
    b += `<line x1="${x(t).toFixed(1)}" x2="${x(t).toFixed(1)}" y1="${p.t - 6}" y2="${bottom}" stroke="${GRID}"/>`;
    b += text(x(t), bottom + 18, `${Math.round(t * 100)}%`, { anchor: "middle", size: 11 });
  }
  // Reference line first: bars and the white-backed value labels are drawn over it.
  b += `<line x1="${x(real).toFixed(1)}" x2="${x(real).toFixed(1)}" y1="${p.t - 10}" y2="${bottom}" stroke="${INK}" stroke-dasharray="4 4"/>`;
  b += text(x(real) + 4, p.t - 12, `real text ${(real * 100).toFixed(1)}%`, { color: INK, size: 11 });
  rows.forEach((r, i) => {
    const yy = p.t + i * (bh + gap);
    const w = Math.max(x(r.repeated_4grams) - p.l, 1);
    b += `<path d="M${p.l},${yy} h${(w - 4).toFixed(1)} a4,4 0 0 1 4,4 v${bh - 8} a4,4 0 0 1 -4,4 h${-(w - 4).toFixed(1)} z" fill="${BLUE}"/>`;
    b += text(p.l - 10, yy + bh / 2 + 4, r.sampler, { anchor: "end", color: INK });
    const label = `${(r.repeated_4grams * 100).toFixed(1)}%`;
    // White backing so the dashed reference line does not run through the number.
    b += `<rect x="${(p.l + w + 3).toFixed(1)}" y="${yy + 3}" width="${label.length * 6.5 + 6}" height="${bh - 6}" fill="#ffffff"/>`;
    b += text(p.l + w + 6, yy + bh / 2 + 4, label, { color: INK, size: 11 });
  });
  write("m6-repetition.svg", svg(W, H, b, "Repetition by sampler", `Greedy repeats ${(rows[0].repeated_4grams * 100).toFixed(0)}% of its 4-grams; real text ${(real * 100).toFixed(1)}%.`));
}

// ---------- E2: nucleus sizes ----------
function nucleus() {
  const f = path.join(SAMPLER, "nucleus.csv");
  if (!exists(f)) return;
  const all = csv(f);
  let last = all.length; while (last > 1 && all[last - 1].positions === 0) last--; // drop empty bins at the top end
  const d = all.slice(0, last);
  const total = d.reduce((a, r) => a + r.positions, 0);
  const W = 640, H = 340, p = { l: 72, r: 610, t: 48, b: 280 };
  const n = d.length, slot = (p.r - p.l) / n, bw = slot - 2;
  const max = Math.max(...d.map((r) => r.positions / total));
  const top = Math.ceil(max * 20) / 20;
  const y = linear(0, top, p.b, p.t);
  let b = text(p.l, 24, "Tokens in the top-p = 0.9 nucleus, over 102,400 val positions (τ = 1)", { color: INK, size: 13 });
  for (let t = 0; t <= top + 1e-9; t += 0.05) {
    b += `<line x1="${p.l}" x2="${p.r}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}" stroke="${GRID}"/>`;
    b += text(p.l - 8, y(t) + 4, `${Math.round(t * 100)}%`, { anchor: "end", size: 11 });
  }
  d.forEach((r, i) => {
    const share = r.positions / total;
    const x0 = p.l + i * slot + 1, top = y(share), h = p.b - top;
    if (h > 0) b += `<path d="M${x0.toFixed(1)},${p.b} v${-(Math.max(h - 4, 0)).toFixed(1)} a4,4 0 0 1 4,-4 h${(bw - 8).toFixed(1)} a4,4 0 0 1 4,4 v${(Math.max(h - 4, 0)).toFixed(1)} z" fill="${BLUE}"/>`;
    const label = r.to === "" ? `${r.from}+` : r.from === r.to ? `${r.from}` : `${r.from}–${r.to}`;
    b += text(x0 + bw / 2, p.b + 18, label, { anchor: "middle", size: 11 });
  });
  b += `<line x1="${p.l}" x2="${p.r}" y1="${p.b}" y2="${p.b}" stroke="${AXIS}"/>`;
  b += text((p.l + p.r) / 2, p.b + 40, "tokens needed to cover 90% of the probability", { anchor: "middle" });
  write("m6-nucleus.svg", svg(W, H, b, "Nucleus sizes at p = 0.9", "Histogram of how many tokens the top-p nucleus holds per position."));
}

// ---------- E3: width at 0 layers ----------
function width() {
  const Cs = [32, 64, 128, 256, 512];
  const name = (c, r) => (c === 256 ? `depth-L0-${r}` : `width-C${c}-${r}`);
  const pts = [];
  for (const c of Cs) for (const r of ["a", "b"]) if (exists(path.join(LOGS, name(c, r) + ".csv"))) {
    const l = log(name(c, r));
    if (l.at(-1).step === 1500) pts.push({ c, r, val: l.at(-1).val });
  }
  if (pts.length === 0) return;
  const W = 640, H = 360, p = { l: 72, r: 560, t: 40, b: 300 };
  const lx = (c) => Math.log2(c);
  const x = linear(lx(32), lx(512), p.l + 20, p.r - 20);
  const vals = pts.map((q) => q.val);
  const lo = Math.floor(Math.min(...vals, BIGRAM) * 5) / 5 - 0.1, hi = Math.ceil(Math.max(...vals) * 5) / 5;
  const y = linear(lo, hi, p.b, p.t);
  const yt = []; for (let v = Math.ceil(lo * 5) / 5; v <= hi + 1e-9; v += 0.2) yt.push(+v.toFixed(1));
  let b = frame(p, (c) => x(lx(c)), y, Cs, yt, (t) => `${t}`, (t) => t.toFixed(1), "width C (log scale)", "val loss after 1500 steps");
  b += refline(p, y(BIGRAM), `bigram (M3, rank V) ${BIGRAM}`, true);
  const means = Cs.filter((c) => pts.some((q) => q.c === c)).map((c) => [c, mean(pts.filter((q) => q.c === c).map((q) => q.val))]);
  b += poly(means.map(([c, v]) => [x(lx(c)), y(v)]), ORANGE);
  for (const q of pts) b += dot(x(lx(q.c)), y(q.val), ORANGE, 4);
  const last = means.at(-1);
  b += text(x(lx(last[0])) + 10, y(last[1]) + 4, "0 blocks", { color: INK });
  b += text(p.l, 24, "Bigram through a rank-C bottleneck: val loss against width, two runs per C", { color: INK, size: 13 });
  write("m6-width.svg", svg(W, H, b, "Width sweep at zero layers", means.map(([c, v]) => `C ${c}: ${v.toFixed(3)}`).join("; ")));
  return means;
}

// ---------- E5: depth ----------
function depth() {
  const Ls = [0, 1, 2, 4];
  const curves = [];
  for (const L of Ls) {
    const runs = ["a", "b"].filter((r) => exists(path.join(LOGS, `depth-L${L}-${r}.csv`))).map((r) => log(`depth-L${L}-${r}`));
    const full = runs.filter((l) => l.at(-1).step === 1500);
    if (full.length) curves.push({ L, n: full.length, pts: full[0].map((row, i) => [row.step, mean(full.map((l) => l[i].val))]) });
  }
  if (!curves.length) return;
  const W = 640, H = 380, p = { l: 72, r: 540, t: 40, b: 320 };
  const x = linear(0, 1500, p.l, p.r);
  const lo = 3.8, hi = 5.4;
  const y = linear(lo, hi, p.b, p.t);
  const yt = [3.8, 4.0, 4.2, 4.4, 4.6, 4.8, 5.0, 5.2];
  let b = frame(p, x, y, [0, 250, 500, 750, 1000, 1250, 1500], yt, (t) => `${t}`, (t) => t.toFixed(1), "step", "val loss (mean of two runs)");
  b += refline(p, y(BIGRAM), `bigram (M3) ${BIGRAM}`, true);
  b += `<clipPath id="c"><rect x="${p.l}" y="${p.t}" width="${p.r - p.l}" height="${p.b - p.t}"/></clipPath>`;
  for (const c of curves) {
    const col = RAMP[Ls.indexOf(c.L)];
    b += poly(c.pts.map(([s, v]) => [x(s), y(v)]), col, 2, `clip-path="url(#c)"`);
    const [s, v] = c.pts.at(-1);
    b += dot(x(s), y(v), col, 3.5);
    b += text(x(s) + 10, y(v) + 4, `${c.L} ${c.L === 1 ? "block" : "blocks"}  ${v.toFixed(3)}`, { color: INK });
  }
  b += text(p.l, 24, "Val loss by depth, C = 256, T = 64; step 0 (ln V ≈ 7.05) is off the top", { color: INK, size: 13 });
  write("m6-depth.svg", svg(W, H, b, "Depth sweep", curves.map((c) => `${c.L} blocks: ${c.pts.at(-1)[1].toFixed(3)}`).join("; ")));
}

// ---------- E4: German against English ----------
function corpus() {
  const f = path.join(DATA, "corpus.csv");
  if (!exists(f)) return;
  const d = csv(f).filter((r) => r.label);
  // rows: label (de/en), checkpoint (…L0…/…L4…), val_loss, bits_per_byte, unigram_bits_per_byte
  const get = (lang, L, key) => mean(d.filter((r) => r.label === lang && r.checkpoint.includes(`L${L}-`)).map((r) => r[key]));
  const unig = (lang) => d.find((r) => r.label === lang).unigram_bits_per_byte;
  const groups = [
    { name: "unigram", de: unig("de"), en: unig("en") },
    { name: "0 blocks", de: get("de", 0, "bits_per_byte"), en: get("en", 0, "bits_per_byte") },
    { name: "4 blocks", de: get("de", 4, "bits_per_byte"), en: get("en", 4, "bits_per_byte") },
  ];
  const W = 640, H = 340, p = { l: 72, r: 610, t: 56, b: 280 };
  const top = Math.ceil(Math.max(...groups.flatMap((g) => [g.de, g.en])) * 2) / 2;
  const y = linear(0, top, p.b, p.t);
  let b = text(p.l, 24, "Bits per byte of val text (lower is better), mean of two runs", { color: INK, size: 13 });
  for (let t = 0; t <= top + 1e-9; t += 0.5) {
    b += `<line x1="${p.l}" x2="${p.r}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}" stroke="${GRID}"/>`;
    b += text(p.l - 8, y(t) + 4, t.toFixed(1), { anchor: "end", size: 11 });
  }
  const slot = (p.r - p.l) / groups.length, bw = 56;
  groups.forEach((g, i) => {
    const cx = p.l + slot * (i + 0.5);
    [["de", BLUE, -1], ["en", ORANGE, 1]].forEach(([k, col, side]) => {
      const x0 = cx + (side < 0 ? -bw - 1 : 1), top = y(g[k]), h = p.b - top;
      b += `<path d="M${x0.toFixed(1)},${p.b} v${-(h - 4).toFixed(1)} a4,4 0 0 1 4,-4 h${bw - 8} a4,4 0 0 1 4,4 v${(h - 4).toFixed(1)} z" fill="${col}"/>`;
      b += text(x0 + bw / 2, top - 6, g[k].toFixed(2), { anchor: "middle", color: INK, size: 11 });
    });
    b += text(cx, p.b + 20, g.name, { anchor: "middle", color: INK });
  });
  b += `<line x1="${p.l}" x2="${p.r}" y1="${p.b}" y2="${p.b}" stroke="${AXIS}"/>`;
  b += `<rect x="${p.r - 150}" y="36" width="10" height="10" rx="2" fill="${BLUE}"/>` + text(p.r - 134, 45, "German", { color: INK, size: 11 });
  b += `<rect x="${p.r - 76}" y="36" width="10" height="10" rx="2" fill="${ORANGE}"/>` + text(p.r - 60, 45, "English", { color: INK, size: 11 });
  write("m6-corpus.svg", svg(W, H, b, "German against English in bits per byte", groups.map((g) => `${g.name}: de ${g.de.toFixed(2)}, en ${g.en.toFixed(2)}`).join("; ")));
}

temperature();
repetition();
nucleus();
const w = width();
depth();
corpus();
