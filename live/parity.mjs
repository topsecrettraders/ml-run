// node live/parity.mjs <folder of one day> <date> <model.json> <out.json>  — runs the live code on recorded files
import { createReadStream, readdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { createGunzip } from "node:zlib";
import { join } from "node:path";
import { chance, readFile, readings, unpack, T } from "./engine.js";

const [folder, date, modelFile, outFile] = process.argv.slice(2);
const model = unpack(JSON.parse(readFileSync(modelFile, "utf8")));
const day = { date, files: new Map(), weights: null };
let rows = 0;
const names = [];
for (const sub of ["NIFTY", "stocks"]) {
  if (!existsSync(join(folder, sub))) continue;
  for (const f of readdirSync(join(folder, sub))) if (f !== "futures.json.gz") names.push(`${sub}/${f}`);
}
const began = Date.now();
for (const name of names) {
  const file = new Map();
  day.files.set(name, file);
  const stream = createReadStream(join(folder, name)).pipe(createGunzip());
  stream.setEncoding("utf8");
  const newest = await readFile(file, stream);
  if (name === "NIFTY/spot.json.gz") rows = newest + 1;
}
const weights = join(folder, "constituents.json");
if (existsSync(weights)) {
  const list = JSON.parse(readFileSync(weights, "utf8")).NIFTY50;
  if (list) day.weights = Object.fromEntries(list.map((r) => [r.symbol, Number(r.weight_pct) || 0]));
}
const read = Date.now();
const cols = readings(day, model, rows);
const built = Date.now();
const said = [];
for (let t = 0; t < T; t++) {
  const made = t < rows ? chance(model, cols, t) : null;
  said.push(made ? made.map((x) => [x.p, x.trees, x.net, x.past]) : null);
}
const sample = {};
for (const t of [20, 100, 200, 300, T - 1]) {
  sample[t] = model.cols.map((n) => { const c = cols.get(n); const v = c ? c[t] : undefined; return v === undefined ? "missing" : Number.isNaN(v) ? null : v; });
}
writeFileSync(outFile, JSON.stringify({ said, sample, ms: { read: read - began, readings: built - read, learner: Date.now() - built } }));
