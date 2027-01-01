// node --expose-gc live/check.mjs <day folder> <date> <settings.json> <rows>  — reads a day the way the site does and
// says how much memory and time that takes
import { createReadStream, readFileSync, existsSync } from "node:fs";
import { createGunzip } from "node:zlib";
import { join } from "node:path";
import { readFile, readings } from "./engine.js";

const [folder, date, settings, rows] = process.argv.slice(2);
const cfg = JSON.parse(readFileSync(settings, "utf8"));
const used = () => { global.gc(); global.gc(); const m = process.memoryUsage(); return Math.round((m.heapUsed + m.external) / 1048576); };
const base = used();
const day = { date, files: new Map(), weights: null };
let peak = 0, began = Date.now();
for (const name of JSON.parse(readFileSync(join(folder, "queue.json"), "utf8"))) {
  if (!existsSync(join(folder, name))) continue;
  const file = new Map();
  day.files.set(name, file);
  const stream = createReadStream(join(folder, name)).pipe(createGunzip());
  stream.setEncoding("utf8");
  const newest = await readFile(file, stream);
  const m = process.memoryUsage();
  peak = Math.max(peak, Math.round((m.heapUsed + m.external) / 1048576) - base);
  console.log(`${name}: newest minute row ${newest}`);
}
console.log(`day read: ${used() - base} MB held (highest seen while reading ${peak} MB), ${Date.now() - began} ms`);
const weights = join(folder, "constituents.json");
if (existsSync(weights)) {
  const list = JSON.parse(readFileSync(weights, "utf8")).NIFTY50;
  if (list) day.weights = Object.fromEntries(list.map((r) => [r.symbol, Number(r.weight_pct) || 0]));
}
began = Date.now();
const cols = readings(day, cfg, Number(rows));
console.log(`readings: ${cols ? cols.size : "none"}, ${used() - base} MB held, ${Date.now() - began} ms`);
if (cols) {
  for (const t of [Number(rows) - 30, Number(rows) - 6, Number(rows) - 1]) {
    let have = 0;
    for (const c of cols.values()) if (Number.isFinite(c[t])) have++;
    console.log(`minute row ${t}: ${have} readings have a value`);
  }
}
// the readings themselves, for the owner to try the model on (only ever saved locked)
if (cols) {
  const names = [...cols.keys()], all = new Float32Array(names.length * 375);
  names.forEach((n, i) => all.set(cols.get(n), i * 375));
  const { writeFileSync } = await import("node:fs");
  const { gzipSync } = await import("node:zlib");
  writeFileSync(join(folder, "readings.bin"), gzipSync(Buffer.from(all.buffer)));
  writeFileSync(join(folder, "names.json"), JSON.stringify({ names, rows: Number(rows) }));
}
