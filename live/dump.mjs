// node live/dump.mjs <folder of one day> <date> <settings.json> <out>  — the day's readings as out.bin + out.json
import { readFileSync, writeFileSync } from "node:fs";
import { loadDay } from "./load.mjs";
import { readings, T } from "./engine.js";

const [folder, date, settings, out] = process.argv.slice(2);
const cfg = JSON.parse(readFileSync(settings, "utf8"));
const { day, rows } = await loadDay(folder, date, cfg);
const cols = readings(day, cfg, rows);
const names = cols ? [...cols.keys()] : [];
const all = new Float32Array(names.length * T);
names.forEach((n, i) => all.set(cols.get(n), i * T));
writeFileSync(`${out}.bin`, Buffer.from(all.buffer));
writeFileSync(`${out}.json`, JSON.stringify({ names, rows }));
