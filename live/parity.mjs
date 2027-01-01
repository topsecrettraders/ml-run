// node live/parity.mjs <folder of one day> <date> <model.json> <out.json>  — runs the site's code on recorded files
import { readFileSync, writeFileSync } from "node:fs";
import { loadDay } from "./load.mjs";
import { chance, readings, unpack, T } from "./engine.js";

const [folder, date, modelFile, outFile] = process.argv.slice(2);
const model = unpack(JSON.parse(readFileSync(modelFile, "utf8")));
const began = Date.now();
const { day, rows } = await loadDay(folder, date, model);
const read = Date.now();
const cols = readings(day, model, rows);
const built = Date.now();
const said = [];
for (let t = 0; t < T; t++) {
  const made = t < rows ? chance(model, cols, t) : null;
  said.push(made ? made.map((x) => [x.p, ...x.each]) : null);
}
writeFileSync(outFile, JSON.stringify({ said, ms: { read: read - began, readings: built - read, model: Date.now() - built } }));
