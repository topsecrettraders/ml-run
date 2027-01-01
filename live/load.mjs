// Reads one downloaded day folder the way the site reads the storage.
import { createReadStream, readdirSync, readFileSync, existsSync } from "node:fs";
import { createGunzip } from "node:zlib";
import { join } from "node:path";
import { readFile } from "./engine.js";

export async function loadDay(folder, date, cfg = {}) {
  const root = cfg.root || "NIFTY";
  const day = { date, files: new Map(), weights: null };
  let rows = 0;
  for (const sub of [root, "stocks"]) {
    if (!existsSync(join(folder, sub))) continue;
    for (const f of readdirSync(join(folder, sub)).sort()) {
      const name = `${sub}/${f}`, file = new Map();
      day.files.set(name, file);
      const stream = createReadStream(join(folder, name)).pipe(createGunzip());
      stream.setEncoding("utf8");
      const newest = await readFile(file, stream);
      if (name === `${root}/spot.json.gz`) rows = newest + 1;
    }
  }
  const weights = join(folder, "constituents.json");
  if (existsSync(weights)) {
    const list = JSON.parse(readFileSync(weights, "utf8"))[cfg.cons || "NIFTY50"];
    if (list) day.weights = Object.fromEntries(list.map((r) => [r.symbol, Number(r.weight_pct) || 0]));
  }
  return { day, rows };
}
