// The live twin of mlcore/bias.py + mlcore/learn.py: recorded day files -> readings -> the learner's chance of "up".
// Holds no calculations of its own for the flows: they arrive inside the model. Checked against the Python code
// on real recordings by mlcore/export.py.

export const T = 375;
const FIRST = 9 * 60 + 15, START = 5;
const FLOWS = ["Overall", "Net", "Absolute"];
const LEGS = ["cb", "cs", "pb", "ps"];
const RANGES = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 999];
const STOCK_RANGES = [1, 2, 3, 4, 5, 10];
const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
const TOP = 10;

const nans = () => new Float64Array(T).fill(NaN);
const small = () => new Float32Array(T).fill(NaN); // recorded readings are kept small: the server has little memory
const rname = (r) => (r === 999 ? "all strikes" : "ATM±" + r);

// ---------------------------------------------------------------- reading a day file, one minute at a time
const MARK = /\{"exchange":("(?:[^"\\]|\\.)*"),"expiry":("(?:[^"\\]|\\.)*"),"minutes":\{|"(\d\d):(\d\d)":\{/g;

function last(v) {
  if (Array.isArray(v)) {
    for (let i = Math.min(v.length, 6) - 1; i >= 0; i--) if (v[i] !== null) return Math.fround(v[i]);
    return NaN;
  }
  return v === null || v === undefined ? NaN : Math.fround(v);
}

function lastPrice(v) {
  if (Array.isArray(v)) {
    for (let i = Math.min(v.length, 6) - 1; i >= 0; i--) if (v[i] !== null && v[i] > 0) return Math.fround(v[i]);
    return NaN;
  }
  return v > 0 ? Math.fround(v) : NaN;
}

/** `file` is a Map kept between calls; minutes before `from` are not read again. Returns the newest minute seen. */
export async function readFile(file, chunks, from = 0) {
  let buf = "", bucket = null, newest = -1;
  const drain = (final) => {
    let pos = 0;
    for (;;) {
      MARK.lastIndex = pos;
      const m = MARK.exec(buf);
      if (!m) { pos = Math.max(pos, final ? buf.length : buf.length - 400); break; }
      if (m[1] !== undefined) {
        const exchange = JSON.parse(m[1]), expiry = JSON.parse(m[2]), key = exchange + "|" + expiry;
        bucket = file.get(key);
        if (!bucket) file.set(key, (bucket = { exchange, expiry, syms: new Map() }));
        pos = m.index + m[0].length;
        continue;
      }
      const open = m.index + m[0].length - 1;
      const end = buf.startsWith("{}", open) ? open : buf.indexOf("}}", open);
      if (end < 0) { pos = m.index; break; }
      pos = end + 2;
      const i = Number(m[3]) * 60 + Number(m[4]) - FIRST;
      if (i < 0 || i >= T || !bucket) continue;
      if (i > newest) newest = i;
      if (i < from) continue;
      const data = JSON.parse(buf.slice(open, end + 2));
      for (const sym in data) {
        let a = bucket.syms.get(sym);
        if (!a) bucket.syms.set(sym, (a = { p: small(), b: small(), s: small() }));
        const d = data[sym];
        a.p[i] = lastPrice(d.p);
        a.b[i] = last(d.b);
        a.s[i] = last(d.s);
      }
    }
    buf = buf.slice(pos);
  };
  for await (const chunk of chunks) {
    buf += chunk;
    if (buf.length > 200000) drain(false);
  }
  drain(true);
  return newest;
}

// ---------------------------------------------------------------- small tools
function ffill(a) {
  const out = new Float64Array(a.length);
  let v = NaN;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isNaN(a[i])) v = a[i];
    out[i] = v;
  }
  return out;
}

const WIN = new Float64Array(15);
function median15(a, to) { // of the values that exist in a[to-14 .. to]; NaN with fewer than 5
  let n = 0;
  for (let i = Math.max(0, to - 14); i <= to; i++) {
    const v = a[i];
    if (Number.isNaN(v)) continue;
    let j = n++;
    while (j > 0 && WIN[j - 1] > v) { WIN[j] = WIN[j - 1]; j--; }
    WIN[j] = v;
  }
  if (n < 5) return NaN;
  return n & 1 ? WIN[n >> 1] : (WIN[(n >> 1) - 1] + WIN[n >> 1]) / 2;
}

function clean(x, rows) { // a value far from the previous 15 minutes is replaced by their middle
  const past = nans(), med = nans(), dev = nans(), out = new Float64Array(x);
  for (let i = 1; i < rows; i++) past[i] = x[i - 1];
  for (let i = 0; i < rows; i++) {
    med[i] = median15(past, i);
    dev[i] = Math.abs(past[i] - med[i]);
    const mad = median15(dev, i);
    if (mad > 0 && Math.abs(x[i] - med[i]) > 7 * 1.4826 * mad) out[i] = med[i];
  }
  return out;
}

const percent = (n, d) => {
  const out = nans();
  for (let t = 0; t < T; t++) if (d[t] > 0) out[t] = (100 * n[t]) / d[t];
  return out;
};

function weighted(cols, w) { // cols[stock][t]: average by weight, only when at least half the weight is there
  const out = nans();
  let all = 0;
  for (const v of w) all += v;
  const need = 0.5 * Math.max(all, 1e-9);
  for (let t = 0; t < T; t++) {
    let there = 0, sum = 0;
    for (let j = 0; j < cols.length; j++) {
      const v = cols[j][t];
      if (Number.isFinite(v)) { there += w[j]; sum += v * w[j]; }
    }
    if (there >= need) out[t] = sum / Math.max(there, 1e-9);
  }
  return out;
}

function strikeOf(sym, root, expiry) {
  const side = sym.slice(-2), body = sym.slice(0, -2);
  if (side !== "CE" && side !== "PE") return null;
  const y = expiry.slice(2, 4), mo = Number(expiry.slice(5, 7)), d = expiry.slice(8, 10);
  const heads = [root + d + MONTHS[mo - 1] + y, root + y + MONTHS[mo - 1], root + y + (mo < 10 ? String(mo) : "OND"[mo - 10]) + d];
  for (const head of heads) {
    if (body.startsWith(head)) {
      const rest = body.slice(head.length), k = Number(rest);
      if (rest && Number.isFinite(k)) return [k, side];
    }
  }
  const tail = /[\d.]+$/.exec(body);
  return tail ? [Number(tail[0]), side] : null;
}

/** buckets: the symbol maps of one expiry. Per strike call/put buy and sell quantities, or null if too few strikes. */
function readChain(buckets, root, expiry, rows) {
  const found = new Map();
  for (const syms of buckets) {
    for (const [sym, a] of syms) {
      const k = strikeOf(sym, root, expiry);
      if (k) found.set(k[0] + k[1], a);
    }
  }
  const strikes = [...new Set([...found.keys()].map((x) => Number(x.slice(0, -2))))].sort((a, b) => a - b);
  if (strikes.length < 3) return null;
  const ch = { k: strikes };
  for (const [side, s] of [["CE", "c"], ["PE", "p"]]) {
    for (const f of ["b", "s"]) {
      ch[s + f] = strikes.map((k) => {
        const a = found.get(k + side);
        const v = a ? clean(ffill(a[f]), rows) : new Float64Array(T);
        for (let t = 0; t < T; t++) if (Number.isNaN(v[t])) v[t] = 0;
        return v;
      });
    }
  }
  return ch;
}

function legTotals(ch, spot, ranges) {
  const K = ch.k.length, out = new Map();
  for (const r of ranges) out.set(r, { cb: new Float64Array(T), cs: new Float64Array(T), pb: new Float64Array(T), ps: new Float64Array(T) });
  const cum = new Float64Array(K + 1);
  for (let t = 0; t < T; t++) {
    const price = Number.isNaN(spot[t]) ? 0 : spot[t];
    let cut = 0;
    while (cut < K && ch.k[cut] < price) cut++;
    for (const n of LEGS) {
      for (let j = 0; j < K; j++) cum[j + 1] = cum[j] + ch[n][j][t];
      for (const r of ranges) {
        const lo = r === 999 ? 0 : Math.min(Math.max(cut - r, 0), K);
        const hi = r === 999 ? K : Math.min(Math.max(cut + r, 0), K);
        out.get(r)[n][t] = cum[hi] - cum[lo];
      }
    }
  }
  return out;
}

function flows(tot, sums) {
  const out = {};
  for (const name of FLOWS) {
    const [num, den] = sums[name];
    const n = new Float64Array(T), d = new Float64Array(T);
    for (const k in num) for (let t = 0; t < T; t++) n[t] += tot[k][t] * num[k];
    for (const k in den) for (let t = 0; t < T; t++) d[t] += tot[k][t] * den[k];
    out[name] = [n, d];
  }
  return out;
}

// ---------------------------------------------------------------- the table of readings
function table() {
  const cols = new Map();
  const put = (name, v) => cols.set(name, v);
  return {
    cols,
    add(names, mats, few) {
      for (let c = 0; c < names.length; c++) {
        const m = mats[c], name = names[c];
        const col = (fn) => {
          const v = new Float32Array(T);
          for (let t = 0; t < T; t++) { const x = fn(t); v[t] = Number.isFinite(x) ? x : NaN; }
          return v;
        };
        put(name + " (now)", col((t) => m[t]));
        for (const w of few ? [15] : [5, 15, 30, 60]) {
          put(`${name} (average ${w}m)`, col((t) => {
            if (t < w - 1) return NaN;
            let s = 0;
            for (let i = t - w + 1; i <= t; i++) s += m[i];
            return s / w;
          }));
        }
        for (const w of few ? [15] : [1, 3, 5, 10, 15, 30, 60]) put(`${name} (change ${w}m)`, col((t) => (t >= w ? m[t] - m[t - w] : NaN)));
        if (!few) put(name + " (since 9:20)", col((t) => (t >= START ? m[t] - m[START] : NaN)));
      }
    },
  };
}

function monthly(e, exps) {
  return Number(e.slice(8, 10)) >= 22 && !exps.some((x) => x > e && x.slice(0, 7) === e.slice(0, 7));
}

function firstSym(bucket) {
  return bucket ? bucket.syms.values().next().value : undefined;
}

/**
 * day: { date, files: Map(fileName -> Map of buckets), weights: {SYM: weight} | null }
 * model: needs sums, members, top, weights. rows = minutes that hold data.
 */
export function readings(day, model, rows = T) {
  const table_ = table(), sums = model.sums;
  const spotFile = day.files.get("NIFTY/spot.json.gz");
  const spotSym = spotFile ? firstSym([...spotFile.values()][0]) : undefined;
  if (!spotSym) return null;
  const spot = ffill(spotSym.p);

  // NIFTY option flows
  const exps = [...day.files.keys()].filter((n) => n.startsWith("NIFTY/option-")).map((n) => n.slice(13, -8))
    .filter((e) => e >= day.date).sort();
  if (!exps.length) return null;
  const want = {
    current: exps[0], next: exps[1], monthly: exps.slice(2).find((e) => monthly(e, exps)),
  };
  const totals = { current: null, next: null, monthly: null, "all expiries": null };
  for (const e of exps) {
    const ch = readChain([...day.files.get(`NIFTY/option-${e}.json.gz`).values()].map((b) => b.syms), "NIFTY", e, rows);
    if (!ch) continue;
    const tot = legTotals(ch, spot, RANGES);
    for (const g in want) if (want[g] === e) totals[g] = tot;
    if (!totals["all expiries"]) {
      totals["all expiries"] = new Map(RANGES.map((r) => [r, Object.fromEntries(LEGS.map((n) => [n, Float64Array.from(tot.get(r)[n])]))]));
    } else {
      for (const r of RANGES) for (const n of LEGS) { const into = totals["all expiries"].get(r)[n], v = tot.get(r)[n]; for (let t = 0; t < T; t++) into[t] += v[t]; }
    }
  }
  const names = [], cols = [];
  for (const g in totals) {
    for (const r of RANGES) {
      const made = totals[g] ? flows(totals[g].get(r), sums) : null;
      for (const name of FLOWS) {
        const n = made ? made[name][0] : nans(), d = made ? made[name][1] : nans();
        names.push(`${g} ${name} ${rname(r)}, number`, `${g} ${name} ${rname(r)}, %`);
        cols.push(n.map((v, t) => (d[t] > 0 ? v : NaN)), percent(n, d));
      }
    }
  }
  table_.add(names, cols, false);

  // stocks: buyers and sellers of cash and futures, and the option flows of the biggest
  const { members, top } = model;
  const weights = day.weights || model.weights;
  const seg = {};
  for (const k of ["NSE", "BSE", "fut", "next fut"]) seg[k] = [members.map(nans), members.map(nans)];
  const empty = () => Object.fromEntries(STOCK_RANGES.map((r) => [r, Object.fromEntries(FLOWS.map((n) => [n, [nans(), nans()]]))]));
  const options = Array.from({ length: TOP }, empty);
  members.forEach((sym, j) => {
    const file = day.files.get(`stocks/${sym}.json.gz`);
    if (!file) return;
    const buckets = [...file.values()];
    const futs = buckets.filter((b) => b.expiry.startsWith("Stock Fut"))
      .sort((a, b) => (a.expiry.slice(-10) < b.expiry.slice(-10) ? -1 : a.expiry.slice(-10) > b.expiry.slice(-10) ? 1 : 0)).slice(0, 2);
    const found = {
      NSE: firstSym(file.get("NSE|Stock Cash")), BSE: firstSym(file.get("BSE|Stock Cash")),
      fut: firstSym(futs[0]), "next fut": firstSym(futs[1]),
    };
    for (const k in found) {
      const a = found[k];
      if (!a) continue;
      const b = clean(ffill(a.b), rows), s = clean(ffill(a.s), rows);
      for (let t = 0; t < T; t++) {
        const bv = Number.isNaN(b[t]) ? 0 : b[t], sv = Number.isNaN(s[t]) ? 0 : s[t];
        if (bv + sv > 0) { seg[k][0][j][t] = bv; seg[k][1][j][t] = sv; }
      }
    }
    if (top.includes(sym) && found.NSE) {
      const keys = buckets.filter((b) => b.expiry.startsWith("Option"))
        .sort((a, b) => (a.expiry.slice(7) < b.expiry.slice(7) ? -1 : a.expiry.slice(7) > b.expiry.slice(7) ? 1 : 0));
      if (!keys.length) return;
      // every exchange's bucket of the nearest expiry is its own key; the first one is used
      const ch = readChain([keys[0].syms], sym, keys[0].expiry.slice(7), rows);
      if (!ch) return;
      const tot = legTotals(ch, ffill(found.NSE.p), STOCK_RANGES);
      options[top.indexOf(sym)] = Object.fromEntries(STOCK_RANGES.map((r) => [r, flows(tot.get(r), sums)]));
    }
  });

  const w = members.map((s) => weights[s] || 0);
  const big = members.map((s, j) => (top.includes(s) ? w[j] : 0));
  for (const [k, label] of [["NSE", "NSE cash"], ["BSE", "BSE cash"], ["fut", "near future"], ["next fut", "next future"]]) {
    const [b, s] = seg[k];
    const pct = members.map((_, j) => percent(b[j].map((v, t) => v - s[j][t]), b[j].map((v, t) => v + s[j][t])));
    const gn = [], gc = [];
    for (const [group, gw, mask] of [["all stocks", w, members.map(() => true)], ["top 10", big, big.map((v) => v > 0)]]) {
      const up = pct.map((c) => c.map((v) => (Number.isFinite(v) ? (v > 0 ? 1 : 0) : NaN)));
      const net = new Float64Array(T), both = new Float64Array(T);
      for (let j = 0; j < members.length; j++) {
        if (!mask[j]) continue;
        for (let t = 0; t < T; t++) {
          const sum = b[j][t] + s[j][t], diff = b[j][t] - s[j][t];
          if (!Number.isNaN(sum)) both[t] += sum;
          if (!Number.isNaN(diff)) net[t] += diff;
        }
      }
      gn.push(`${label}, ${group}: buyers against sellers by weight`, `${label}, ${group}: stocks with more buyers`, `${label}, ${group}: all quantities together`);
      gc.push(weighted(pct, gw), weighted(up, gw).map((v) => v * 200 - 100), percent(net, both));
    }
    table_.add(gn, gc, false);
    if (k !== "next fut") table_.add(members.map((sym) => `${label}, ${sym}: buyers against sellers`), pct, true);
  }

  const ow = Array.from({ length: TOP }, (_, i) => (i < top.length ? weights[top[i]] || 0 : 0));
  const on = [], oc = [];
  for (const r of STOCK_RANGES) {
    for (const name of FLOWS) {
      const each = [], tn = new Float64Array(T), td = new Float64Array(T);
      for (const o of options) {
        const [n, d] = o[r][name];
        each.push(percent(n, d));
        for (let t = 0; t < T; t++) if (d[t] > 0) { tn[t] += n[t]; td[t] += d[t]; }
      }
      on.push(`top 10 options ${name} ${rname(r)}: by weight`, `top 10 options ${name} ${rname(r)}: aggregate %`, `top 10 options ${name} ${rname(r)}: aggregate number`);
      oc.push(weighted(each, ow), percent(tn, td), tn.map((v, t) => (td[t] > 0 ? v : NaN)));
    }
  }
  table_.add(on, oc, false);
  const pn = [], pc = [];
  for (let i = 0; i < TOP; i++) {
    for (const name of FLOWS) {
      pn.push(`${i < top.length ? top[i] : i} options ${name} ATM±5`);
      pc.push(percent(...options[i][5][name]));
    }
  }
  table_.add(pn, pc, true);
  return table_.cols;
}

// ---------------------------------------------------------------- the learner
function bytes(b64) {
  const s = atob(b64), out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out.buffer;
}

/** Turns the packed model (parsed JSON) into typed arrays. Done once. */
export function unpack(m) {
  const f32 = (x) => new Float32Array(bytes(x));
  const i16 = (x) => new Int16Array(bytes(x));
  return {
    ...m,
    mean: f32(m.mean), std: f32(m.std), pcaMean: f32(m.pcaMean),
    comps: m.comps.map((c) => ({ scale: c.scale, v: i16(c.v) })),
    bank: { scale: m.bank.scale, v: i16(m.bank.v) },
    moves: m.moves.map((x) => new Int8Array(bytes(x))),
    nets: m.nets.map((h) => h.map((net) => net.map((l) => ({ w: f32(l.w), b: f32(l.b), rows: l.rows, cols: l.cols })))),
  };
}

function tree(t, x) {
  let i = 0;
  while (t.f[i] >= 0) {
    let v = x[t.f[i]];
    let left;
    if (Number.isNaN(v)) {
      if (t.m[i]) left = t.d[i] === 1;
      else left = 0 <= t.t[i];
    } else left = v <= t.t[i];
    i = left ? t.l[i] : t.r[i];
  }
  return t.t[i];
}

const sigmoid = (v) => 1 / (1 + Math.exp(-v));

function net(layers, x) {
  let a = x;
  for (let n = 0; n < layers.length; n++) {
    const l = layers[n], out = new Float64Array(l.cols);
    for (let j = 0; j < l.cols; j++) {
      let s = l.b[j];
      for (let i = 0; i < l.rows; i++) s += a[i] * l.w[i * l.cols + j];
      out[j] = n === layers.length - 1 ? sigmoid(s) : Math.max(0, s);
    }
    a = out;
  }
  return a[0];
}

/** The chance of "up" for each time ahead at the given minute, or null if there is not enough to go on. */
export function chance(model, cols, t) {
  const n = model.cols.length, dims = model.comps.length;
  if (t < START || t >= T) return null;
  if (!model._cols || model._from !== cols) {
    model._cols = model.cols.map((name) => cols.get(name) || null);
    model._from = cols;
  }
  const x = new Float64Array(n), z = new Float64Array(n);
  const step = Math.max(1, Math.floor(n / 200));
  let any = false;
  for (let j = 0; j < n; j++) {
    const col = model._cols[j];
    x[j] = col ? col[t] : NaN;
    if (j % step === 0 && Number.isFinite(x[j])) any = true;
    let v = Math.fround(Math.fround(x[j] - model.mean[j]) / model.std[j]);
    v = v > 4 ? 4 : v < -4 ? -4 : v;
    z[j] = (Number.isNaN(v) ? 0 : v) - model.pcaMean[j];
  }
  if (!any) return null;
  const q = new Float64Array(dims);
  for (let c = 0; c < dims; c++) {
    const { v, scale } = model.comps[c];
    let s = 0;
    for (let j = 0; j < n; j++) s += z[j] * v[j];
    q[c] = (s * scale) / model.squeeze;
  }

  // the past minutes that looked most like this one: at most 25 from any day, then the nearest 150
  const bank = model.bank.v, bs = model.bank.scale, near = [];
  const dist = new Float64Array(T), order = new Int32Array(T);
  for (let d = 0; d < model.days; d++) {
    for (let i = 0; i < T; i++) {
      let s = 0;
      const at = (d * T + i) * dims;
      for (let c = 0; c < dims; c++) { const e = q[c] - bank[at + c] * bs; s += e * e; }
      dist[i] = s;
      order[i] = i;
    }
    order.sort((a, b) => dist[a] - dist[b]);
    for (let i = 0; i < 25; i++) near.push([dist[order[i]], d * T + order[i]]);
  }
  near.sort((a, b) => a[0] - b[0]);
  near.length = Math.min(150, near.length);

  return model.horizons.map((_, h) => {
    let raw = 0;
    for (const t_ of model.trees[h]) raw += tree(t_, x);
    const byTrees = sigmoid(raw);
    let byNet = 0;
    for (const layers of model.nets[h]) byNet += net(layers, q);
    byNet /= model.nets[h].length;
    let up = 0, counted = 0;
    for (const [, row] of near) {
      const move = model.moves[h][row];
      if (move) { counted++; if (move > 0) up++; }
    }
    const byPast = up / Math.max(counted, 1);
    return { p: (byTrees + byNet + byPast) / 3, trees: byTrees, net: byNet, past: byPast };
  });
}
