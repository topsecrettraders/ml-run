// Recorded day files -> readings -> the model's chance of "up". The same file builds the readings for training
// and runs on the site, so the two cannot differ. It holds no flow calculations of its own: they arrive inside
// the settings it is given.

export const T = 375;
const FIRST = 9 * 60 + 15, START = 5;
const LEGS = ["cb", "cs", "pb", "ps"];
const FLOWS = ["Net", "Overall", "Absolute"];
const OFFSETS = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];
const WINDOWS = [1, 3, 5, 999];
const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
const TOP = 10;

const nans = () => new Float64Array(T).fill(NaN);
const small = () => new Float32Array(T).fill(NaN); // recorded readings are kept small: the server has little memory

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

const series = (fn) => { const v = new Float64Array(T); for (let t = 0; t < T; t++) v[t] = fn(t); return v; };
const share = (n, d) => (d > 0 ? (100 * n) / d : NaN);
const logRatio = (a, b) => (a > 0 && b > 0 ? 100 * Math.log(a / b) : NaN);
const diff = (a, w) => series((t) => (t >= w ? a[t] - a[t - w] : NaN));

/** A table of named columns. */
function writer() {
  const cols = new Map();
  const put = (name, fn) => {
    const v = new Float32Array(T);
    for (let t = 0; t < T; t++) { const x = fn(t); v[t] = Number.isFinite(x) ? x : NaN; }
    cols.set(name, v);
  };
  /** A series and, as asked, its recent average, its changes and its change since 9:20. */
  const shaped = (name, m, { avg = [], ch = [], open = false } = {}) => {
    put(name, (t) => m[t]);
    for (const w of avg) put(`${name} avg${w}`, (t) => {
      if (t < w - 1) return NaN;
      let s = 0;
      for (let i = t - w + 1; i <= t; i++) s += m[i];
      return s / w;
    });
    for (const w of ch) put(`${name} ch${w}`, (t) => (t >= w ? m[t] - m[t - w] : NaN));
    if (open) put(`${name} open`, (t) => (t >= START ? m[t] - m[START] : NaN));
  };
  return { cols, put, shaped };
}

const firstSym = (bucket) => (bucket ? bucket.syms.values().next().value : undefined);

/** Buyers and sellers waiting, one value a minute; NaN until there is something. */
function quantities(a, rows) {
  const b = clean(ffill(a.b), rows), s = clean(ffill(a.s), rows), outB = nans(), outS = nans();
  for (let t = 0; t < T; t++) {
    const bv = Number.isNaN(b[t]) ? 0 : b[t], sv = Number.isNaN(s[t]) ? 0 : s[t];
    if (bv + sv > 0) { outB[t] = bv; outS[t] = sv; }
  }
  return [outB, outS];
}

/** The flow of one set of totals {cb, cs, pb, ps}, as a percentage of what it is a share of. */
function flowPct(tot, sums, name) {
  const [num, den] = sums[name];
  let n = 0, d = 0;
  for (const k in num) n += tot[k] * num[k];
  for (const k in den) d += tot[k] * den[k];
  return share(n, d);
}

// ---------------------------------------------------------------- index options, strike by strike around ATM
const METRICS = ["cb%", "cs%", "pb%", "ps%", "Net%", "Overall%", "Absolute%"];

function metrics(tot, sums, out) {
  const all = tot.cb + tot.cs + tot.pb + tot.ps;
  out[0] = share(tot.cb, all); out[1] = share(tot.cs, all); out[2] = share(tot.pb, all); out[3] = share(tot.ps, all);
  for (let i = 0; i < 3; i++) out[4 + i] = flowPct(tot, sums, FLOWS[i]);
  return out;
}

function optionReadings(w, tag, ch, spot, sums) {
  const K = ch.k.length;
  const atm = new Int32Array(T).fill(-1); // the strike nearest the spot: offset 0
  for (let t = 0; t < T; t++) {
    if (!Number.isFinite(spot[t])) continue;
    let best = 0;
    for (let i = 1; i < K; i++) if (Math.abs(ch.k[i] - spot[t]) < Math.abs(ch.k[best] - spot[t])) best = i;
    atm[t] = best;
  }
  // strike by strike
  const each = METRICS.map(() => Array.from({ length: K }, nans));
  const one = new Float64Array(METRICS.length);
  const size = Array.from({ length: K }, (_, i) => series((t) => ch.cb[i][t] + ch.cs[i][t] + ch.pb[i][t] + ch.ps[i][t]));
  for (let i = 0; i < K; i++) {
    for (let t = 0; t < T; t++) {
      metrics({ cb: ch.cb[i][t], cs: ch.cs[i][t], pb: ch.pb[i][t], ps: ch.ps[i][t] }, sums, one);
      for (let m = 0; m < METRICS.length; m++) each[m][i][t] = one[m];
    }
  }
  const around = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    let s = 0;
    for (const o of OFFSETS) { const i = atm[t] + o; if (atm[t] >= 0 && i >= 0 && i < K) s += size[i][t]; }
    around[t] = s;
  }
  for (const o of OFFSETS) {
    const at = (t) => { const i = atm[t] + o; return atm[t] >= 0 && i >= 0 && i < K ? i : -1; };
    const name = `opt:${tag} s${o > 0 ? "+" : ""}${o}`;
    for (let m = 0; m < METRICS.length; m++) {
      w.put(`${name} ${METRICS[m]}`, (t) => (at(t) < 0 ? NaN : each[m][at(t)][t]));
      for (const lag of [5, 15]) { // the change of the SAME strike
        w.put(`${name} ${METRICS[m]} ch${lag}`, (t) => (t >= lag && at(t) >= 0 ? each[m][at(t)][t] - each[m][at(t)][t - lag] : NaN));
      }
    }
    w.put(`${name} size%`, (t) => (at(t) < 0 ? NaN : share(size[at(t)][t], around[t])));
  }
  // which strike around ATM holds the most of each
  for (const leg of LEGS) {
    w.put(`opt:${tag} most ${leg}`, (t) => {
      if (atm[t] < 0) return NaN;
      let best = NaN, high = 0;
      for (const o of OFFSETS) { const i = atm[t] + o; if (i >= 0 && i < K && ch[leg][i][t] > high) { high = ch[leg][i][t]; best = o; } }
      return best;
    });
  }
  // windows of strikes: ATM-r .. ATM+r
  const cum = {};
  for (const leg of LEGS) {
    cum[leg] = new Float64Array((K + 1) * T);
    for (let t = 0; t < T; t++) for (let i = 0; i < K; i++) cum[leg][t * (K + 1) + i + 1] = cum[leg][t * (K + 1) + i] + ch[leg][i][t];
  }
  for (const r of WINDOWS) {
    const name = `opt:${tag} ${r === 999 ? "all" : "w" + r}`;
    const total = (t, when) => { // the strikes in range at minute t, as they stood at minute `when`
      const lo = r === 999 ? 0 : Math.max(atm[t] - r, 0), hi = r === 999 ? K : Math.min(atm[t] + r + 1, K);
      const out = {};
      for (const leg of LEGS) out[leg] = cum[leg][when * (K + 1) + hi] - cum[leg][when * (K + 1) + lo];
      return out;
    };
    const now = METRICS.map(nans);
    const then = {};
    for (let t = 0; t < T; t++) {
      if (atm[t] < 0) continue;
      metrics(total(t, t), sums, one);
      for (let m = 0; m < METRICS.length; m++) now[m][t] = one[m];
    }
    for (const lag of [5, 15, 60, 0]) { // 0: since 9:20
      then[lag] = METRICS.map(nans);
      for (let t = START; t < T; t++) {
        const when = lag ? t - lag : START;
        if (atm[t] < 0 || when < 0) continue;
        metrics(total(t, when), sums, one);
        for (let m = 0; m < METRICS.length; m++) then[lag][m][t] = one[m];
      }
    }
    for (let m = 0; m < METRICS.length; m++) {
      w.shaped(`${name} ${METRICS[m]}`, now[m], { avg: [15] });
      for (const lag of [5, 15, 60]) w.put(`${name} ${METRICS[m]} ch${lag}`, (t) => now[m][t] - then[lag][m][t]);
      w.put(`${name} ${METRICS[m]} open`, (t) => now[m][t] - then[0][m][t]);
    }
    if (r === 5 || r === 999) { // how much the quantities themselves grew
      for (const leg of LEGS) {
        for (const lag of [5, 15, 30, 0]) {
          w.put(`${name} ${leg} grow${lag || "open"}`, (t) => {
            const when = lag ? t - lag : START;
            return t >= START && when >= 0 && atm[t] >= 0 ? logRatio(total(t, t)[leg], total(t, when)[leg]) : NaN;
          });
        }
      }
    }
  }
}

// ---------------------------------------------------------------- all readings of one day
/**
 * day: { date, files: Map(fileName -> Map of buckets), weights: {SYM: weight} | null }
 * cfg (the model, or the training settings): sums, members, top, weights. rows = minutes that hold data.
 */
export function readings(day, cfg, rows = T) {
  const w = writer(), sums = cfg.sums;
  const root = cfg.root || "NIFTY", spotFile = day.files.get(`${root}/spot.json.gz`);
  const spotSym = spotFile ? firstSym([...spotFile.values()][0]) : undefined;
  if (!spotSym) return null;
  const spot = ffill(spotSym.p);

  // spot: only its changes, never its level
  for (const lag of [1, 3, 5, 10, 15, 30, 60]) w.put(`spot:ch${lag}`, (t) => (t >= lag ? spot[t] - spot[t - lag] : NaN));
  let open = NaN, high = -Infinity, low = Infinity;
  const fromOpen = nans(), fromHigh = nans(), fromLow = nans();
  for (let t = 0; t < T; t++) {
    const p = spot[t];
    if (!Number.isFinite(p)) continue;
    if (Number.isNaN(open)) open = p;
    high = Math.max(high, p); low = Math.min(low, p);
    fromOpen[t] = p - open; fromHigh[t] = p - high; fromLow[t] = p - low;
  }
  w.put("spot:open", (t) => fromOpen[t]);
  w.put("spot:below day high", (t) => fromHigh[t]);
  w.put("spot:above day low", (t) => fromLow[t]);

  // the index's options: current and next expiry (some have only one recorded)
  const head = `${root}/option-`;
  const exps = [...day.files.keys()].filter((n) => n.startsWith(head)).map((n) => n.slice(head.length, -8))
    .filter((e) => e >= day.date).sort();
  if (!exps.length) return null;
  for (const [tag, e] of [["C", exps[0]], ["N", exps[1]]]) {
    if (!e) continue;
    const file = day.files.get(`${head}${e}.json.gz`);
    const ch = file && readChain([...file.values()].map((b) => b.syms), root, e, rows);
    if (ch) optionReadings(w, tag, ch, spot, sums);
  }

  // the index's futures: buyers and sellers, how many times, the difference and how they change
  const futFile = day.files.get(`${root}/futures.json.gz`);
  const contracts = futFile ? [...futFile.values()].filter((b) => b.expiry.slice(-10) >= day.date)
    .sort((a, b) => (a.expiry.slice(-10) < b.expiry.slice(-10) ? -1 : 1)).slice(0, 2) : [];
  contracts.forEach((bucket, n) => {
    const a = firstSym(bucket), tag = n ? "next" : "near";
    if (!a) return;
    const [b, s] = quantities(a, rows), price = ffill(a.p);
    const times = series((t) => logRatio(b[t], s[t]));
    const pct = series((t) => share(b[t] - s[t], b[t] + s[t]));
    const gap = series((t) => b[t] - s[t]);
    w.shaped(`fut:${tag} times`, times, { avg: [15], ch: [5, 15, 30], open: true });
    w.shaped(`fut:${tag} pct`, pct, { avg: [15], ch: [1, 5, 15, 30], open: true });
    w.shaped(`fut:${tag} difference`, gap, { avg: [15], ch: [1, 5, 15, 30, 60], open: true });
    for (const lag of [5, 15, 30, 0]) {
      w.put(`fut:${tag} buyers grow${lag || "open"}`, (t) => (t >= START && t >= lag ? logRatio(b[t], b[lag ? t - lag : START]) : NaN));
      w.put(`fut:${tag} sellers grow${lag || "open"}`, (t) => (t >= START && t >= lag ? logRatio(s[t], s[lag ? t - lag : START]) : NaN));
    }
    const basis = series((t) => price[t] - spot[t]);
    for (const lag of [5, 15, 60]) w.put(`fut:${tag} premium ch${lag}`, (t) => (t >= lag ? basis[t] - basis[t - lag] : NaN));
    w.put(`fut:${tag} premium open`, (t) => (t >= START ? basis[t] - basis[START] : NaN));
  });

  stockReadings(w, day, cfg, rows);
  return w.cols;
}

const SEGMENTS = [["NSE", "EQ"], ["BSE", "BEQ"], ["fut", "FUT"]];

function stockReadings(w, day, cfg, rows) {
  const sums = cfg.sums, { members, top } = cfg;
  const weights = day.weights || cfg.weights;
  const wt = members.map((s) => weights[s] || 0);
  const whole = Math.max(wt.reduce((a, b) => a + b, 0), 1e-9);
  const data = Object.fromEntries(SEGMENTS.map(([k]) => [k, members.map(() => null)]));
  const options = top.map(() => null); // per top stock: per range: {Absolute, Overall, sums for the aggregate}
  members.forEach((sym, j) => {
    const file = day.files.get(`stocks/${sym}.json.gz`);
    if (!file) return;
    const buckets = [...file.values()];
    const futs = buckets.filter((b) => b.expiry.startsWith("Stock Fut"))
      .sort((a, b) => (a.expiry.slice(-10) < b.expiry.slice(-10) ? -1 : 1));
    const found = { NSE: firstSym(file.get("NSE|Stock Cash")), BSE: firstSym(file.get("BSE|Stock Cash")), fut: firstSym(futs[0]) };
    for (const [k] of SEGMENTS) {
      const a = found[k];
      if (!a) continue;
      const [b, s] = quantities(a, rows);
      data[k][j] = { b, s, p: ffill(a.p) };
    }
    const i = top.indexOf(sym);
    if (i < 0 || !found.NSE) return;
    const keys = buckets.filter((b) => b.expiry.startsWith("Option")).sort((a, b) => (a.expiry.slice(7) < b.expiry.slice(7) ? -1 : 1));
    if (!keys.length) return;
    const ch = readChain([keys[0].syms], sym, keys[0].expiry.slice(7), rows);
    if (ch) options[i] = panel(ch, ffill(found.NSE.p), sums);
  });

  // the three aggregate values; what counts for and against, and by what it is multiplied, comes with the settings
  const how = cfg.agg;
  const value = {};
  for (const [k, label] of SEGMENTS) {
    const net = nans(), pct = nans(), green = nans(), times = nans();
    for (let t = 0; t < T; t++) {
      let n = 0, gross = 0, there = 0, up = 0, buy = 0, sell = 0;
      for (let j = 0; j < members.length; j++) {
        const d = data[k][j];
        if (!d || !Number.isFinite(d.b[t]) || !(d.p[t] > 0)) continue;
        const q = { b: d.b[t], s: d.s[t], p: d.p[t], w: wt[j] };
        let f = 1, a = 0, m = 0;
        for (const x of how.times) f *= q[x];
        for (const x of how.plus) a += q[x];
        for (const x of how.minus) m += q[x];
        n += (a - m) * f; gross += (a + m) * f; buy += a * f; sell += m * f; there += wt[j];
        if (a > m) up += wt[j];
      }
      if (there < 0.9 * whole) continue;
      net[t] = n / how.scale; pct[t] = share(n, gross); green[t] = share(up, there); times[t] = logRatio(buy, sell);
    }
    value[label] = net;
    w.shaped(`agg:${label} value`, net, { avg: [5, 15], ch: [1, 5, 15, 30, 60], open: true });
    w.shaped(`agg:${label} pct`, pct, { avg: [15], ch: [5, 15, 30], open: true });
    w.shaped(`agg:${label} weight green`, green, { avg: [15], ch: [15] });
    w.shaped(`agg:${label} times`, times, { ch: [15] });
  }
  w.put("agg:how many of the three are up", (t) => {
    let s = 0;
    for (const k of ["FUT", "EQ", "BEQ"]) { if (!Number.isFinite(value[k][t])) return NaN; s += value[k][t] > 0 ? 1 : 0; }
    return s;
  });
  w.put("agg:FUT and EQ, the smaller", (t) => Math.min(value.FUT[t], value.EQ[t]));
  w.put("agg:FUT and EQ, the bigger", (t) => Math.max(value.FUT[t], value.EQ[t]));
  w.put("agg:all three added", (t) => value.FUT[t] + value.EQ[t] + value.BEQ[t]);

  // buyers against sellers by quantity, stock by stock and all together
  const big = members.map((s, j) => (top.includes(s) ? wt[j] : 0));
  for (const [k] of SEGMENTS) {
    const pct = members.map((_, j) => (data[k][j] ? series((t) => share(data[k][j].b[t] - data[k][j].s[t], data[k][j].b[t] + data[k][j].s[t])) : nans()));
    for (const [group, gw] of [["all", wt], ["top", big]]) {
      w.shaped(`cash:${k} ${group} by weight`, weighted(pct, gw), { avg: [15], ch: [5, 15], open: true });
      const up = pct.map((c) => c.map((v) => (Number.isFinite(v) ? (v > 0 ? 100 : -100) : NaN)));
      w.shaped(`cash:${k} ${group} more buyers`, weighted(up, gw.map((v) => (v > 0 ? 1 : 0))), { avg: [15], ch: [15] });
    }
    for (const sym of top) {
      const j = members.indexOf(sym);
      w.shaped(`cash:${k} ${sym}`, j < 0 ? nans() : pct[j], { ch: [15] });
    }
  }
  // how the shares themselves moved (changes only)
  for (const lag of [5, 15, 60, 0]) {
    const moved = members.map((_, j) => {
      const d = data.NSE[j];
      return d ? series((t) => { const a = lag ? t - lag : START; return t >= START && a >= 0 && d.p[a] > 0 ? (100 * (d.p[t] - d.p[a])) / d.p[a] : NaN; }) : nans();
    });
    w.put(`cash:price all ${lag || "open"}`, ((m) => (t) => m[t])(weighted(moved, wt)));
    w.put(`cash:price top ${lag || "open"}`, ((m) => (t) => m[t])(weighted(moved, big)));
  }

  // the stocks panel: absolute and overall flow of the big stocks, red or green
  const ow = top.map((s) => weights[s] || 0);
  for (const flow of ["Absolute", "Overall"]) {
    for (let r = 1; r <= 5; r++) {
      const pct = options.map((o) => (o ? series((t) => share(o[r][flow][0][t], o[r][flow][1][t])) : nans()));
      const colour = series((t) => {
        let s = 0, seen = 0;
        for (const c of pct) if (Number.isFinite(c[t])) { seen++; s += c[t] > 0 ? 1 : c[t] < 0 ? -1 : 0; }
        return seen >= Math.ceil(0.7 * top.length) ? s : NaN;
      });
      const green = weighted(pct.map((c) => c.map((v) => (Number.isFinite(v) ? (v > 0 ? 100 : -100) : NaN))), ow);
      const total = series((t) => {
        let n = 0, d = 0;
        for (const o of options) if (o && o[r][flow][1][t] > 0) { n += o[r][flow][0][t]; d += o[r][flow][1][t]; }
        return share(n, d);
      });
      const more = r === 2 || r === 5 ? { avg: [15], ch: [5, 15], open: true } : {};
      w.shaped(`stk:${flow} ±${r} green minus red`, colour, more);
      w.shaped(`stk:${flow} ±${r} weight green`, green, more);
      w.shaped(`stk:${flow} ±${r} together`, total, more);
      if (r === 2 || r === 5) top.forEach((sym, i) => w.shaped(`stk:${flow} ±${r} ${sym}`, pct[i], { avg: [15], ch: [15] }));
    }
  }
}

/** One stock's totals over ATM±1..5 the way the stocks panel adds them: r strikes below the price and r from it up. */
function panel(ch, spot, sums) {
  const K = ch.k.length, out = {};
  for (let r = 1; r <= 5; r++) out[r] = { Absolute: [nans(), nans()], Overall: [nans(), nans()] };
  for (let t = 0; t < T; t++) {
    if (!(spot[t] > 0)) continue;
    let i = 0;
    while (i < K && ch.k[i] < spot[t]) i++;
    i = Math.min(i, K - 1);
    const tot = { cb: 0, cs: 0, pb: 0, ps: 0 };
    for (let r = 1; r <= 5; r++) {
      for (const j of [i - r, i + r - 1]) if (j >= 0 && j < K) for (const leg of LEGS) tot[leg] += ch[leg][j][t];
      for (const flow of ["Absolute", "Overall"]) {
        const [num, den] = sums[flow];
        let n = 0, d = 0;
        for (const k in num) n += tot[k] * num[k];
        for (const k in den) d += tot[k] * den[k];
        out[r][flow][0][t] = n;
        out[r][flow][1][t] = d;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- the model
function bytes(b64) {
  const s = atob(b64), out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out.buffer;
}

/** Turns the packed model (parsed JSON) into typed arrays. Done once. */
export function unpack(m) {
  const f32 = (x) => new Float32Array(bytes(x));
  const i16 = (x) => new Int16Array(bytes(x));
  const i8 = (x) => new Int8Array(bytes(x));
  return {
    ...m,
    spaces: m.spaces.map((s) => ({
      ...s, mean: f32(s.mean), std: f32(s.std),
      pca: s.pca && {
        ...s.pca, mean: f32(s.pca.mean), comps: s.pca.comps.map((c) => ({ scale: c.scale, v: i16(c.v) })),
        bank: { scale: s.pca.bank.scale, v: i8(s.pca.bank.v) }, moves: s.pca.moves.map((x) => new Int8Array(bytes(x))),
      },
    })),
    voters: m.voters.map((list) => list.map((v) => {
      if (v.kind === "net") return { ...v, nets: v.nets.map((net) => net.map((l) => ({ w: f32(l.w), b: f32(l.b), rows: l.rows, cols: l.cols }))) };
      if (v.kind === "line") return { ...v, w: f32(v.w) };
      return v;
    })),
  };
}

function tree(t, x) {
  let i = 0;
  while (t.f[i] >= 0) {
    const v = x[t.f[i]];
    let left;
    if (Number.isNaN(v)) left = t.m[i] ? t.d[i] === 1 : 0 <= t.t[i];
    else left = v <= t.t[i];
    i = left ? t.l[i] : t.r[i];
  }
  return t.t[i];
}

const sigmoid = (v) => 1 / (1 + Math.exp(-v));

function net(layers, q) {
  let a = q;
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

/** The readings of one minute in the shape one space needs: raw, scaled and (if it has one) squeezed. */
function view(space, found, t) {
  const n = space.cols.length;
  const x = new Float64Array(n), z = new Float64Array(n);
  let any = false;
  const step = Math.max(1, Math.floor(n / 200));
  for (let j = 0; j < n; j++) {
    const col = found[j];
    x[j] = col ? col[t] : NaN;
    if (j % step === 0 && Number.isFinite(x[j])) any = true;
    let v = Math.fround(Math.fround(x[j] - space.mean[j]) / space.std[j]);
    v = v > 4 ? 4 : v < -4 ? -4 : v;
    z[j] = Number.isNaN(v) ? 0 : v;
  }
  if (!space.pca) return { x, z, any };
  const { pca } = space, dims = pca.comps.length, q = new Float64Array(dims);
  const centred = new Float64Array(n);
  for (let j = 0; j < n; j++) centred[j] = z[j] - pca.mean[j];
  for (let c = 0; c < dims; c++) {
    const { v, scale } = pca.comps[c];
    let s = 0;
    for (let j = 0; j < n; j++) s += centred[j] * v[j];
    q[c] = (s * scale) / pca.squeeze;
  }
  return { x, z, q, any };
}

/** Among the past minutes it was taught with, the `k` that looked most like this one (at most 25 from a day). */
function nearest(pca, q, voter, h) {
  const bank = pca.bank.v, scale = pca.bank.scale, width = pca.width ?? pca.comps.length, moves = pca.moves[h];
  const days = moves.length / T, near = [];
  const dist = new Float64Array(T), order = new Int32Array(T);
  for (let d = 0; d < days; d++) {
    for (let i = 0; i < T; i++) {
      let s = 0;
      const at = (d * T + i) * width;
      for (let c = 0; c < voter.dims; c++) { const e = q[c] - bank[at + c] * scale; s += e * e; }
      dist[i] = s;
      order[i] = i;
    }
    order.sort((a, b) => dist[a] - dist[b] || a - b);
    for (let i = 0; i < 25; i++) near.push([dist[order[i]], d * T + order[i]]);
  }
  near.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let up = 0, counted = 0;
  for (let i = 0; i < Math.min(voter.k, near.length); i++) {
    const move = moves[near[i][1]];
    if (move) { counted++; if (move > 0) up++; }
  }
  return up / Math.max(counted, 1);
}

/** The chance of "up" for each time ahead at the given minute, or null if there is not enough to go on. */
export function chance(model, cols, t) {
  if (t < START || t >= T) return null;
  if (model._from !== cols) {
    model._found = model.spaces.map((s) => s.cols.map((name) => cols.get(name) || null));
    model._from = cols;
  }
  const views = model.spaces.map((s, i) => view(s, model._found[i], t));
  if (!views.some((v) => v.any)) return null;
  return model.voters.map((list, h) => {
    let sum = 0;
    const each = [];
    for (const voter of list) {
      const s = views[voter.space];
      let p;
      if (voter.kind === "trees") {
        let raw = 0;
        for (const one of voter.trees) raw += tree(one, s.x);
        p = sigmoid(raw);
      } else if (voter.kind === "line") {
        let raw = voter.b;
        for (let j = 0; j < s.z.length; j++) raw += s.z[j] * voter.w[j];
        p = sigmoid(raw);
      } else if (voter.kind === "net") {
        p = 0;
        for (const layers of voter.nets) p += net(layers, s.q);
        p /= voter.nets.length;
      } else {
        p = nearest(model.spaces[voter.space].pca, s.q, voter, h);
      }
      each.push(p);
      sum += p;
    }
    return { p: sum / list.length, each };
  });
}
