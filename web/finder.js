"use strict";
/* The reaction finder of matengine/reactions for the browser: the same tables, rules and simulation, written again in JavaScript.
   tests/test_web.py checks that both give the same answers. Temperatures in K, energies in J, amounts in mol of formula units. */
const R = 8.314462618, EV = 96485.33, T0 = 298.15, T04 = T0 ** 4;
const GRID = Float64Array.from({ length: 471 }, (_, i) => 300 + 10 * i), LAST = GRID.length - 1;
const HOT = 1800, MELTS = 1.1, PREHEAT = 1000, VIOLENT = 2800, RISE = 300, GAS_IN = 100, CLOSE = 5;      // see finder.py
const SPEED = [6.6, .62, 2.8], WIDTH = 6e-4, ZELDOVICH = 4, SWITCH = .85, LIVES = .7, SPREAD = 300e3, CELL = 5e-5;      // see pellet.py
const HALOGENS = ["F", "Cl", "Br", "I"], ALKALI = new Set("Li Na K Rb Cs".split(" ")), FUELS = new Set("Fe Ti Ni Co Mn Cu Nb Ta W Mo Zr Si Al V Cr Sn".split(" "));
const FEEDS = new Set(["O", "S", "Se", "Te", "P", "As", "Sb", "Bi", ...HALOGENS]), BASE = new Set(["O", "H", ...ALKALI, "Mg", "Ca", "Sr", "Ba"]);
const TOXIC = new Set("As Ba Be Cd Hg Pb Tl Se Te Os Ni Co Cr Sb V".split(" "));
const CHARGE = {};
for (const [n, v] of Object.entries({
  1: "H Li Na K Rb Cs Ag", 2: "Be Mg Ca Sr Ba Zn Cd Hg", 3: "B Al Ga In Sc Y La Nd Sm Eu Gd Dy Ho Er Tm Yb Lu Cu Au Tl",
  4: "C Si Ge Sn Pb Ti Zr Hf Ce Pr Tb Fe Co Ni Rh Pd Pt", 5: "P As Sb Bi V Nb Ta Ir", 6: "S Se Te Cr Mo W Ru", 7: "Mn Re", 8: "Os" }))
  for (const e of v.split(" ")) CHARGE[e] = +n;

// ---- small tools ----------------------------------------------------------------------------------------------------------
const sum = v => v.reduce((a, b) => a + b, 0);
const subset = (a, b) => [...a].every(x => b.has(x));
const ascending = v => [...v].sort((a, b) => a - b);
const round = (x, n = 6) => Math.round(x * 10 ** n) / 10 ** n;
const byKeys = (a, b) => { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1; return 0 };
const sorted = (v, key) => v.map(x => [key(x), x]).sort((a, b) => byKeys(a[0], b[0])).map(x => x[1]);
const product = lists => lists.reduce((all, v) => all.flatMap(a => v.map(x => [...a, x])), [[]]);
function combinations(v, n, from = 0) {
  if (!n) return [[]];
  const out = [];
  for (let i = from; i <= v.length - n; i++) for (const rest of combinations(v, n - 1, i + 1)) out.push([v[i], ...rest]);
  return out;
}

/** Map of element -> amount from a formula such as "Ti3SiC2" or "CuSO4·5H2O". */
function parse(text) {
  const bad = () => { throw new Error(`cannot read the formula ${text}`) };
  const s = text.replace(/[₀-₉]/g, c => c.charCodeAt(0) - 0x2080).replace(/[\s_{}$]/g, ""), total = new Map();
  const add = (m, k, v) => m.set(k, (m.get(k) || 0) + v);
  for (const part of s.split(/[·•∙*]/)) {
    const [, factor, rest] = /^(\d+(?:\.\d+)?)?(.*)$/.exec(part), stack = [new Map()];
    const token = /([A-Z][a-z]?)(\d+(?:\.\d+)?)?|([(\[])|([)\]])(\d+(?:\.\d+)?)?/y;
    while (token.lastIndex < rest.length) {
      const m = token.exec(rest);
      if (!m || m[4] && stack.length < 2) bad();
      if (m[1]) add(stack.at(-1), m[1], +(m[2] || 1));
      else if (m[3]) stack.push(new Map());
      else for (const [k, v] of stack.pop()) add(stack.at(-1), k, v * (m[5] || 1));
    }
    if (stack.length !== 1 || !stack[0].size) bad();
    for (const [k, v] of stack[0]) add(total, k, v * (factor || 1));
  }
  if (Math.min(...total.values()) <= 0) bad();
  return total;
}

/** The one positive way to add up `columns` (lists of [row, value]) to `target`, or null. */
function solve(columns, target, size) {
  const n = columns.length, m = Array.from({ length: size }, () => new Float64Array(n + 1));
  columns.forEach((c, j) => { for (const [i, v] of c) m[i][j] += v });
  for (const [i, v] of target) m[i][n] += v;
  if (n > size) return null;
  for (let j = 0; j < n; j++) {
    let p = j;
    for (let i = j + 1; i < size; i++) if (Math.abs(m[i][j]) > Math.abs(m[p][j])) p = i;
    if (Math.abs(m[p][j]) < 1e-9) return null;
    [m[j], m[p]] = [m[p], m[j]];
    for (let i = 0; i < size; i++) if (i !== j && m[i][j]) {
      const f = m[i][j] / m[j][j];
      for (let k = j; k <= n; k++) m[i][k] -= f * m[j][k];
    }
  }
  for (let i = n; i < size; i++) if (Math.abs(m[i][n]) > 1e-6) return null;
  const y = Array.from({ length: n }, (_, j) => m[j][n] / m[j][j]);
  return y.every(v => v > 1e-6) ? y : null;
}

function inverse(m) {
  const n = m.length, a = m.map((r, i) => { const v = new Float64Array(2 * n); v.set(r); v[n + i] = 1; return v });
  for (let j = 0; j < n; j++) {
    let p = j;
    for (let i = j + 1; i < n; i++) if (Math.abs(a[i][j]) > Math.abs(a[p][j])) p = i;
    [a[j], a[p]] = [a[p], a[j]];
    const d = a[j][j];
    for (let k = 0; k < 2 * n; k++) a[j][k] /= d;
    for (let i = 0; i < n; i++) if (i !== j && a[i][j]) { const f = a[i][j]; for (let k = 0; k < 2 * n; k++) a[i][k] -= f * a[j][k] }
  }
  return a.map(r => r.subarray(n));
}

// ---- materials ------------------------------------------------------------------------------------------------------------
const einstein = (theta, t) => { const x = theta / t, e = Math.exp(-x); return [3 * R * theta * e / (1 - e), 3 * R * (x * e / (1 - e) - Math.log1p(-e))] };

class Table {
  /** csv: one line per material (web/materials.csv); more: elements, their masses and the heat capacities of gases (web/recipes.json). */
  constructor(csv, more) {
    this.elements = more.elements; this.mass = more.mass;
    this.column = Object.fromEntries(this.elements.map((e, i) => [e, i]));
    for (const k of ["names", "parts", "atoms", "H", "S", "theta", "A", "Tm", "Hm", "cpL", "Tb", "error", "measured", "gas", "simple", "m0", "m1", "m2"]) this[k] = [];
    this.gasCp = {}; this.rowsOf = new Map(); this.pure = []; this.curves = new Map();
    let gas = 0;
    for (const line of csv.trimEnd().split("\n").slice(1)) {
      const [name, H, S, theta, A, Tm, Hm, cpL, Tb, error, kind] = line.split(","), i = this.names.length, num = v => v === "" ? NaN : +v;
      this.push(name, parse(name), { H: H * 1e3, S: +S, theta: +theta, A: A * 1e-6, Tm: num(Tm), Hm: +Hm, cpL: +cpL, Tb: num(Tb), error: +error, measured: kind > 0, gas: kind === "2" });
      if (kind === "2") this.gasCp[i] = more.gas_cp[gas++];
    }
    this.known = this.names.length;                                  // rows from here on are compositions that somebody asked for
    this.index();
  }
  push(name, comp, v) {
    const parts = sorted([...comp].map(([e, n]) => [this.column[e], n]), p => [p[0]]), atoms = sum(parts.map(p => p[1])), words = [0, 0, 0];
    for (const [c] of parts) words[c / 26 | 0] |= 1 << c % 26;
    this.names.push(name); this.parts.push(parts); this.atoms.push(atoms); this.simple.push(parts.length === 1);
    this.m0.push(words[0]); this.m1.push(words[1]); this.m2.push(words[2]);
    for (const k of ["H", "S", "theta", "A", "Tm", "Hm", "cpL", "Tb", "measured", "gas"]) this[k].push(v[k]);
    this.error.push(v.error * EV * atoms);
  }
  index() {
    this.rowsOf.clear(); this.codes = new Map();
    const weight = this.weight = this.elements.map((_, i) => Math.sqrt(i + 2));
    this.parts.forEach((p, i) => {
      if (p.length === 1 && this.pure[p[0][0]] === undefined) this.pure[p[0][0]] = i;
      const c = Math.round(sum(p.map(([e, n]) => n * weight[e])) / this.atoms[i] * 200);
      this.codes.has(c) ? this.codes.get(c).push(i) : this.codes.set(c, [i]);
    });
  }
  vector(comp) {
    return sorted([...comp].map(([e, n]) => { if (!(e in this.column)) throw new Error(`no data for the element ${e}`); return [this.column[e], n] }), p => [p[0]]);
  }
  /** Row of a material, or -1. */
  look(formula) {
    const v = this.vector(parse(formula)), n = sum(v.map(p => p[1])), c = Math.round(sum(v.map(([e, x]) => x * this.weight[e])) / n * 200);
    let best = -1, far = 2e-4;
    for (const q of [c - 1, c, c + 1]) for (const i of this.codes.get(q) || []) {
      const p = this.parts[i];
      if (p.length !== v.length || p.some(([e], k) => e !== v[k][0])) continue;
      const d = Math.max(...p.map(([, x], k) => Math.abs(x / this.atoms[i] - v[k][1] / n)));
      if (d < far - 1e-9 || d < far + 1e-9 && i < best) { far = d; best = i }      // the gas comes before the same formula as a solid
    }
    return best;
  }
  find(formula) {
    const i = this.look(formula);
    if (i < 0) throw new Error(`${formula} is not among the ${this.known.toLocaleString("en")} known materials`);
    return i;
  }
  /** Heat content above 298 K and entropy of one formula unit at the temperature t. */
  heat(i, t) {
    const n = this.atoms[i], S = this.S[i];
    if (this.gas[i]) {
      const [a, b, c] = this.gasCp[i];
      return [a * (t - T0) + b * (t * t - T0 ** 2) / 2 - c * (1 / t - 1 / T0), S + a * Math.log(t / T0) + b * (t - T0) - c * (t ** -2 - T0 ** -2) / 2];
    }
    const theta = Math.max(this.theta[i], 5), [h0, s0] = einstein(theta, T0), A = this.A[i];
    const solid = t => { const [h, s] = einstein(theta, t); return [n * (h - h0 + A * (t * t - T0 ** 2) / 2), n * (s - s0 + A * (t - T0))] };
    const at = Number.isFinite(this.Tm[i]) ? Math.max(this.Tm[i], T0) : 1e9;
    const b = Number.isFinite(this.Tb[i]) ? this.Tb[i] : 1e9;       // phosphorus and arsenic turn to vapour before they melt
    if (t < at && t < b) { const [h, s] = solid(t); return [h, S + s] }
    const [hs, ss] = solid(at), q = this.Tm[i] > T0 ? n * this.Hm[i] : 0, cp = n * this.cpL[i];
    const melt = t => [hs + q + cp * (t - at), S + ss + q / at + cp * Math.log(t / at)];
    if (t < b) return melt(t);
    const [hb, sb] = melt(b), cv = R * Math.max(2.5, 3 * n - 2.5);
    return [hb + 100 * b + cv * (t - b), sb + 100 + cv * Math.log(t / b)];
  }
  gibbs(i, t) { const [h, s] = this.heat(i, t); return this.H[i] + h - t * s }
  /** Heat content and free energy on the whole temperature grid. */
  curve(i) {
    let c = this.curves.get(i);
    if (!c) {
      c = { h: new Float64Array(GRID.length), g: new Float64Array(GRID.length) };
      GRID.forEach((t, k) => { const [h, s] = this.heat(i, t); c.h[k] = h; c.g[k] = this.H[i] + h - t * s });
      this.curves.set(i, c);
    }
    return c;
  }
  /** Rows of all known materials made of nothing but these elements (columns). */
  within(cols) {
    const w = [0, 0, 0];
    for (const c of cols) w[c / 26 | 0] |= 1 << c % 26;
    const key = w.join();
    if (!this.rowsOf.has(key)) {
      const out = [], [a, b, c] = w.map(x => ~x), { m0, m1, m2 } = this;
      for (let i = 0; i < this.known; i++) if (!(m0[i] & a) && !(m1[i] & b) && !(m2[i] & c)) out.push(i);
      this.rowsOf.set(key, out);
    }
    return this.rowsOf.get(key);
  }
  /** Atoms per element (Map column -> amount) of amounts of materials. */
  mix(rows, amounts) {
    const v = new Map();
    rows.forEach((i, k) => { for (const [e, n] of this.parts[i]) v.set(e, (v.get(e) || 0) + n * amounts[k]) });
    return v;
  }
  /** What a mixture of these atoms (Map column -> amount) turns into if it has the time: Map row -> amount. See thermo.py. */
  stable(atoms, t = T0, leave = 1, trust = []) {
    const use = ascending([...atoms].filter(([, n]) => n > 1e-9).map(([e]) => e)), all = sum([...atoms.values()]), size = use.length, at = new Map(use.map((e, k) => [e, k]));
    const rows = [...this.within(use), ...ascending(trust.filter(i => i >= this.known))], gas = R * t * Math.log(leave), n = rows.length;      // new compositions only if this question names them
    const g = rows.map(i => this.gibbs(i, t) + (this.gas[i] ? gas : 0) + (this.measured[i] || trust.includes(i) ? 0 : this.error[i]));
    const b = use.map((e, k) => atoms.get(e) / all * (1 + 1e-7 * Math.sqrt(k + 2))), basis = use.map(e => rows.indexOf(this.pure[e]));
    const matrix = () => { const m = use.map(() => new Float64Array(size)); basis.forEach((j, k) => { for (const [e, x] of this.parts[rows[j]]) m[at.get(e)][k] = x }); return inverse(m) };
    let m = matrix();
    for (let turn = 0; turn < 500; turn++) {
      const price = new Float64Array(this.elements.length);
      for (let k = 0; k < size; k++) { let p = 0; for (let q = 0; q < size; q++) p += g[basis[q]] * m[q][k]; price[use[k]] = p }
      let best = 0, gain = -Infinity;
      for (let j = 0; j < n; j++) {
        let v = -g[j];
        for (const p of this.parts[rows[j]]) v += price[p[0]] * p[1];
        v /= this.atoms[rows[j]];
        if (v > gain) { gain = v; best = j }
      }
      if (gain < 1e-3) break;
      let out = 0, step = Infinity;
      for (let q = 0; q < size; q++) {
        let x = 0, d = 0;
        for (let k = 0; k < size; k++) x += m[q][k] * b[k];
        for (const [e, v] of this.parts[rows[best]]) d += m[q][at.get(e)] * v;
        if (d > 1e-11 && x / d < step) { step = x / d; out = q }
      }
      basis[out] = best; m = matrix();
    }
    const result = new Map();
    basis.forEach((j, q) => { let x = 0; for (let k = 0; k < size; k++) x += m[q][k] * b[k]; if (x > 1e-5) result.set(rows[j], x * all) });
    return result;
  }
  /** Row of a material that need not be known, and the relatives a new composition is built from. See thermo.py. */
  add(formula) {
    const known = this.look(formula);
    if (known >= 0) return [known, []];
    const comp = parse(formula), v = new Map(this.vector(comp)), mix = this.stable(v), rows = [...mix.keys()], n = [...mix.values()], atoms = sum([...v.values()]);
    if (rows.some(i => this.gas[i]) || rows.every(i => this.simple[i])) throw new Error(`${formula} is not among the ${this.known.toLocaleString("en")} known materials, and its known relatives do not add up to it`);
    const w = rows.map((i, k) => n[k] * this.atoms[i] / atoms), mean = key => sum(rows.map((i, k) => w[k] * this[key][i])), whole = key => sum(rows.map((i, k) => n[k] * this[key][i]));
    this.push(formula, comp, { H: whole("H"), S: whole("S"), theta: mean("theta"), A: mean("A"), Tm: mean("Tm"), Hm: mean("Hm"), cpL: mean("cpL"), Tb: NaN, error: 0, measured: false, gas: false });
    const i = this.names.length - 1;
    this.error[i] = Math.sqrt(sum(rows.map((r, k) => (n[k] * this.error[r]) ** 2)) + (2e3 * atoms) ** 2);
    this.index();
    return [i, rows];
  }
}

/** Line through points, flat outside of them; x has to rise. */
function between(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[LAST]) return ys[LAST];
  let a = 0, b = LAST;
  while (b - a > 1) { const m = a + b >> 1; if (xs[m] <= x) a = m; else b = m }
  return ys[a] + (ys[b] - ys[a]) * (x - xs[a]) / (xs[b] - xs[a]);
}

class Reaction {
  constructor(table, left, right, nLeft, nRight) {
    Object.assign(this, { table, left, right, nLeft, nRight });
    const t = table;
    this.heat = sum(left.map((i, k) => nLeft[k] * t.H[i])) - sum(right.map((i, k) => nRight[k] * t.H[i]));
    this.atoms = sum(right.map((i, k) => nRight[k] * t.atoms[i]));
    this.firstMelt = Math.min(1e9, ...left.filter(i => !t.gas[i] && Number.isFinite(t.Tm[i])).map(i => t.Tm[i]));
  }
  /** Temperature of the products when no heat is lost; diluent: share of ready-made product mixed in. */
  ownTemperature(start = T0, diluent = 0) {
    const t = this.table, f = 1 / (1 - diluent);
    if (!this.need) { this.need = new Float64Array(GRID.length); this.right.forEach((i, k) => { const h = t.curve(i).h; for (let j = 0; j <= LAST; j++) this.need[j] += this.nRight[k] * h[j] }) }
    const need = f === 1 ? this.need : this.need.map(x => x * f);
    const have = this.heat + sum(this.left.map((i, k) => this.nLeft[k] * t.heat(i, start)[0])) + (start > GRID[0] ? (f - 1) * between(start, GRID, this.need) : 0);
    return between(have, need, GRID);
  }
  /** [[amount as text, row], ...] of both sides with the smallest whole numbers. */
  sides() {
    const v = [...this.nLeft, ...this.nRight];
    let m = 1;
    while (m <= 120 && v.some(x => Math.abs(x * m - Math.round(x * m)) >= .01)) m++;
    if (m > 120) m = 1;
    const side = (rows, n) => rows.map((i, k) => { const x = n[k] * m; return [Math.abs(x - Math.round(x)) < .011 ? `${Math.round(x)}` : `${+x.toPrecision(3)}`, i] });
    return [side(this.left, this.nLeft), side(this.right, this.nRight)];
  }
}

// ---- pellet and furnace (pellet.py) ---------------------------------------------------------------------------------------
function frontSpeed(own) { const v = SPEED[0] * (own / 1700) ** SPEED[1]; return [v, v / SPEED[2], v * SPEED[2]] }
const lives = (start, own, sets) => sets - start <= LIVES * (own - start);

/** A pellet lit at its left end. own: temperature it reaches from `start`; plain: the same for the plain mixture from room temperature;
    sets: where the reaction sets in; length, radius in m; speed in m/s. Returns up to 400 frames of temperature and reacted share. */
function burn({ own, plain, sets, start = T0, length = .03, radius = .006, speed }) {
  speed = speed || frontSpeed(plain)[0] / 1e3;
  const alpha = speed * WIDTH, barrier = ZELDOVICH * plain ** 2 / Math.max(plain - T0, 50), k0 = .96 * speed ** 2 / alpha * ZELDOVICH * Math.exp(barrier / plain);
  const cells = Math.max(40, Math.round(length / CELL)), dt = .4 * CELL ** 2 / alpha, heat = 2.5e6 * radius / 2, loss = 15 / heat, sigma = .8 * 5.67e-8 / heat, rise = own - start;
  let t = new Float64Array(cells).fill(start), next = new Float64Array(cells), u = new Float64Array(cells), frames = [], every = 1, s = 0, before = -1, burning = true;
  while (s < 400000 && burning) {
    if (s % every === 0) {
      if (frames.length === 400) { frames = frames.filter((_, i) => i % 2 === 0); every *= 2 }
      if (s % every === 0) frames.push([Float32Array.from(t), Float32Array.from(u)]);
    }
    const wire = u[8] < .9 ? Math.max(own, t[0]) : t[0], plate = (t[cells - 1] + start) / 2;      // lit until the first half millimetre has reacted
    for (let i = 0; i < cells; i++) {
      const x = t[i], x2 = x * x;
      let q = 0;
      if (x > sets && u[i] < 1) { const r = Math.min(1, dt * k0 * Math.exp(-barrier / x)) * (1 - u[i]); u[i] += r; q = r * rise }
      next[i] = x + .4 * ((i > 0 ? t[i - 1] : wire) - 2 * x + (i < cells - 1 ? t[i + 1] : plate)) + q - dt * (loss * (x - T0) + sigma * (x2 * x2 - T04));
    }
    [t, next] = [next, t];
    if (++s % 2000 === 0) { const now = sum(u); burning = now < .985 * cells && now > before + 1e-3; before = now }
  }
  const share = frames.map(f => sum(f[1]) / cells), went = frames.at(-1)[1][Math.floor(.95 * cells)] > .5;
  const at = [.35, .85].map(f => Math.max(0, frames.findIndex(q => q[1][Math.floor(f * cells)] > .5))), end = share.findIndex(x => x > .95);
  return { step: every * dt, cells, frames, burned: went, speed: went && at[1] > at[0] ? .5 * length / ((at[1] - at[0]) * every * dt) : 0,
    seconds: share.at(-1) > .95 ? end * every * dt : NaN, hottest: frames.reduce((a, f) => f[0].reduce((x, y) => x > y ? x : y, a), 0) };
}

/** Same progress at another temperature (°C -> s) or in another time (s -> °C), with a barrier of 300 kJ/mol. A rough guess. */
const furnaceSeconds = (celsius, hours, hot) => hours * 3600 * Math.exp(SPREAD / R * (1 / (hot + 273.15) - 1 / (celsius + 273.15)));
const furnaceCelsius = (celsius, hours, seconds) => 1 / (1 / (celsius + 273.15) - R / SPREAD * Math.log(hours * 3600 / seconds)) - 273.15;

// ---- the finder (finder.py) -----------------------------------------------------------------------------------------------
/** Why a material is left out as a starting material (start = true) or as a product, or null. */
function problem(comp, start) {
  const n = (...e) => sum(e.map(k => comp.get(k) || 0)), E = [...comp.keys()], other = new Set("H B C N O P S Se Te As Si F Cl Br I".split(" "));
  const metals = E.filter(e => !other.has(e)), plus = sum([...comp].map(([e, v]) => (CHARGE[e] || 0) * v)), only = (v, s) => v.every(e => s.split(" ").includes(e));
  if (E.length === 1) return only(E, start ? "F Cl Br" : "P As F Cl Br") ? "poisonous element" : null;
  if (3 * n("N") + 2 * n("O") + n(...HALOGENS) > plus + .02 * sum([...comp.values()])) return "nitrate, chlorate, peroxide, azide or similar: can explode";
  if (n("Mn") && 2 * n("O") - plus + 7 * n("Mn") > 5.5 * n("Mn") || start && n("Cr") && 2 * n("O") - plus + 6 * n("Cr") > 5 * n("Cr")) return "strong oxidiser";
  if (n("C") && (n("H") || n("N") && only(metals, "Li Na K Rb Cs Ca Hg Ag Cu")) || n("C") && only(E.filter(e => e !== "C"), "Ag Cu Hg Au")) return "organic, cyanide or acetylide";
  if (n("N") && !metals.length && n("S", "Se", "Te")) return "can explode";
  if (n(...HALOGENS) && !metals.length && n("P", "As", "S", "Se", "Te") && !n("N")) return "poisonous halide";
  if (!start && n("P", "As") && !n("O") && only(metals, "Li Na K Rb Cs Mg Ca Sr Ba Al Zn")) return "gives off a deadly gas with moisture";
  return null;
}

const link = paper => paper.startsWith("http") ? paper : paper.startsWith("openalex ") ? `https://openalex.org/${paper.slice(9)}` : `https://doi.org/${paper}`;

class Finder {
  constructor(table, records) {
    const t = this.table = table, rows = d => new Map(Object.entries(d).map(([k, v]) => [+k, v])), f = x => t.find(x), S = s => s.split(" ").map(f);
    this.labels = rows(records.names); this.used = rows(records.used); this.papers = rows(records.fast); this.furnace = rows(records.furnace); this.titles = records.titles;
    for (const [a, b] of [["LiH3O2", "LiOH·H2O"], ["Sr(OH)2", "Sr(OH)2"], ["Ba(OH)2", "Ba(OH)2"]]) this.labels.set(f(a), b);
    this.comps = new Map(); this.relatives = new Map(); this.close = new Map(); this.pairs = new Map();
    const p = records.pairs;                                        // which everyday powders go off in pairs
    p.fuels.forEach((a, i) => p.feeds.forEach((b, j) => this.pairs.set(a * 1e6 + b, p.flash[i][j] === "1")));
    const all = t.names.map((_, i) => i), halide = i => t.parts[i].some(([e]) => HALOGENS.includes(t.elements[e]));
    this.wets = all.map(i => (t.simple[i] || halide(i)) && !t.gas[i]);
    this.feeds = all.map(i => t.parts[i].some(([e]) => FEEDS.has(t.elements[e])));
    this.fuels = all.map(i => (t.simple[i] || !t.parts[i].some(([e]) => e === t.column.O) && !halide(i)) && !t.gas[i]);
    this.acid = t.find("P2O5");
    this.nonmetal = new Set("H B C N O P S As Se Te F Cl Br I".split(" ").map(e => t.column[e]));
    this.salt = HALOGENS.map(e => t.column[e]);
    this.stock = ascending([...this.used].filter(([i, n]) => n >= 4 && !t.simple[i] && problem(this.comp(i), true) === null && (t.gas[i] || t.Tm[i] > 320) && i !== f("CO") && i !== f("CO2") && !this.watery(i)).map(q => q[0]));
    this.salts = all.filter(i => t.measured[i] && t.parts[i].length === 2 && t.Tm[i] > 320 && halide(i) && problem(this.comp(i), true) === null);
    this.ash = new Set(S("MgO Al2O3 CaO MgCl2 CaCl2 LiCl NaCl KCl MgF2 CaF2 LiF NaF MgBr2 CaBr2 LiBr NaBr MgI2 CaI2 LiI NaI"));
    this.donors = S("Li3N Mg3N2 Ca3N2 Na2S Li2S MgB2 CaC2 Mg2Si Li2Se Na2Se");
  }
  comp(i) {
    if (!this.comps.has(i)) this.comps.set(i, new Map(this.table.parts[i].map(([e, n]) => [this.table.elements[e], n])));
    return this.comps.get(i);
  }
  name(i) { return this.labels.get(i) || this.table.names[i] }
  find(formula, start = false) {
    const [i, relatives] = this.table.add(formula);
    if (relatives.length) { this.wets[i] = false; this.feeds[i] = [...FEEDS].some(e => this.comp(i).has(e)); this.fuels[i] = !["O", ...HALOGENS].some(e => this.comp(i).has(e)); this.relatives.set(i, relatives) }
    const why = problem(this.comp(i), start);
    if (why) throw new Error(`${formula} is left out: ${why}`);
    return i;
  }
  watery(i) {
    const c = this.comp(i);
    return c.has("H") && c.has("O") && !c.has("N") && c.get("H") > 3.1 * sum([...c].map(([e, v]) => e === "H" || e === "O" ? 0 : v));
  }

  // ---- the speed rule. A candidate is {rows, amount}: amounts below zero are used up, above zero are made
  swaps(rows, amount) {
    const has = (i, h) => this.table.parts[i].some(([e]) => e === h);
    return this.salt.some(h => {
      const had = new Set(rows.flatMap((i, k) => amount[k] < 0 && has(i, h) ? this.table.parts[i].map(p => p[0]) : []));
      this.salt.forEach(e => had.delete(e));
      return had.size > 0 && rows.some((i, k) => amount[k] > 0 && has(i, h) && !this.table.parts[i].some(([e]) => had.has(e)));
    });
  }
  /** [own temperature, class (0 by itself, 1 after preheating, 2 furnace), sure] */
  judge({ rows, amount }) {
    const t = this.table, n = rows.length, curves = rows.map(i => t.curve(i)), pressure = rows.map((i, k) => t.gas[i] ? R * Math.log(amount[k] < 0 ? GAS_IN : 1) : 0);
    const need = new Float64Array(GRID.length), has = new Float64Array(GRID.length);
    let end = GRID[LAST], heat = 0, error = 0, melt = 1e9, wets = false, gasIn = false;
    for (let k = 0; k < n; k++) {
      const a = amount[k], h = curves[k].h, to = a > 0 ? need : has, w = Math.abs(a), i = rows[k];
      if (a) for (let j = 0; j <= LAST; j++) to[j] += w * h[j];
      heat -= a * t.H[i]; error += (a * t.error[i]) ** 2;
      if (a < 0) { if (t.gas[i]) gasIn = true; else { if (Number.isFinite(t.Tm[i])) melt = Math.min(melt, t.Tm[i]); wets ||= this.wets[i] } }
    }
    for (let j = 0; j <= LAST; j++) {
      let g = 0;
      for (let k = 0; k < n; k++) g += amount[k] * (curves[k].g[j] + pressure[k] * GRID[j]);
      if (g >= 0) { end = GRID[j]; break }
    }
    error = Math.sqrt(error); wets &&= !gasIn;
    const q = Math.max(0, Math.min(LAST, Math.trunc((Math.min(PREHEAT, .95 * melt) - GRID[0]) / 10))), start = GRID[q], warm = has[q];
    const own = have => {
      let a = 0, b = GRID.length;                                   // number of points with need <= have
      while (a < b) { const m = a + b >> 1; if (need[m] <= have) a = m + 1; else b = m }
      const i = Math.max(0, Math.min(LAST - 1, a - 1));
      return Math.min(Math.max(GRID[0], Math.min(GRID[LAST], GRID[i] + 10 * (have - need[i]) / Math.max(need[i + 1] - need[i], 1e-9))), end);
    };
    const fast = (heat, f) => {
      const x = own(heat), y = own(heat + warm), ok = x => x >= HOT * f || wets && x >= MELTS * melt * f, by = ok(x) && x > 600;
      return [by, by || ok(y) && y - start >= RISE * f, x, y - start];
    };
    const left = rows.filter((_, k) => amount[k] < 0), proven = left.some(i => t.simple[i] && !t.gas[i]) || this.swaps(rows, amount);
    const can = proven || left.some(i => !t.gas[i] && !t.parts[i].some(([e]) => this.nonmetal.has(e)));
    let [by, quick, x] = fast(heat, 1);
    const less = fast(heat - 2 * error, 1.07), more = fast(heat + 2 * error, .93);
    const sure = less[1] === quick && more[1] === quick && (quick ? proven : !can || more[3] < .93 * RISE);
    by &&= can; quick &&= can;
    return [x, by && lives(T0, x, SWITCH * Math.min(melt, HOT)) ? 0 : quick ? 1 : 2, sure];
  }
  /** Would a mixture throw out burning material, as a whole or because two of its powders go off by themselves? */
  violent({ rows, amount }, own) {
    const t = this.table, left = rows.filter((_, k) => amount[k] < 0), element = left.some(i => t.simple[i] && !t.gas[i]), gas = left.some(i => t.gas[i]);
    return own >= VIOLENT && (element || !gas) && left.some(i => this.feeds[i]) || this.pair(left).length > 0;
  }
  /** The first two powders that can go off by themselves, or an empty list. */
  pair(left) {
    const powder = left.filter(i => !this.table.gas[i]);
    for (const i of powder) for (const j of powder) if (i !== j && this.flash(i, j)) return [i, j];
    return [];
  }
  /** Can the powder a go off with the powder b by themselves, perhaps while they are ground together? See finder.py. */
  flash(a, b) {
    const t = this.table, key = a * 1e6 + b;
    if (a === this.acid) return this.comp(b).has("O") && subset(this.comp(b).keys(), BASE);
    if (!this.fuels[a] || !this.feeds[b]) return false;
    if (!this.pairs.has(key)) {
      const easy = b === t.find("I") || t.stable(new Map(t.parts[b]), 1000, .2, [b]).has(t.find("O2"));
      this.pairs.set(key, t.simple[a] && ALKALI.has([...this.comp(a).keys()][0]) || this.hottest(a, b) >= (easy ? HOT : VIOLENT));
    }
    return this.pairs.get(key);
  }
  /** Own temperature of two materials in the ratio that gets hottest. What is left over only has to be warmed up. */
  hottest(a, b) {
    const t = this.table;
    let best = 0;
    for (let k = 1; k < 10; k++) {                                  // tenths of the atoms that come from a
      const n = [k / 10 / t.atoms[a], (1 - k / 10) / t.atoms[b]], end = t.stable(t.mix([a, b], n), T0, 1, [a, b]);
      best = Math.max(best, new Reaction(t, [a, b], [...end.keys()], n, [...end.values()]).ownTemperature());
    }
    return best;
  }
  furnaceAt(right) {
    const t = this.table;
    for (const i of right) { const f = this.furnace.get(i); if (f && f[1]) return [f[1], f[2] || 12] }
    const tm = Math.max(...right.filter(i => !t.gas[i]).map(i => t.Tm[i]));
    return [Math.max(600, Math.min(1900, 476 + .556 * (Number.isFinite(tm) ? tm : 1800))) - 273.15, 12];
  }
  /** Everything about one balanced reaction. */
  route(x) {
    const t = this.table, c = { rows: [...x.left, ...x.right], amount: [...x.nLeft.map(v => -v), ...x.nRight] }, [own, k, sure] = this.judge(c), r = { reaction: x, speed: "SPF"[k], sure, own, start: T0, lasts: Infinity };
    r.sets = SWITCH * Math.min(x.firstMelt, HOT);
    if (r.speed === "P") { r.start = PREHEAT; for (let s = 350; s < PREHEAT; s += 50) if (lives(s, x.ownTemperature(s), r.sets)) { r.start = s; break } }
    const atoms = t.mix(x.right, x.nRight), all = sum([...atoms.values()]), hot = r.speed === "F" ? this.furnaceAt(x.right)[0] + 273.15 : T0, leave = r.speed === "F" ? .01 : 1;
    const best = t.stable(atoms, hot, leave, x.right), g = (rows, n, hot, p) => sum(rows.map((i, k) => n[k] * (t.gibbs(i, hot) + (t.gas[i] ? R * hot * Math.log(p) : 0)))) / all / 1e3;
    r.gap = round(Math.max(0, g(x.right, x.nRight, hot, leave) - g([...best.keys()], [...best.values()], hot, leave)));
    r.drive = Math.max(...[T0, hot].map(h => g(x.left, x.nLeft, h, .2) - g(x.right, x.nRight, h, leave)));
    if (r.speed !== "F") r.lasts = this.lasts(x.right[0], own);
    r.instead = sorted([...best.keys()], i => [-best.get(i) * t.atoms[i]]);
    r.violent = this.violent(c, own);
    return r;
  }
  lasts(i, own) {
    const t = this.table;
    if (t.gas[i] || !this.comp(i).has("N")) return Infinity;
    const atoms = new Map(t.parts[i]), falls = hot => [...t.stable(atoms, hot, GAS_IN, [i]).keys()].some(k => t.gas[k]);
    let low = T0, high = Math.min(own, 3500);
    if (!falls(high)) return Infinity;
    for (let n = 0; n < 7; n++) { const mid = (low + high) / 2; if (falls(mid)) high = mid; else low = mid }
    return low;
  }
  /** Share of ready-made product that keeps the product below the temperature it survives: 0 none needed, null not possible. */
  dilute(r) {
    if (r.lasts >= r.own) return 0;
    for (let k = 1; k < 19; k++) { const hot = r.reaction.ownTemperature(r.start, .05 * k); if (hot < r.lasts) return lives(r.start, hot, r.sets) ? .05 * k : null }
    return null;
  }

  // ---- balancing
  balanced(sets) {
    const t = this.table, out = [];
    for (const [x, a, b] of sets) {
      const at = new Map(), row = e => { if (!at.has(e)) at.set(e, at.size); return at.get(e) };
      const col = (i, sign) => t.parts[i].map(([e, n]) => [row(e), sign * n]), cols = [...a.map(i => col(i, 1)), ...b.map(i => col(i, -1))], y = solve(cols, col(x, 1), at.size);
      if (y) out.push({ rows: [x, ...a, ...b], amount: [1, ...y.map((v, k) => k < a.length ? -v : v)] });
    }
    return out;
  }
  reaction({ rows, amount }) {
    const t = this.table, pick = sign => sorted(rows.map((i, k) => k).filter(k => sign * amount[k] > 1e-9), k => [t.gas[rows[k]] ? 1 : 0, k]), a = pick(-1), b = pick(1);
    return new Reaction(t, a.map(k => rows[k]), b.map(k => rows[k]), a.map(k => -amount[k]), b.map(k => amount[k]));
  }

  // ---- make a material
  sets(x) {
    const t = this.table, f = s => t.find(s), comp = i => this.comp(i), E = new Set(comp(x).keys()), pure = e => t.pure[t.column[e]];
    let need = [...E].filter(e => e !== "O" && e !== "H");
    if (!need.length) need = [...E];
    let single = Object.fromEntries(need.map(e => [e, ["F", "Cl", "Br"].includes(e) ? [] : [pure(e)]]));
    const own = [], salt = Object.fromEntries(need.map(e => [e, []]));
    for (const i of sorted(this.stock, i => [-this.used.get(i), i])) {
      const c = new Set(comp(i).keys()), hit = need.filter(e => c.has(e));
      if (i === x || !hit.length) continue;
      if (subset(c, E) && hit.length > 1) own.push(i);
      else if (hit.length === 1 && [...c].every(e => e === hit[0] || "OCHN".includes(e)) && (c.has("O") || c.has("N") || !["C", "H"].some(e => c.has(e) && !E.has(e)))) single[hit[0]].push(i);
    }
    for (const i of this.salts) {
      const c = [...comp(i).keys()], e = c.find(k => !HALOGENS.includes(k));
      if (e in salt && !"B C Si Ge".split(" ").includes(e) && salt[e].length < 4 && !c.some(k => k !== e && E.has(k))) salt[e].push(i);
    }
    const most = Math.max(2, Math.floor(4000 ** (1 / need.length)));
    single = Object.fromEntries(need.map(e => [e, single[e].slice(0, Math.min(most, 7))]));
    const bases = product(need.map(e => single[e])).map(c => new Set(c));
    for (const d of own.slice(0, 12)) {
      const missing = need.filter(e => !comp(d).has(e)), twice = [null, ...need.filter(e => comp(d).has(e)).flatMap(e => single[e].slice(0, 2))];
      for (const c of product([...missing.map(e => single[e].slice(0, 3)), twice])) bases.push(new Set([d, ...c].filter(i => i !== null)));
      for (const o of own.slice(0, 12)) if (o > d) for (const c of product(missing.filter(e => !comp(o).has(e)).map(e => single[e].slice(0, 2)))) bases.push(new Set([d, o, ...c]));
    }
    const out = [], seen = new Set();
    const add = (left, by) => {
      const a = ascending(new Set(left)), b = ascending(new Set(by)), key = a + ">" + b;
      if (!seen.has(key) && !a.includes(x) && !a.some(i => b.includes(i)) && a.length + b.length < 10) { seen.add(key); out.push([x, a, b]) }
    };
    const o2 = f("O2"), carbon = f("C"), co = f("CO"), oxide = [["Mg", "MgO"], ["Al", "Al2O3"], ["Ca", "CaO"]].map(p => p.map(f));
    for (const b of bases) {
      const over = new Set([...b].flatMap(i => [...comp(i).keys()]).filter(e => !E.has(e))), gas = [["C", "CO2"], ["H", "H2O"], ["N", "NH3"]].filter(([e]) => over.has(e)).map(([, g]) => f(g));
      add(b, gas); add(b, [...gas, o2]);
      if (E.has("O") && ![...b].some(i => t.simple[i] && !subset(comp(i).keys(), FUELS))) add([...b, o2], gas);
      if (over.has("O") && !gas.length) { for (const [metal, ash] of oxide) add([...b, metal], [ash]); add([...b, carbon], [co]) }
    }
    if (!E.has("O") && !HALOGENS.some(h => E.has(h)) && need.length <= 4) {
      const give = this.donors.filter(d => [...comp(d).keys()].some(e => E.has(e)));
      for (const c of product(need.map(e => [...salt[e], pure(e)]))) {
        const halogens = new Set(c.flatMap(i => [...comp(i).keys()].filter(h => HALOGENS.includes(h))));
        if (halogens.size !== 1) continue;
        for (const d of give) {
          const metal = [...comp(d).keys()].find(e => ["Li", "Na", "Mg", "Ca"].includes(e));
          if (E.has(metal)) continue;
          const by = f(metal + [...halogens][0] + (metal === "Mg" || metal === "Ca" ? "2" : "")), keep = c.filter(i => !(t.simple[i] && subset(comp(i).keys(), comp(d))));
          for (const extra of E.has("N") ? [[], [f("N2")]] : [[]]) add([...keep, d], [by, ...extra]);
        }
      }
    }
    return out;
  }
  /** Ways to make a material, fastest first: [routes, number of violent ones left out]. */
  make(formula, top = 10) {
    const t = this.table, x = this.find(formula);
    if (t.gas[x] || t.Tm[x] < 320) throw new Error(`${formula} is not a solid; the finder is made for solid materials`);
    let found = this.balanced(this.sets(x));
    if (!found.length) return [[], 0];
    const usual = i => t.simple[i] || t.gas[i] ? 3 : Math.log10(1 + (this.used.get(i) || 0)), simple = i => t.simple[i] && !t.gas[i], o2 = t.find("O2");
    found = [...found, ...this.blend(found)].filter(c => !(c.rows.some((i, k) => c.amount[k] < 0 && simple(i)) && c.rows.some((i, k) => c.amount[k] > 0 && i === o2)));      // no oxygen gets away from a hot metal
    for (const c of found) {
      const [own, speed, sure] = this.judge(c), left = c.rows.filter((_, k) => c.amount[k] < 0), by = c.rows.filter((i, k) => c.amount[k] > 0 && i !== x);
      Object.assign(c, { speed, left, by, hot: this.violent(c, own) });
      c.cost = round(100 * speed - 20 * sure + 6 * by.filter(i => !t.gas[i]).length + 2 * left.length + left.filter(i => t.gas[i]).length + 8 * left.some(i => usual(i) < Math.log10(5)) - 1.5 * sum(left.map(usual)) / left.length);
    }
    let routes = [], count = 0;
    const kinds = new Map();
    for (const c of sorted(found, c => [c.cost])) {
      const kind = [c.speed, ascending(c.left.filter(simple)), ascending(c.by)].join("|");
      if (c.hot || (kinds.get(kind) || 0) >= 3) continue;
      kinds.set(kind, (kinds.get(kind) || 0) + 1);
      const r = this.route(this.reaction(c));
      if (r.drive > (r.speed === "F" ? -1 : 0)) routes.push(r);
      if (routes.length >= 3 * top || ++count >= 12 * top) break;
    }
    routes = this.tidy(routes);
    const clear = routes.filter(r => !this.doubt(r)), waste = r => r.reaction.right.slice(1).some(i => !t.gas[i]);
    if (clear.length) routes = clear;
    return [sorted(routes, r => [+(r.speed === "F"), +(r.lasts < r.own), +!r.sure, +waste(r), "SPF".indexOf(r.speed)]).slice(0, top), found.filter(c => c.hot).length];
  }
  doubt(r) { return r.gap > 2 * CLOSE && !this.papers.has(r.reaction.right[0]) }
  tidy(routes) {
    const best = new Map(), key = r => ascending(r.reaction.left) + ">" + r.reaction.right[0] + r.violent;
    for (const r of routes) if (!best.has(key(r)) || r.gap < best.get(key(r)).gap - 1e-6) best.set(key(r), r);
    return routes.filter(r => best.get(key(r)) === r);
  }
  /** For oxides: only as much of one element as metal as the mixture needs to burn by itself. */
  blend(found) {
    const t = this.table, o2 = t.find("O2"), left = c => new Set(c.rows.filter((_, k) => c.amount[k] < -1e-9)), cold = new Map(), out = [];
    for (const c of found) cold.set(ascending(left(c)).join(), c);
    for (const c of found) {
      const s = left(c), metal = [...s].filter(i => t.simple[i] && !t.gas[i]);
      if (!s.has(o2) || metal.length !== 1 || !subset(this.comp(metal[0]).keys(), FUELS)) continue;
      const e = [...this.comp(metal[0]).keys()][0];
      for (const d of cold.values()) {
        const q = left(d), more = [...q].filter(i => !s.has(i));
        if (more.length !== 1 || !this.comp(more[0]).has(e) || ![...s].every(i => i === metal[0] || i === o2 || q.has(i))) continue;
        const both = ascending(new Set([...c.rows, ...d.rows])), of = m => both.map(i => sum(m.amount.filter((_, k) => m.rows[k] === i))), [v1, v0] = [of(c), of(d)];
        const o = both.indexOf(o2), least = v0[o] > 0 ? v0[o] / (v0[o] - v1[o]) : 0;     // enough metal to leave no oxygen over
        for (let n = 0; n < 9; n++) {
          const f = least + (1 - least) * (n + (least === 0)) / 10, v = both.map((_, k) => f * v1[k] + (1 - f) * v0[k]), mix = { rows: both, amount: v.map(x => Math.abs(x) < 1e-9 ? 0 : x) }, [, speed, sure] = this.judge(mix);
          if (speed === 0 && sure) { out.push(mix); break }
        }
        break;
      }
    }
    return out;
  }

  // ---- start from given materials
  start(materials, top = 10) {
    const t = this.table, left = materials.map(m => this.find(m, true)), n = left.length;
    if (new Set(left).size !== n || n < 1 || n > 6) throw new Error("give one to six different starting materials");
    const steps = [0, 1, 40, 14, 9, 7, 7][n], gases = "CO2 H2O NH3 N2 O2 CO HCl".split(" ").map(g => t.find(g)), sets = [], seen = new Set();
    const split = (total, k) => k === 1 ? [[total]] : Array.from({ length: total - k + 1 }, (_, a) => split(total - a - 1, k - 1).map(r => [a + 1, ...r])).flat();
    for (let size = n; size > 0; size--) for (const group of combinations(left, size)) {
      const inside = t.within(new Set(group.flatMap(i => t.parts[i].map(p => p[0])))), here = new Set(inside), outcomes = new Map();
      for (const p of size > 1 ? split(steps, size) : [[1]]) {
        const atoms = t.mix(group, p.map((x, k) => x / t.atoms[group[k]]));
        for (const hot of [T0, 1300]) { const o = ascending(t.stable(atoms, hot, .01, group).keys()).filter(i => !group.includes(i)); outcomes.set(o.join(), o) }
      }
      const outcome = sorted([...outcomes.values()], o => [...o, -1, ...Array(12 - o.length).fill(0)]), count = new Map();
      for (const o of outcome) for (const i of o) count.set(i, (count.get(i) || 0) + 1);
      const often = sorted([...count.keys()], i => [-count.get(i), i]).slice(0, 12);
      for (const g of gases) if (here.has(g) && !often.includes(g)) often.push(g);
      const known = inside.filter(i => !group.includes(i) && this.product(i) && (t.measured[i] || this.papers.has(i) || this.furnace.has(i) || count.has(i) || this.near(i)));
      const extra = [[], ...often.map(b => [b]), ...combinations(often, 2)];
      for (const x of known) for (const by of [...extra, ...outcome.filter(o => o.length > 3 && o.includes(x)).map(o => o.filter(i => i !== x))]) {
        const key = group + ">" + ascending([x, ...by]);
        if (!by.includes(x) && !by.some(i => group.includes(i)) && !seen.has(key)) { seen.add(key); sets.push([x, group, by]) }
      }
    }
    const found = this.balanced(sets);
    for (const c of found) { const [own, speed, sure] = this.judge(c); c.hot = this.violent(c, own); c.key = [speed, +!sure, -c.amount.filter(a => a < 0).length, c.amount.filter(a => a > 0).length] }
    let routes = [];
    const order = sorted(found, c => c.key);
    for (const c of [...order.filter(c => c.hot).slice(0, 3 * top), ...order.filter(c => !c.hot).slice(0, 12 * top)]) { const r = this.route(this.reaction(c)); if (r.drive > (r.speed === "F" ? -1 : 0)) routes.push(r) }
    routes = this.tidy(routes).filter(r => r.violent || !this.doubt(r));
    const fame = i => this.papers.has(i) ? 0 : this.furnace.has(i) || t.simple[i] ? 1 : 2;
    routes = sorted(routes, r => ["SPF".indexOf(r.speed), +(r.lasts < r.own), +!r.sure, +(r.gap > CLOSE), fame(r.reaction.right[0]), -r.reaction.left.length, r.reaction.right.length, r.gap]);
    return [...routes.filter(r => r.violent).slice(0, Math.max(1, Math.floor(top / 3))), ...routes.filter(r => !r.violent)].slice(0, top);
  }
  near(i) {
    if (!this.close.has(i)) {
      const t = this.table, best = t.stable(new Map(t.parts[i]), T0, 1, [i]);
      this.close.set(i, best.has(i) || (t.gibbs(i, T0) - sum([...best].map(([k, n]) => n * t.gibbs(k, T0)))) / t.atoms[i] < CLOSE * 1e3);
    }
    return this.close.get(i);
  }
  product(i) { const t = this.table; return !t.gas[i] && t.Tm[i] > 320 && !this.ash.has(i) && problem(this.comp(i), false) === null }
  equation(text) {
    const sides = text.trim().split(/\s*(?:-+>|=+>?|→|⟶)\s*/);
    if (sides.length !== 2 || !sides[0] || !sides[1]) throw new Error("write a reaction as  A + B -> C + D");
    const names = sides.map(s => s.split(/\s+\+\s+|\s*\+\s*(?=[\dA-Z(\[])/).map(p => p.trim().replace(/^\d+(\.\d+)?\s*(?=[A-Z(\[])/, "")));
    const left = names[0].map(n => this.find(n, true)), right = names[1].map(n => this.find(n)), t = this.table;
    const at = new Map(), row = e => { if (!at.has(e)) at.set(e, at.size); return at.get(e) }, col = (i, sign) => t.parts[i].map(([e, n]) => [row(e), sign * n]);
    const cols = [...left.map(i => col(i, 1)), ...right.slice(1).map(i => col(i, -1))], y = solve(cols, col(right[0], 1), at.size);
    if (!y) throw new Error("this reaction cannot be balanced in exactly one way with positive amounts");
    return this.route(new Reaction(t, left, right, y.slice(0, left.length), [1, ...y.slice(left.length)]));
  }

  // ---- all about one route, in plain values
  describe(r) {
    const t = this.table, x = r.reaction, main = x.right[0], mass = i => sum(t.parts[i].map(([e, n]) => n * t.mass[e])), solids = x.left.map((i, k) => [i, x.nLeft[k] * mass(i)]).filter(([i]) => !t.gas[i]), whole = sum(solids.map(s => s[1]));
    const sides = x.sides().map(s => s.map(([n, i]) => [n, this.name(i)])), fast = r.speed !== "F";
    const d = { sides, text: sides.map(s => s.map(([n, name]) => (n === "1" ? "" : n + " ") + name).join(" + ")).join(" → "), product: this.name(main), speed: r.speed, sure: r.sure, own: r.own, start: r.start, sets: r.sets, lasts: r.lasts,
      melts: x.firstMelt < 1e8 ? x.firstMelt : null, first: x.left.find(i => !t.gas[i] && t.Tm[i] === x.firstMelt), gases: x.left.filter(i => t.gas[i]).map(i => this.name(i)), violent: r.violent, mix: r.violent ? null : solids.map(([i, m]) => [this.name(i), 100 * m / whole]), waste: x.right.slice(1).filter(i => !t.gas[i]).map(i => this.name(i)) };
    const soaks = !d.gases.length && x.left.some(i => this.wets[i]), low = MELTS * x.firstMelt;      // why: how hot it has to get, and whether there is a fuel at all
    d.limit = soaks && low < HOT ? low : HOT; d.byMelting = d.limit < HOT; d.first = d.first === undefined ? null : this.name(d.first);
    d.fuel = x.left.some(i => !t.gas[i] && !t.parts[i].some(([e]) => this.nonmetal.has(e)) || t.simple[i] && !t.gas[i]) || this.swaps([...x.left, ...x.right], [...x.left.map(() => -1), ...x.right.map(() => 1)]);
    if (fast) {
      d.front = frontSpeed(r.own); d.dilute = this.dilute(r);
    } else {
      const [celsius, hours] = this.furnaceAt(x.right), known = this.furnace.get(main), melts = x.right.filter(i => !t.gas[i] && Number.isFinite(t.Tm[i])).map(i => t.Tm[i]);
      const top = (melts.length ? Math.min(...melts) : 2300) - 273.15 - 100, hot = Math.max(Math.min(furnaceCelsius(celsius, hours, 10), top), celsius);
      d.furnace = { celsius, hours, recipes: known ? known[0] : 0, timed: !!(known && known[2]) }; d.flash = { celsius: hot, seconds: Math.max(10, furnaceSeconds(celsius, hours, hot)) };
    }
    const known = this.furnace.get(main);
    d.published = known ? known[3].map(([celsius, hours, from, doi]) => ({ celsius, hours, from, doi })) : [];
    d.gas = sum(x.right.map((i, k) => t.gas[i] ? x.nRight[k] : 0)) * 24.5 * 10 / whole;
    d.instead = this.doubt(r) || r.gap > CLOSE && !this.papers.has(main) ? r.instead.map(i => this.name(i)) : [];
    d.relatives = (this.relatives.get(main) || []).map(i => this.name(i));
    d.papers = (this.papers.get(main) || []).map(p => ({ title: this.titles[p] || "", link: link(p) })); d.care = this.care(r, round(d.gas, 1));
    return d;
  }
  care(r, litres) {
    const t = this.table, x = r.reaction, E = i => new Set(this.comp(i).keys()), left = x.left.map(E), right = x.right.map(E), notes = [], list = s => [...s].sort().join(", ");
    const burning = "Li Na K Rb Cs Ca Sr Ba Mg Al Ti Zr Hf P".split(" "), free = x.left.filter(i => t.simple[i] && !t.gas[i]).flatMap(i => [...E(i)]).filter(e => burning.includes(e));
    const gases = x.left.filter(i => t.gas[i]).map(i => this.name(i)).filter(g => ["O2", "H2", "N2", "NH3"].includes(g)), all = x.left.filter(i => t.gas[i]).map(i => this.name(i));
    if (r.violent) {
      const pair = this.pair(x.left).map(i => this.name(i));
      notes.push(`VIOLENT: ${pair.length ? `${pair.join(" and ")} alone can go off like a flash` : "throws out molten or burning material"}. Do not mix these powders; take another route`);
    }
    else if (r.speed !== "F") notes.push(`glows at up to ${Math.round(r.own - 273)} °C within seconds: gram amounts, behind a shield, away from anything that burns; ${this.papers.has(x.right[0]) ? "follow the paper" : "no paper on it here, so only for people trained in this"}`);
    if (r.speed !== "F" && !r.violent && x.left.some(i => this.feeds[i]) && x.left.some(i => t.simple[i] && !t.gas[i])) notes.push("weigh exactly: with other amounts the same powders can get much hotter");
    if (r.speed === "F" && !r.violent && r.own > 1500) notes.push(`once it starts it can heat itself to ${Math.round(r.own - 273)} °C: gram amounts, warm it up slowly`);
    const hot = r.speed === "F" ? this.furnaceAt(x.right)[0] + 273.15 : r.own, vapour = x.left.filter(i => !t.gas[i] && t.Tb[i] < hot).map(i => this.name(i));
    if (vapour.length) notes.push(`${list(vapour)}: turns to vapour at this heat and can burst a closed tube`);
    if (free.length) notes.push(`fine ${list(free)} powder catches fire in air; never use water on it`);
    if (litres > 1) notes.push(`sets free ${litres} litres of gas from 10 g: never in a closed vessel`);
    if (gases.length) notes.push(`needs ${list(all)} gas` + (r.speed !== "F" ? ", which has to reach the inside of the powder" : ""));
    const poison = new Set([...left, ...right].flatMap(s => [...s]).filter(e => TOXIC.has(e)));
    if (poison.size) notes.push(`${list(poison)}: poisonous dust; work in a fume hood or glove box`);
    if (right.some(c => c.size > 1 && !c.has("O") && ["S", "Se", "Te", "P", "As"].some(e => c.has(e)))) notes.push("the product can give off poisonous gas with acid or moisture");
    if (left.some(c => HALOGENS.some(h => c.has(h)))) notes.push("halides fume in moist air: keep them dry");
    return notes;
  }
}

if (typeof module !== "undefined") module.exports = { Table, Finder, Reaction, burn, frontSpeed, lives, parse, problem };
