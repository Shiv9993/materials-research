"use strict";
{
  const $ = id => document.getElementById(id), escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`), celsius = k => Math.round(k - 273.15);
  const formula = s => escape(s).replace(/([A-Za-z)\]])(\d+(?:\.\d+)?)/g, "$1<sub>$2</sub>"), number = (x, n = 2) => +x.toPrecision(n);
  const equation = sides => sides.map(s => s.map(([n, name]) => (n === "1" ? "" : `${n} `) + formula(name)).join(" + ")).join(" → ");
  const CLASS = { S: "Seconds, by itself", P: "Seconds, after preheating", F: "Hours, in a furnace" };
  const EXAMPLES = { make: ["Ti3SiC2", "TiB2", "MoSi2", "ZrNiSn", "Mg2Si", "AlN", "NiAl", "LiCoO2", "Li7La3Zr2O12"], start: ["Ti, Si, C", "Mo, Si", "ZrCl4, MgB2", "Al, B2O3, TiO2", "BaCO3, TiO2"], equation: ["Ti + 2 B -> TiB2", "3 Ni + Al -> Ni3Al", "BaCO3 + TiO2 -> BaTiO3 + CO2"] };
  // product, usual hours in published furnace recipes, made by burning in a paper we know? (checked by tests/test_web.py)
  const DAYS = [["Cu2ZnSnS4", 24, 1], ["Gd2Ti2O7", 24, 1], ["PtSb", 240, 0], ["Ho3NiGe2", 175, 0], ["IrTe2", 120, 0], ["FeCu2SnS4", 96, 0], ["TiSb2", 96, 0], ["NbFeSb", 72, 0], ["BaTi2Sb2O", 50, 0], ["TiNiSn", 24, 0]];
  const PROOF = [["Last sealed test: seconds or furnace", 135, 135, "47 burning reactions and 88 furnace recipes, never used before"], ["The same, when the finder says “sure”", 123, 123, "it is sure in 91 % of the cases"],
    ["All published reactions we collected", 2508, 2513, "most of them were used to set the rule, so this is not a test"], ["Unseen furnace recipes: does it call them possible?", 149, 154, ""], ["“By itself” or “only after preheating”", 45, 52, "an estimate from the simulated pellet"]];
  const FIRST = { sides: [[["3", "Ti"], ["1", "Si"], ["2", "C"]], [["1", "Ti3SiC2"]]], speed: "S", sure: true, own: 2374.9, sets: 1436.5, start: 298.15, dilute: 0, lasts: Infinity, waiting: true };      // shown until the table is here
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let mode = "make", routes = [FIRST], pick = 0, pellet = null, asked = 0, burning = 0, playing = 0, batch = 5, timer = 0, keep = null;

  // ---- the finder runs in a worker; without one it runs on the page
  let send;
  const says = m => m.bytes !== undefined ? loading(m.bytes) : m.ready ? 0 : m.broken ? complain(`The tables did not load: ${m.broken}. Reload the page to try again.`) : m.pellet ? m.id === burning && show(m.pellet) : m.id === asked && got(m);
  const inline = () => {
    const load = src => new Promise((ok, no) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = no; document.head.append(s) });
    const engine = load("finder.js").then(() => { self.engineSays = says; return load("worker.js") });
    send = m => engine.then(() => answer(m));
  };
  try {
    const w = new Worker("worker.js");
    let heard = false; const sent = [];
    w.onmessage = e => { heard = true; says(e.data) };
    w.onerror = () => { if (!heard) { heard = true; inline(); sent.forEach(m => send(m)) } };
    send = m => { sent.push(m); w.postMessage(m) };
  } catch { inline() }
  const loading = n => { if (routes[0] === FIRST) $("say").textContent = `Loading the table of 38,898 materials: ${(n / 1e6).toFixed(1)} of 2.4 MB` };
  const complain = text => { $("say").className = "bad"; $("say").textContent = text };

  // ---- question and answer
  function ask() {
    const text = $("q").value.trim();
    $("say").className = ""; if (routes[0] !== FIRST) $("say").textContent = "Searching";
    send({ id: asked = Date.now() + Math.random(), mode, text });
    if (mode === "make" && /^[A-Za-z0-9]+$/.test(text) && location.hash !== `#${text}`) history.replaceState(null, "", `#${text}`);
  }
  function got(m) {
    if (m.error) return complain(`${m.error[0].toUpperCase()}${m.error.slice(1)}.${/cannot read/.test(m.error) ? " Write symbols with a capital first letter, such as TiB2." : ""}`);
    const n = m.routes.length, bad = m.routes.filter(r => r.violent).length, fast = m.routes.filter(r => r.speed !== "F").length, left = m.violent ? ` ${m.violent} more ${m.violent > 1 ? "were" : "was"} left out as violent.` : "";
    if (!n) return complain("No reaction found that gives off energy." + left);
    const found = `${n} ${n > 1 ? "reactions" : "reaction"} in ${Math.max(.01, m.seconds).toFixed(2)} s`;
    if (bad) complain(n === 1 ? "This reaction is violent. Do not mix these powders." : `${found}. ${bad} of them ${bad > 1 ? "are" : "is"} violent: do not mix these powders.`);
    else { $("say").className = ""; $("say").textContent = `${found}, ${fast === n ? (n > 1 ? "all" : "it") + " can run in seconds" : fast ? `${fast} can run in seconds` : "none runs in seconds"}.${left}` }
    routes = m.routes;
    $("routes").innerHTML = routes.map((r, k) => `<button type="button" id="route-${k}" aria-pressed="false"><b>${equation(r.sides)}</b><small><span class="dot ${r.speed}"></span>${r.violent ? "Violent" : CLASS[r.speed]}${r.sure ? "" : ", not sure"}</small></button>`).join("");
    choose(keep && keep.pick < n ? keep.pick : 0); keep = null;
  }
  $("routes").addEventListener("click", e => { const b = e.target.closest("button"); if (b) choose(+b.id.slice(6)) });

  function choose(k) {
    const r = routes[pick = k], fast = r.speed !== "F";
    document.querySelectorAll("#routes button").forEach((b, i) => b.setAttribute("aria-pressed", i === k));
    $("equation").innerHTML = equation(r.sides);
    $("class").innerHTML = `<b>${CLASS[r.speed]}</b>${r.waiting ? "" : r.sure ? ", sure" : ", not sure"}${fast ? `. <i>Reaches ${celsius(r.own)} °C</i>` : ""}`;
    $("lab").hidden = !fast || r.violent; $("oven").hidden = fast; $("stop").hidden = !r.violent;
    if (r.violent) $("stop").textContent = "Violent. This mixture, or two of its powders alone, can go off like a flash and throw out burning material. No weights and no simulation for it: pick another way to the same product.";
    else if (fast) {
      const knob = keep && keep.knobs;
      $("heat").value = knob ? knob[0] : r.start > 299 ? celsius(r.start) + 24 : 25; $("mix").value = knob ? knob[1] : Math.round((r.dilute || 0) * 100); $("size").value = knob ? knob[2] : 12; $("powder").value = knob ? knob[3] : "1";
      label(); light();
    } else {
      const f = r.furnace;
      $("oven-says").textContent = `${r.fuel ? `By itself this mixture gets only ${celsius(r.own)} °C hot, not enough to keep going.` : "Nothing in this mixture is a fuel, so it cannot burn by itself."} ${f.recipes ? `${f.recipes > 1 ? `${f.recipes} published recipes heat` : "A published recipe heats"} it to about ${f.celsius} °C${f.timed ? ` for ${f.hours} h` : ""}.${f.timed ? "" : " The time is not stated; 12 h is usual."}` : `Without a published recipe the usual guess is ${Math.round(f.celsius / 10) * 10} °C for ${f.hours} h.`}`;
      $("celsius").value = f.celsius; oven();
    }
    if (!r.waiting) details();
  }
  function oven() {
    const f = routes[pick].furnace, t = +$("celsius").value, s = f.hours * 3600 * Math.exp(300e3 / 8.314 * (1 / (t + 273) - 1 / (f.celsius + 273)));
    $("celsius-o").textContent = `${t} °C`;
    $("oven-time").textContent = s > 1.7e5 ? `${number(s / 86400)} days` : s > 5400 ? `${number(s / 3600)} h` : s > 90 ? `${number(s / 60)} min` : `${number(s)} s`;
    $("oven-note").textContent = t > routes[pick].flash.celsius + 5 && t > f.celsius ? "but the product may melt or fall apart this hot" : t === f.celsius && f.timed ? "as published" : "rough guess";
  }
  $("celsius").addEventListener("input", oven);

  // ---- details
  const WASH = { MgO: "washes out with dilute acid", CaO: "washes out with dilute acid", Al2O3: "stays in: you get a mixture of both" };
  function details() {
    const r = routes[pick], fast = r.speed !== "F", doi = d => `<a href="https://doi.org/${escape(d)}">${escape(d)}</a>`;
    $("why").innerHTML = `Why: the reaction heats this mixture to ${celsius(r.own)} °C. To keep burning it needs ${celsius(r.limit)} °C${r.byMelting ? `, enough to melt ${formula(r.first)} and wet the rest` : ""}${r.speed === "P" ? "; heated first, it gets there" : ""}.`;
    const mix = r.violent ? "" : `<div class="batch"><label for="batch">Powder in all</label><input id="batch" type="number" min="0.5" max="20" step="0.5" value="${batch}"> g</div><dl class="weigh" id="weigh"></dl>`;
    const waste = r.waste.map(w => `<li>${formula(w)} ${WASH[w] || (/^(Li|Na|K|Mg|Ca)(Cl|Br|I)2?$|^NaF$/.test(w) ? "washes out with water" : "comes out with it")}</li>`), gas = r.gases.length ? `<li>Needs ${r.gases.map(formula).join(" and ")} around it</li>` : "";
    const furnace = r.published.map(p => `<li>${p.celsius ? `${p.celsius} °C` : ""}${p.hours ? ` for ${p.hours} h` : ""} from ${formula(p.from)}: ${doi(p.doi)}</li>`), burnt = r.papers.map(p => `<li><a href="${escape(p.link)}">${escape(p.title || p.link)}</a></li>`);
    const more = [r.lasts < 1e6 && fast ? `The product falls apart above ${celsius(r.lasts)} °C${r.dilute ? `, so mix in about ${Math.round(r.dilute * 100)} % ready-made product to keep it cooler` : r.dilute === null ? ", so it needs high gas pressure" : ""}.` : "", r.instead.length ? `Another mixture would be more stable: ${r.instead.map(formula).join(" + ")}. Check what you got.` : "", r.relatives.length ? `New composition, treated as a mixture of ${r.relatives.map(formula).join(" and ")}.` : ""].filter(Boolean).map(s => `<p>${s}</p>`).join("");
    $("details").innerHTML = `<div><h3>${r.violent ? "Do not mix this one" : "Weigh it out"}</h3>${mix}${gas || waste.length ? `<ul>${gas}${waste.join("")}</ul>` : ""}${more}</div>
      <div><h3>What papers did</h3>${r.violent ? `<p>Look for a calmer way: ask for ${formula(r.product)} under “Make a solid”.</p>` : burnt.length ? `<p>${formula(r.product)} made in seconds or minutes. Follow one of these by hand:</p><ul>${burnt.join("")}</ul>` : `<p>We found no paper that made ${formula(r.product)} by burning. ${fast ? "This would be new, so start small." : ""}</p>`}${furnace.length && !r.violent ? `<p>Furnace recipes:</p><ul>${furnace.join("")}</ul>` : ""}</div>
      <div><h3>Take care</h3><ul>${r.care.map(c => `<li>${escape(c[0].toUpperCase() + c.slice(1))}</li>`).join("") || "<li>Nothing special beyond the usual lab rules</li>"}</ul></div>`;
    if (mix) { weigh(); $("batch").addEventListener("input", () => { batch = Math.min(20, Math.max(0, +$("batch").value || 0)); weigh() }) }
  }
  const weigh = () => { $("weigh").innerHTML = routes[pick].mix.map(([name, p]) => `<dt>${formula(name)}</dt><dd>${(batch * p / 100).toFixed(2)} g</dd>`).join("") };

  // ---- the pellet
  function label() { $("heat-o").textContent = `${$("heat").value} °C`; $("mix-o").textContent = `${$("mix").value} %`; $("size-o").textContent = `${$("size").value} mm` }
  function light() {
    const r = routes[pick];
    send({ id: burning = Date.now() + Math.random(), burn: { route: r.waiting ? { own: r.own, sets: r.sets } : pick, start: +$("heat").value + 273.15, share: +$("mix").value / 100, radius: +$("size").value / 2e3, powder: +$("powder").value } });
  }
  $("knobs").addEventListener("input", () => { label(); if (!routes[pick].waiting) { clearTimeout(timer); timer = setTimeout(light, 120) } });
  function show(p) {
    pellet = p; pellet.total = (p.count - 1) * p.step;
    const v = routes[pick].front;
    $("result").textContent = p.burned ? `Burnt through in ${number(p.seconds)} s. The front runs at ${number(p.speed)} mm/s; hottest spot ${Math.round((p.hottest - 273) / 10) * 10} °C.` + (v ? ` Real pellets of this heat run at ${number(v[1])} to ${number(v[2])} mm/s, depending on the powder.` : "")
      : "The front dies out. Preheat it more, press a wider pellet or mix in less product.";
    axes(); play();
  }
  function play() {
    cancelAnimationFrame(playing);
    if (still) return draw(pellet.total / 2);
    const pace = Math.max(1, pellet.total / 9), t0 = performance.now(), tick = now => { const t = Math.max(0, now - t0) / 1e3 * pace; draw(Math.min(t, pellet.total)); if (t < pellet.total) playing = requestAnimationFrame(tick) };
    playing = requestAnimationFrame(tick);
  }
  $("light").addEventListener("click", () => pellet && play());
  $("time").addEventListener("input", () => { cancelAnimationFrame(playing); if (pellet) draw($("time").value / 1000 * pellet.total) });

  const LEFT = 52, RIGHT = 14, GLOW = [[800, 122, 40, 30], [1000, 150, 30, 18], [1250, 206, 58, 22], [1500, 244, 106, 28], [1800, 255, 160, 60], [2200, 255, 212, 130], [2700, 255, 243, 214], [3300, 255, 255, 255]];
  const mixed = (a, b, f) => a + (b - a) * f;
  /** Colour of the pellet at a temperature; cold powder is light grey, cold product dark grey. */
  function colour(k, u, out) {
    const cold = mixed(172, 92, u);
    let i = 0;
    while (i < GLOW.length && GLOW[i][0] < k) i++;
    const a = i ? GLOW[i - 1] : [500, cold, cold, cold + 3], b = GLOW[Math.min(i, GLOW.length - 1)], f = Math.max(0, Math.min(1, (k - a[0]) / (b[0] - a[0] || 1)));
    for (let c = 0; c < 3; c++) out[c] = mixed(a[c + 1], b[c + 1], f);
    return out;
  }
  const ROWS = 60, END = 12, body = document.createElement("canvas"), halo = document.createElement("canvas"), grain = Float32Array.from({ length: 600 * ROWS }, () => Math.random() - .5), rgb = [0, 0, 0];
  let frame = 0, high = 3000, now = 0;
  const y = c => { const h = $("chart").clientHeight; return h - 26 - (h - 40) * c / high };
  function draw(t) {
    if (!pellet) return;
    now = t; frame = Math.min(pellet.count - 1, Math.round(t / pellet.step));
    const { columns: n, hot, done } = pellet, at = frame * n, canvas = $("pellet"), w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1), ctx = canvas.getContext("2d");
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr) }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
    const long = w - LEFT - RIGHT, thick = Math.max(12, Math.min(h * .62, h * (.16 + .46 * $("size").value / 40))), top = (h - thick) / 2;
    body.width = 2 * n; body.height = ROWS; halo.width = n + 2 * END; halo.height = 24;
    const bx = body.getContext("2d"), hx = halo.getContext("2d"), a = bx.createImageData(2 * n, ROWS), g = hx.createImageData(n + 2 * END, 24);
    for (let i = 0; i < n; i++) {
      const k = hot[at + i], u = done[at + i], c = colour(k, u, rgb), shine = Math.max(0, Math.min(1, (k - 900) / 1300));
      for (let j = 0; j < ROWS; j++) for (let q = 0; q < 2; q++) {
        const s = j / (ROWS - 1), round = mixed(1.12 - 1.05 * Math.abs(s - .32) ** 1.6, 1, .55 * shine), f = round * (1 + grain[(j * 600 + 2 * i + q) % grain.length] * mixed(.42, .1, u) * (1 - shine)), p = 4 * (j * 2 * n + 2 * i + q);
        for (let z = 0; z < 3; z++) a.data[p + z] = c[z] * f; a.data[p + 3] = 255;
      }
      for (let e = i ? 0 : -END; e <= (i < n - 1 ? 0 : END); e++) for (let j = 0; j < 24; j++) {      // light around it, running out beyond both ends
        const p = 4 * (j * (n + 2 * END) + i + e + END), v = (j - 11.5) / 12;
        for (let z = 0; z < 3; z++) g.data[p + z] = c[z];
        g.data[p + 3] = 150 * shine * Math.max(0, 1 - v * v) ** 2 * (1 - Math.abs(e) / END) ** 2;
      }
    }
    bx.putImageData(a, 0, 0); hx.putImageData(g, 0, 0);
    ctx.drawImage(halo, LEFT - long * END / n, top - thick * .55 - 14, long * (1 + 2 * END / n), thick * 2.1 + 28);
    ctx.save(); ctx.beginPath(); ctx.roundRect ? ctx.roundRect(LEFT, top, long, thick, 5) : ctx.rect(LEFT, top, long, thick); ctx.clip(); ctx.drawImage(body, LEFT, top, long, thick); ctx.restore();
    const wire = done[at + 4] < .9 && t > 0; ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.strokeStyle = wire ? "#ffd9a0" : "#8b8f97"; ctx.beginPath();      // the hot wire at the left end
    for (let q = 0; q <= 60; q++) { const v = q / 60; ctx.lineTo(LEFT - 12 + 5 * Math.cos(v * 25), h / 2 - 26 + 52 * v) } ctx.moveTo(LEFT - 7, h / 2 - 26); ctx.lineTo(LEFT - 30, h / 2 - 26); ctx.moveTo(LEFT - 7, h / 2 + 26); ctx.lineTo(LEFT - 30, h / 2 + 26); ctx.stroke();
    const line = $("line"); if (line) { let d = ""; for (let i = 0; i < n; i += 2) d += `${i ? "L" : "M"}${(LEFT + long * (i + .5) / n).toFixed(1)} ${y(hot[at + i] - 273).toFixed(1)}`; line.setAttribute("d", d) }
    $("seconds").textContent = `${t.toFixed(1)} s`; if (document.activeElement !== $("time") || playing) $("time").value = 1000 * t / pellet.total;
    if (!$("tip").hidden) point();
  }
  function axes() {
    const svg = $("chart"), w = svg.clientWidth, h = svg.clientHeight, r = routes[pick]; if (!w || !pellet) return;
    high = Math.ceil(Math.max(pellet.hottest, pellet.own) / 500 - .2) * 500; const step = high > 2000 ? 1000 : 500, x = mm => LEFT + (w - LEFT - RIGHT) * mm / 30, ticks = [];
    for (let c = 0; c <= high; c += step) ticks.push(`<line class="grid" x1="${LEFT}" x2="${w - RIGHT}" y1="${y(c)}" y2="${y(c)}"/><text x="${LEFT - 8}" y="${y(c) + 4}" text-anchor="end">${c}${c === 0 ? " °C" : ""}</text>`);
    const ref = (c, text) => `<line class="ref" x1="${LEFT}" x2="${w - RIGHT}" y1="${y(c)}" y2="${y(c)}"/><text x="${w - RIGHT}" y="${y(c) - 6}" text-anchor="end">${text}</text>`;
    svg.innerHTML = ticks.join("") + [0, 10, 20, 30].map(m => `<text x="${x(m)}" y="${h - 6}" text-anchor="${m === 30 ? "end" : "middle"}">${m}${m === 30 ? " mm" : ""}</text>`).join("") + ref(r.sets - 273, `starts to react, ${celsius(r.sets)} °C`) + ref(pellet.own - 273, `if no heat were lost, ${celsius(pellet.own)} °C`) + `<path id="line" class="line"/><line id="cross" class="cross" y1="6" y2="${h - 26}" visibility="hidden"/>`;
  }
  let mouse = 0;
  function point() {
    const w = $("chart").clientWidth, f = Math.max(0, Math.min(1, (mouse - LEFT) / (w - LEFT - RIGHT))), i = Math.min(pellet.columns - 1, Math.floor(f * pellet.columns)), c = pellet.hot[frame * pellet.columns + i] - 273, px = LEFT + f * (w - LEFT - RIGHT);
    $("cross").setAttribute("x1", px); $("cross").setAttribute("x2", px); $("cross").setAttribute("visibility", "visible");
    $("tip").style.left = `${Math.max(70, Math.min(w - 70, px))}px`; $("tip").style.top = `${$("chart").offsetTop + Math.max(30, y(c) - 8)}px`; $("tip").textContent = `${(f * 30).toFixed(0)} mm: ${Math.round(c)} °C`;
  }
  $("picture").addEventListener("pointermove", e => { if (!pellet) return; mouse = e.clientX - $("picture").getBoundingClientRect().left; $("tip").hidden = false; point() });
  $("picture").addEventListener("pointerleave", () => { $("tip").hidden = true; const c = $("cross"); if (c) c.setAttribute("visibility", "hidden") });
  const resized = new ResizeObserver(() => { if (pellet) { axes(); draw(now) } }); resized.observe($("picture"));

  // ---- fixed parts
  function chips() { $("chips").innerHTML = EXAMPLES[mode].map(e => `<button type="button" data-q="${escape(e)}">${formula(e).replace("-&#62;", "→")}</button>`).join("") }
  function setMode(m, text) { mode = m; $(`mode-${m}`).checked = true; if (text !== undefined) $("q").value = text; chips() }
  document.querySelectorAll("[name=mode]").forEach(b => b.addEventListener("change", () => { setMode(b.value, EXAMPLES[b.value][0]); ask() }));
  $("chips").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { $("q").value = b.dataset.q; ask() } });
  $("form").addEventListener("submit", e => { e.preventDefault(); if (mode === "make" && /->|→|=/.test($("q").value)) setMode("equation"); ask() });
  const most = Math.max(...DAYS.map(d => d[1])), time = h => h > 48 ? `${number(h / 24)} days` : `${h} hours`;
  $("days").innerHTML = DAYS.map(([p, h, proven]) => `<button type="button" data-q="${p}"><b>${formula(p)}</b><span><i style="width:${(78 * h / most).toFixed(1)}%"></i>${time(h)}</span><small>${proven ? "burned in papers" : "no paper yet"}</small></button>`).join("");
  $("days").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { setMode("make", b.dataset.q); ask(); $("form").scrollIntoView({ behavior: still ? "auto" : "smooth" }) } });
  $("proof").innerHTML = PROOF.map(([what, right, all, note]) => `<div><span>${what}</span><b>${right.toLocaleString("en")} of ${all.toLocaleString("en")}</b><i style="--w:${(100 * right / all).toFixed(1)}%"></i>${note ? `<small>${note}</small>` : ""}</div>`).join("");

  // ---- begin, or go on where the page was before it was updated
  addEventListener("hashchange", () => { const q = location.hash.slice(1); if (/^[A-Za-z0-9]+$/.test(q) && q !== $("q").value) { setMode("make", q); ask() } });
  const begin = s => {
    if (s && s.q !== undefined) { setMode(s.mode, s.q); keep = { pick: s.pick, knobs: s.knobs }; batch = s.batch }
    else { const q = location.hash.slice(1); setMode("make", /^[A-Z][A-Za-z0-9]*$/.test(q) ? q : $("q").value) }
    choose(0); ask();
  };
  const hot = window.claude?.hot;
  hot?.snapshot?.(() => ({ mode, q: $("q").value, pick, knobs: ["heat", "mix", "size", "powder"].map(i => $(i).value), batch }));
  hot?.ready ? hot.ready(begin) : begin(hot?.data);
}
