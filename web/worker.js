"use strict";
/* Runs the finder beside the page, so that the page stays quick. Messages in: {id, mode, text} or {id, burn}; out: {id, ...}, {bytes}, {ready} or {broken}. */
if (typeof importScripts === "function") importScripts("finder.js");
const answer = (() => {
  const send = (m, move) => typeof importScripts === "function" ? postMessage(m, move || []) : self.engineSays(m), bytes = {};
  let finder, routes = [];

  async function text(name) {
    const r = await fetch(name), parts = [];
    if (!r.ok) throw new Error(`${name} did not load (${r.status})`);
    const reader = r.body.getReader();
    for (let n = 0; ;) {
      const { done, value } = await reader.read();
      if (done) return new Blob(parts).text();
      parts.push(value); bytes[name] = n += value.length;
      send({ bytes: Object.values(bytes).reduce((a, b) => a + b, 0) });
    }
  }
  const ready = Promise.all(["materials.csv", "recipes.json"].map(text)).then(([csv, json]) => {
    const more = JSON.parse(json);
    finder = new Finder(new Table(csv, more), more);
    send({ ready: finder.table.names.length });
  });
  ready.catch(e => send({ broken: e.message }));

  function find(mode, text) {
    const words = text.split(/[\s,;+]+/).filter(Boolean);
    if (!words.length) throw new Error("write a formula, for example TiB2");
    let violent = 0;
    if (/->|→|=/.test(text)) routes = [finder.equation(text)];
    else if (mode === "equation") throw new Error("write a reaction with an arrow, for example  Ti + 2 B -> TiB2");
    else if (mode === "start") routes = finder.start(words.filter(w => !/^\d+(\.\d+)?$/.test(w)).map(w => w.replace(/^\d+(\.\d+)?(?=[A-Z(\[])/, "")));
    else if (words.length > 1) throw new Error("write one material here, or choose “Mix powders”");
    else [routes, violent] = finder.make(words[0]);
    return { routes: routes.map(r => finder.describe(r)), violent };
  }

  /** route: number in the last answer, or its {own, sets}; start in K, share of ready-made product, radius in m, powder: factor on the front speed */
  function light({ route, start, share, radius, powder }) {
    const r = typeof route === "number" ? routes[route] : route, own = typeof route === "number" ? r.reaction.ownTemperature(start, share) : r.own;
    const b = burn({ own, plain: r.own, sets: r.sets, start, radius, speed: frontSpeed(r.own)[0] / 1e3 * powder }), columns = b.cells / 2, n = b.frames.length;
    const hot = new Float32Array(n * columns), done = new Float32Array(n * columns);
    b.frames.forEach(([t, u], k) => { for (let i = 0; i < columns; i++) { hot[k * columns + i] = t[2 * i]; done[k * columns + i] = u[2 * i] } });
    return { own, columns, count: n, step: b.step, burned: b.burned, seconds: b.seconds, speed: b.speed * 1e3, hottest: b.hottest, hot, done };
  }

  return async m => {
    try {
      if (m.burn) { const p = light(m.burn); return send({ id: m.id, pellet: p }, [p.hot.buffer, p.done.buffer]) }
      await ready;
      const t = performance.now(), found = find(m.mode, m.text);
      send({ id: m.id, ...found, seconds: (performance.now() - t) / 1e3 });
    } catch (e) { send({ id: m.id, error: e.message }) }
  };
})();
if (typeof importScripts === "function") onmessage = e => answer(e.data);
