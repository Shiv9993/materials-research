/* Answers questions from the command line, for tests/test_web.py:  node web/check.js < questions.json > answers.json */
"use strict";
const fs = require("fs"), path = require("path"), { Table, Finder, burn } = require("./finder.js");
const read = f => fs.readFileSync(path.join(__dirname, f), "utf8"), more = JSON.parse(read("recipes.json")), clock = () => performance.now() / 1e3;
let t = clock();
const finder = new Finder(new Table(read("materials.csv"), more), more), ready = clock() - t;
const plain = r => ({ ...finder.describe(r), gap: r.gap, drive: r.drive });
const answers = JSON.parse(fs.readFileSync(0, "utf8")).map(q => {
  t = clock();
  try {
    let routes, violent = 0, pellet;
    if (q.make) [routes, violent] = finder.make(q.make, q.top);
    else if (q.start) routes = finder.start(q.start, q.top);
    else routes = [finder.equation(q.equation)];
    const seconds = clock() - t;
    if (q.burn) { const r = routes[0], hot = r.reaction.ownTemperature(q.burn.start, q.burn.diluent), b = burn({ own: hot, plain: r.own, sets: r.sets, start: q.burn.start, radius: q.burn.radius }); pellet = { burned: b.burned, seconds: b.seconds, speed: b.speed, hottest: b.hottest } }
    return { routes: routes.map(plain), violent, seconds, pellet };
  } catch (e) { return { error: e.message } }
});
console.log(JSON.stringify({ ready, answers }, (k, v) => v === Infinity ? 1e9 : v));
