"""Find reactions that make a material, or that start from given materials, the fastest first.

Speed classes
    S   by itself: lit at one point, a front runs through the pressed powder in seconds
    P   the same, but only after preheating
    F   needs a furnace: minutes to days
The line between seconds (S, P) and furnace (F) is tested on published reactions. All 184 published fast reactions start
from an element or swap the metals of a salt, so nothing else is called fast. `sure` marks answers that stay the same when
the heat of the reaction moves by two standard errors and the limits by 7 %; a mixture with a fuel is surely slow only if
it hardly heats up even when preheated. The line between S and P comes from the simulation in pellet.py and is only an
estimate.
"""
import itertools
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .pellet import SWITCH, burn, front_speed, furnace_time, lives
from .thermo import R, T, T0, Reaction, Table

HOT = 1800.                                                         # K, a mixture this hot burns through even if nothing melts (Merzhanov)
MELTS = 1.1                                                         # so does one that melts its first element or halide with this margin (Su)
PREHEAT = 1000.                                                     # K, highest preheating considered
VIOLENT = 2800.                                                     # K, a fuel that gets this hot with one of FEEDS, free or in a compound, is not suggested
RISE = 300.                                                         # K, a preheated mixture has to get this much hotter by itself
GAS_IN = 100.                                                       # bar, highest pressure of a gas that takes part
CLOSE = 5.                                                          # kJ per mol of atoms, energies cannot tell such small differences
CHARGE = {e: int(n) for n, v in {
    1: "H Li Na K Rb Cs Ag", 2: "Be Mg Ca Sr Ba Zn Cd Hg", 3: "B Al Ga In Sc Y La Nd Sm Eu Gd Dy Ho Er Tm Yb Lu Cu Au Tl",
    4: "C Si Ge Sn Pb Ti Zr Hf Ce Pr Tb Fe Co Ni Rh Pd Pt", 5: "P As Sb Bi V Nb Ta Ir", 6: "S Se Te Cr Mo W Ru", 7: "Mn Re", 8: "Os"}.items() for e in v.split()}
HALOGENS, ALKALI, EARTHS = "F Cl Br I".split(), "Li Na K Rb Cs".split(), "Mg Ca Sr Ba".split()
FEEDS = "O S Se Te P As Sb Bi".split() + HALOGENS                   # what makes a fuel burn violently
FUELS = "Fe Ti Ni Co Mn Cu Nb Ta W Mo Zr Si Al V Cr Sn".split()     # metals that can replace a part of their oxide and burn with oxygen
TOXIC = "As Ba Be Cd Hg Pb Tl Se Te Os Ni Co Cr Sb V".split()


def problem(comp, start):
    """Why a material is left out as a starting material (start=True) or as a product, or None."""
    n = lambda *e: sum(comp.get(k, 0) for k in e)
    metals = set(comp) - set("H B C N O P S Se Te As Si".split()) - set(HALOGENS)
    plus = sum(CHARGE.get(e, 0) * v for e, v in comp.items())
    if len(comp) == 1:
        return "poisonous element" if set(comp) & ({"F", "Cl", "Br"} if start else {"P", "As", "F", "Cl", "Br"}) else None
    if 3 * n("N") + 2 * n("O") + n(*HALOGENS) > plus + .02 * sum(comp.values()):
        return "nitrate, chlorate, peroxide, azide or similar: can explode"
    if n("Mn") and 2 * n("O") - plus + 7 * n("Mn") > 5.5 * n("Mn") or start and n("Cr") and 2 * n("O") - plus + 6 * n("Cr") > 5 * n("Cr"):
        return "strong oxidiser"
    if n("C") and (n("H") or n("N") and metals <= {"Li", "Na", "K", "Rb", "Cs", "Ca", "Hg", "Ag", "Cu"}) or n("C") and set(comp) - {"C"} <= {"Ag", "Cu", "Hg", "Au"}:
        return "organic, cyanide or acetylide"
    if n("N") and not metals and n("S", "Se", "Te"):
        return "can explode"
    if n(*HALOGENS) and not metals and n("P", "As", "S", "Se", "Te") and not n("N"):
        return "poisonous halide"
    if not start and n("P", "As") and not n("O") and metals <= {"Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Al", "Zn"}:
        return "gives off a deadly gas with moisture"
    return None


def link(paper):
    """Web address of a paper given as a DOI, as 'openalex W…' or as an address."""
    return paper if paper.startswith("http") else "https://openalex.org/" + paper[9:] if paper.startswith("openalex ") else "https://doi.org/" + paper


@dataclass
class Route:
    """One way to make something, with everything the finder knows about it."""
    reaction: Reaction
    speed: str                                                      # S, P or F
    sure: bool                                                      # is seconds-or-furnace beyond doubt?
    own: float                                                      # temperature it reaches by itself from room temperature, K
    start: float = T0                                               # preheating it needs, K
    gap: float = 0.                                                 # kJ per mol of atoms that another mixture would be more stable
    instead: list = field(default_factory=list)                     # rows of that other mixture
    drive: float = 0.                                               # free energy given off in kJ per mol of atoms, at room or furnace temperature, whichever is more
    lasts: float = np.inf                                           # above this temperature (K) the product gives off gas and falls apart
    violent: bool = False

    @property
    def switch(self):
        """Temperature at which the reaction sets in, K."""
        return SWITCH * min(self.reaction.first_melt, HOT)

    @property
    def dilute(self):
        """Share of ready-made product to mix in so that the product survives its own heat (0 if none is needed, None if that puts the front out)."""
        if self.lasts >= self.own:
            return 0.
        for share in np.arange(.05, .95, .05):
            hot = self.reaction.own_temperature(self.start, diluent=share)
            if hot < self.lasts:
                return float(share) if lives(self.start, hot, self.switch) else None
        return None

    def simulate(self, start=None, diluent=0., **size):
        """Light a pellet of this mixture; see pellet.burn. start: preheating in K; diluent: share of ready-made product."""
        start = self.start if start is None else start
        return burn(self.reaction.own_temperature(start, diluent=diluent), self.own, self.switch, start=start, **size)


class Finder:
    def __init__(self, table=None):
        t = self.table = table or Table()
        r = {k: {int(i): v for i, v in d.items()} for k, d in t.records.items() if k not in ("titles", "pairs")}
        self.titles = t.records.get("titles", {})
        self.names, self.used, self.papers, self.furnace = r["names"], r["used"], r["fast"], r["furnace"]
        self.names.update({t.find(a): b for a, b in (("LiH3O2", "LiOH·H2O"), ("Sr(OH)2", "Sr(OH)2"), ("Ba(OH)2", "Ba(OH)2"))})
        self.comps, self.relatives, self.close = {}, {}, {}
        p = t.records.get("pairs", {"fuels": [], "feeds": [], "flash": []})
        self.pairs = {(a, b): x == "1" for a, line in zip(p["fuels"], p["flash"]) for b, x in zip(p["feeds"], line)}
        col = t.column
        halide = (t.comp[:, [col[e] for e in HALOGENS]] > 0).any(1)
        self.wets = (t.simple | halide) & ~t.gas
        self.feeds = (t.comp[:, [col[e] for e in FEEDS]] > 0).any(1)
        self.fuels = (t.simple | (t.comp[:, col["O"]] == 0) & ~halide) & ~t.gas
        self.acid = t.find("P2O5")
        self.salt = [col[e] for e in HALOGENS]
        self.nonmetal = [col[e] for e in "H B C N O P S As Se Te".split() + HALOGENS]
        self.stock = [i for i, n in self.used.items() if n >= 4 and not t.simple[i] and problem(self.comp(i), True) is None
                      and (t.gas[i] or t.num["Tm"][i] > 320) and i not in (t.find("CO"), t.find("CO2")) and not self.watery(i)]
        pair = np.flatnonzero(halide & t.measured & ((t.comp > 0).sum(1) == 2) & (t.num["Tm"] > 320))
        self.salts = [i for i in pair if problem(self.comp(i), True) is None]
        self.ash = {t.find(f) for f in "MgO Al2O3 CaO MgCl2 CaCl2 LiCl NaCl KCl MgF2 CaF2 LiF NaF MgBr2 CaBr2 LiBr NaBr MgI2 CaI2 LiI NaI".split()}
        self.donors = [t.find(f) for f in "Li3N Mg3N2 Ca3N2 Na2S Li2S MgB2 CaC2 Mg2Si Li2Se Na2Se".split()]

    # ---- all about one route, in plain values --------------------------------------------------------------------------
    def describe(self, r, simulate=True):
        """A dictionary with everything worth telling about a route."""
        t, x = self.table, r.reaction
        product = x.right[0]
        mass = lambda i: float(t.comp[i] @ t.mass)
        solids = [(i, n * mass(i)) for i, n in zip(x.left, x.n_left) if not t.gas[i]]
        whole = sum(m for _, m in solids)
        d = {"reaction": x.text(self.name), "product": self.name(product),
             "speed": {"S": "seconds, by itself", "P": "seconds, after preheating", "F": "minutes to days, in a furnace"}[r.speed], "sure": r.sure,
             "own temperature (K)": round(r.own), "melts first (K)": round(x.first_melt) if x.first_melt < 1e8 else None}
        if not r.violent:
            d["mix (% by weight)"] = {self.name(i): round(100 * m / whole, 1) for i, m in solids}
        if r.speed != "F":
            v = front_speed(r.own)
            d["front (mm/s)"] = [round(q, 1) for q in v]
            if r.speed == "P":
                d["preheat to (K)"] = round(r.start)
            if simulate and not r.violent:
                b = r.simulate()
                d["simulation"] = {"burns through": b["burned"], "seconds for 3 cm": round(b["seconds"], 1) if b["burned"] else None, "hottest (K)": round(float(b["temperature"].max()))}
            if r.dilute != 0:
                d["product survives up to (K)"], d["mix in ready-made product (%)"] = round(r.lasts), r.dilute and round(100 * r.dilute)
        else:
            celsius, hours = self.furnace_at(x)
            known = self.furnace.get(product)
            d["furnace"] = {"celsius": round(celsius), "hours": hours, "from": "rule of thumb" if not known else f"{known[0]} published recipe{'s' * (known[0] > 1)}" + ("" if known[2] else ", which do not state the time")}
            if known:
                d["published"] = [{"celsius": c, "hours": h, "from": p, "doi": q} for c, h, p, q in known[3]]
            top = min([t.num["Tm"][i] for i in x.right if not t.gas[i] and np.isfinite(t.num["Tm"][i])], default=2300.) - 273.15 - 100
            hot = max(min(furnace_time(celsius, hours, seconds=10), top), celsius)
            d["flash heating"] = {"celsius": round(hot), "seconds": float(f"{max(10., furnace_time(celsius, hours, celsius_new=hot)):.2g}")}
        gas = sum(n for i, n in zip(x.right, x.n_right) if t.gas[i])
        d["gas (litres from 10 g)"] = round(float(gas * 24.5 * 10 / whole), 1)
        if self.doubt(r) or r.gap > CLOSE and product not in self.papers:
            d["may give instead"] = [self.name(i) for i in r.instead]
        if product in self.relatives:
            d["new composition, treated as a mixture of"] = [self.name(i) for i in self.relatives[product]]
        d["papers on fast synthesis"] = [{"title": self.titles.get(p, ""), "link": link(p)} for p in self.papers.get(product, [])]
        d["care"] = self.care(r, d["gas (litres from 10 g)"])
        return d

    def care(self, r, litres):
        """Short safety notes."""
        t, x = self.table, r.reaction
        left, right = [set(self.comp(i)) for i in x.left], [set(self.comp(i)) for i in x.right]
        free = {e for i, c in zip(x.left, left) if t.simple[i] and not t.gas[i] for e in c}
        gases = {self.name(i) for i in x.left if t.gas[i]}
        notes = []
        if r.violent:
            powder = [i for i in x.left if not t.gas[i]]
            why = next((f"{self.name(i)} and {self.name(j)} alone can go off like a flash" for i in powder for j in powder if self.flash(i, j)), "throws out molten or burning material")
            notes.append(f"VIOLENT: {why}. Do not mix these powders; take another route")
        elif r.speed != "F":
            notes.append(f"glows at up to {r.own - 273:.0f} °C within seconds: gram amounts, behind a shield, away from anything that burns; "
                         + ("follow the paper" if x.right[0] in self.papers else "no paper on it here, so only for people trained in this"))
            if any(self.feeds[i] for i in x.left) and free:
                notes.append("weigh exactly: with other amounts the same powders can get much hotter")
        elif r.own > 1500:
            notes.append(f"once it starts it can heat itself to {r.own - 273:.0f} °C: gram amounts, warm it up slowly")
        hot = r.own if r.speed != "F" else self.furnace_at(x)[0] + 273.15
        vapour = sorted(self.name(i) for i in x.left if not t.gas[i] and t.num["Tb"][i] < hot)
        if vapour:
            notes.append(f"{', '.join(vapour)}: turns to vapour at this heat and can burst a closed tube")
        if free & set("Li Na K Rb Cs Ca Sr Ba Mg Al Ti Zr Hf P".split()):
            notes.append(f"fine {', '.join(sorted(free & set('Li Na K Rb Cs Ca Sr Ba Mg Al Ti Zr Hf P'.split())))} powder catches fire in air; never use water on it")
        if litres > 1:
            notes.append(f"sets free {litres:g} litres of gas from 10 g: never in a closed vessel")
        if gases & {"O2", "H2", "N2", "NH3"}:
            notes.append(f"needs {', '.join(sorted(gases))} gas" + (", which has to reach the inside of the powder" if r.speed != "F" else ""))
        poison = set().union(*left, *right) & set(TOXIC)
        if poison:
            notes.append(f"{', '.join(sorted(poison))}: poisonous dust; work in a fume hood or glove box")
        if any(c & {"S", "Se", "Te", "P", "As"} and not c & {"O"} and len(c) > 1 for c in right):
            notes.append("the product can give off poisonous gas with acid or moisture")
        if any(c & set(HALOGENS) for c in left):
            notes.append("halides fume in moist air: keep them dry")
        return notes

    # ---- small helpers -------------------------------------------------------------------------------------------------
    def comp(self, i):
        if i not in self.comps:
            v = self.table.comp[i]
            self.comps[i] = {self.table.elements[j]: float(v[j]) for j in np.flatnonzero(v)}
        return self.comps[i]

    def name(self, i):
        return self.names.get(int(i), self.table.names[int(i)])

    def row(self, formula):
        """Row of a material in the table. A composition that is not there is added as a mixture of its relatives."""
        i, relatives = self.table.add(formula)
        if relatives:
            self.relatives[i] = relatives
            self.wets = np.append(self.wets, False)
            self.feeds = np.append(self.feeds, bool(set(self.comp(i)) & set(FEEDS)))
            self.fuels = np.append(self.fuels, not set(self.comp(i)) & {"O", *HALOGENS})
        return i

    def find(self, formula, start=False):
        """The same, but refuses what the finder leaves out for safety."""
        i = self.row(formula)
        why = problem(self.comp(i), start)
        if why:
            raise ValueError(f"{formula} is left out: {why}")
        return i

    def watery(self, i):
        c = self.comp(i)
        return "H" in c and "O" in c and "N" not in c and c["H"] > 3.1 * sum(v for e, v in c.items() if e not in "HO")

    # ---- the speed rule --------------------------------------------------------------------------------------------------
    def swaps(self, rows, amount):
        """Does a halogen of the starting materials end up with a metal that it was not bound to before?"""
        c, out = self.table.comp, np.zeros(len(rows), bool)
        u, at = np.unique(rows, return_inverse=True)
        for n in np.flatnonzero((c[u][:, self.salt] > 0).any(1)[at].reshape(rows.shape).any(1)):
            left, right = rows[n][amount[n] < 0], rows[n][amount[n] > 0]
            for h in self.salt:
                had = (c[left[c[left, h] > 0]] > 0).any(0)
                had[self.salt] = False
                out[n] |= had.any() and any(c[p, h] > 0 and not (had & (c[p] > 0)).any() for p in right)
        return out

    def judge(self, rows, amount):
        """Many reactions at once. rows: materials (n x k), amount: below zero for starting materials, above for products, 0 for unused.

        Returns own temperature, class (0 S, 1 P, 2 F) and sure.
        """
        t = self.table
        u, at = np.unique(rows, return_inverse=True)
        at = at.reshape(rows.shape)
        h, s = t.heat(u, T)
        g = t.H[u][:, None] + h - T * s
        backwards = sum(amount[:, j:j + 1] * (g[at[:, j]] + (t.gas[rows[:, j]] * R * np.log(np.where(amount[:, j] < 0, GAS_IN, 1.)))[:, None] * T)
                        for j in range(rows.shape[1])) >= 0
        end = np.where(backwards.any(1), T[backwards.argmax(1)], T[-1])  # hotter than this the reaction runs backwards
        need = sum(np.maximum(amount[:, j:j + 1], 0) * h[at[:, j]] for j in range(rows.shape[1]))
        has = sum(np.maximum(-amount[:, j:j + 1], 0) * h[at[:, j]] for j in range(rows.shape[1]))
        solid = (amount < 0) & ~t.gas[rows]
        tm = t.num["Tm"][rows]
        melt = np.where(solid & np.isfinite(tm), tm, 1e9).min(1)
        wets = (solid & self.wets[rows]).any(1) & ~((amount < 0) & t.gas[rows]).any(1)     # a melt closes the pores a gas needs
        heat = -(amount * t.H[rows]).sum(1)
        error = np.sqrt(((amount * t.error[rows])**2).sum(1))
        k = np.clip(((np.minimum(PREHEAT, .95 * melt) - T[0]) / 10).astype(int), 0, len(T) - 1)
        start, warm = T[k], has[np.arange(len(k)), k]

        def own(have):
            i = np.clip((need <= have[:, None]).sum(1) - 1, 0, len(T) - 2)
            a, b = np.take_along_axis(need, i[:, None], 1)[:, 0], np.take_along_axis(need, i[:, None] + 1, 1)[:, 0]
            return np.minimum(np.clip(T[i] + 10 * (have - a) / np.maximum(b - a, 1e-9), T[0], T[-1]), end)

        def fast(heat, f):
            ok = lambda x: (x >= HOT * f) | (wets & (x >= MELTS * melt * f))
            x, y = own(heat), own(heat + warm)
            return ok(x) & (x > 600), ok(x) & (x > 600) | ok(y) & (y - start >= RISE * f), x, y - start
        left = amount < 0
        proven = (left & t.simple[rows] & ~t.gas[rows]).any(1) | self.swaps(rows, amount)
        can = proven | (left & ~t.gas[rows] & ~(t.comp[u][:, self.nonmetal] > 0).any(1)[at]).any(1)      # or an alloy
        by, quick, x, _ = fast(heat, 1.)
        less, more = fast(heat - 2 * error, 1.07), fast(heat + 2 * error, .93)
        sure = (less[1] == quick) & (more[1] == quick) & np.where(quick, proven, ~can | (more[3] < .93 * RISE))
        by, quick = by & can, quick & can
        alone = by & lives(T0, x, SWITCH * np.minimum(melt, HOT))
        return x, np.where(alone, 0, np.where(quick, 1, 2)), sure

    def route(self, reaction, **more):
        """Everything about one balanced reaction."""
        t = self.table
        rows = np.array([reaction.left + reaction.right])
        amount = np.concatenate([-reaction.n_left, reaction.n_right])[None]
        own, k, sure = (float(v[0]) for v in self.judge(rows, amount))
        r = Route(reaction, "SPF"[int(k)], bool(sure), own, **more)
        if r.speed == "P":
            r.start = next((s for s in np.arange(350, PREHEAT, 50.) if lives(s, reaction.own_temperature(s), r.switch)), PREHEAT)
        atoms = reaction.n_right @ t.comp[reaction.right]
        hot = self.furnace_at(reaction)[0] + 273.15 if r.speed == "F" else T0
        leave = .01 if r.speed == "F" else 1.
        best = t.stable(atoms, hot, leave, trust=reaction.right)
        g = lambda i, n, hot, p: float(np.dot(n, t.gibbs(i, hot) + t.gas[i] * R * hot * np.log(p))) / atoms.sum() / 1e3
        left, right = np.array(reaction.left), np.array(reaction.right)
        r.gap = round(max(0., g(right, reaction.n_right, hot, leave) - g(np.array(list(best)), list(best.values()), hot, leave)), 6)
        r.drive = max(g(left, reaction.n_left, h, .2) - g(right, reaction.n_right, h, leave) for h in (T0, hot))      # possible at one end is enough
        r.lasts = self.lasts(reaction.right[0], own) if r.speed != "F" else np.inf
        r.instead = sorted(best, key=lambda i: -best[i] * t.atoms[i])
        r.violent = bool(self.violent(rows, amount, np.array([own]))[0])
        return r

    def lasts(self, i, own):
        """Temperature up to which a nitride or another gas-rich material survives next to its gas at 100 bar."""
        t = self.table
        if t.gas[i] or not t.comp[i, t.column["N"]]:
            return np.inf
        falls = lambda hot: any(t.gas[k] for k in t.stable(t.comp[i], hot, GAS_IN, trust=(i,)))
        low, high = T0, float(min(own, 3500.))
        if not falls(high):
            return np.inf
        for _ in range(7):
            mid = (low + high) / 2
            low, high = (low, mid) if falls(mid) else (mid, high)
        return low

    def violent(self, rows, amount, own):
        """Would a mixture throw out burning material, as a whole or because two of its powders go off by themselves?"""
        t, left, k = self.table, amount < 0, rows.shape[1]
        element, gas = (left & t.simple[rows] & ~t.gas[rows]).any(1), (left & t.gas[rows]).any(1)
        whole = (element | ~gas) & (left & self.feeds[rows]).any(1) & (own >= VIOLENT)
        u, at = np.unique(rows, return_inverse=True)
        at, flash = at.reshape(rows.shape), np.zeros((len(u), len(u)), bool)
        powder = [i for i in np.unique(at[left]) if not t.gas[u[i]]]
        for i in powder:
            for j in powder:
                flash[i, j] = i != j and self.flash(int(u[i]), int(u[j]))
        return whole | np.any([left[:, i] & left[:, j] & flash[at[:, i], at[:, j]] for i in range(k) for j in range(k)], axis=0)

    def flash(self, a, b):
        """Can the powder a go off with the powder b by themselves, perhaps while they are ground together?

        True if a is a fuel (an element, or a compound without oxygen and halogens), b holds one of FEEDS, and a is an alkali metal,
        or the two reach 2,800 K in their hottest ratio, or 1,800 K if b gives off oxygen or iodine below 1,000 K. True also for P2O5
        with a strong base: they react violently when warmed at one spot (NOAA, CAMEO Chemicals 4233).
        """
        t = self.table
        if a == self.acid:
            c = set(self.comp(b))
            return "O" in c and c <= {"O", "H", *ALKALI, *EARTHS}
        if not (self.fuels[a] and self.feeds[b]):
            return False
        if (a, b) not in self.pairs:
            easy = b == t.find("I") or t.find("O2") in t.stable(t.comp[b], 1000., .2, trust=(b,))
            self.pairs[a, b] = bool(t.simple[a]) and next(iter(self.comp(a))) in ALKALI or self.hottest(a, b) >= (HOT if easy else VIOLENT)
        return self.pairs[a, b]

    def hottest(self, a, b):
        """Own temperature of two materials in the ratio that gets hottest. What is left over only has to be warmed up."""
        t, best = self.table, 0.
        for share in np.arange(1, 10) / 10:                         # of the atoms that come from a
            n = np.array([share / t.atoms[a], (1 - share) / t.atoms[b]])
            end = t.stable(n @ t.comp[[a, b]], trust=(a, b))
            best = max(best, Reaction(t, [a, b], list(end), n, list(end.values())).own_temperature())
        return best

    def furnace_at(self, reaction):
        """Usual furnace temperature (°C) and time (h): published for the product, else a guess from its melting point that is
        typically 150 °C off (straight line through the published recipes of 2,351 products). 12 h is the usual time."""
        for i in reaction.right:
            if i in self.furnace and self.furnace[i][1]:
                return float(self.furnace[i][1]), float(self.furnace[i][2] or 12)
        tm = max((self.table.num["Tm"][i] for i in reaction.right if not self.table.gas[i]), default=1800.)
        return float(np.clip(476 + .556 * (tm if np.isfinite(tm) else 1800.), 600, 1900) - 273.15), 12.

    # ---- balancing many reactions at once --------------------------------------------------------------------------------
    def balanced(self, sets):
        """sets: list of (product, starting materials, by-products). Returns rows and amounts, per formula of the product, of those
        that balance in exactly one way. Starting materials have amounts below zero."""
        if not sets:
            return np.zeros((0, 1), int), np.zeros((0, 1))
        k = max(len(a) + len(b) for _, a, b in sets) + 1
        rows, sign = np.array([[x] * k for x, _, _ in sets]), np.zeros((len(sets), k))
        for i, (_, a, b) in enumerate(sets):
            m = len(a) + len(b)
            rows[i, 1:m + 1], sign[i, 1:len(a) + 1], sign[i, len(a) + 1:m + 1] = [*a, *b], 1, -1
        c = self.table.comp[:, self.table.comp[np.unique(rows)].any(0)]
        m, x = (c[rows[:, 1:]] * sign[:, 1:, None]).swapaxes(1, 2), c[rows[:, 0]]
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        good = s > 1e-9 * s[:, :1]
        y = np.einsum("nkj,nk,nek,ne->nj", vt, np.where(good, 1 / np.where(good, s, 1), 0), u, x)
        real = sign[:, 1:] != 0
        ok = (good.sum(1) == real.sum(1)) & (np.abs(np.einsum("nej,nj->ne", m, y) - x).max(1) < 1e-6) & (np.where(real, y, 1) > 1e-6).all(1)
        return rows[ok], np.concatenate([np.ones((len(sets), 1)), -y * sign[:, 1:]], 1)[ok]

    def reaction(self, rows, amount):
        """Reaction object from one row of `balanced`; the main product comes first."""
        left, right = np.flatnonzero(amount < -1e-9), np.flatnonzero(amount > 1e-9)
        order = lambda k: sorted(k, key=lambda j: (self.table.gas[rows[j]], j))
        left, right = order(left), order(right)
        return Reaction(self.table, rows[left], rows[right], -amount[left], amount[right])

    # ---- make a material -------------------------------------------------------------------------------------------------
    def sets(self, x):
        """Possible starting materials and by-products for the product x."""
        t, f = self.table, self.table.find
        E = set(self.comp(x))
        need = [e for e in self.comp(x) if e not in "OH"] or list(E)
        single, own, salt = {e: [] if e in ("F", "Cl", "Br") else [int(t.pure[t.column[e]])] for e in need}, [], {e: [] for e in need}
        for i in sorted(self.stock, key=lambda i: (-self.used[i], i)):
            c = set(self.comp(i))
            hit = [e for e in need if e in c]
            if i == x or not hit:
                continue
            if c <= E and len(hit) > 1:
                own.append(i)
            elif len(hit) == 1 and c - {hit[0]} <= {"O", "C", "H", "N"} and ("O" in c or "N" in c or not c & {"C", "H"} - E):
                single[hit[0]].append(i)
        for i in self.salts:
            c = self.comp(i)
            e = next(k for k in c if k not in HALOGENS)
            if e in salt and e not in "BCSiGe" and len(salt[e]) < 4 and not c.keys() & E - {e}:
                salt[e].append(i)
        most = max(2, int(4000 ** (1 / len(need))))
        single = {e: v[:min(most, 7)] for e, v in single.items()}
        bases = [set(c) for c in itertools.product(*single.values())]
        for d in own[:12]:                                          # compounds that bring several of the elements, such as TiC for Ti3SiC2
            rest = [single[e][:3] for e in need if e not in self.comp(d)]
            twice = [None] + [i for e in need if e in self.comp(d) for i in single[e][:2]]
            bases += [{d, *c[:-1]} | ({c[-1]} - {None}) for c in itertools.product(*rest, twice)]
            bases += [{d, o, *c} for o in own[:12] if o > d for c in itertools.product(*[single[e][:2] for e in need if e not in self.comp(d) and e not in self.comp(o)])]
        out, seen = [], set()

        def add(left, by):
            key = frozenset(left), frozenset(by)
            if key not in seen and x not in left and not set(left) & set(by) and len(left) + len(by) < 10:
                seen.add(key)
                out.append((tuple(sorted(left)), tuple(sorted(by))))
        o2, carbon, oxide = f("O2"), f("C"), [(f("Mg"), f("MgO")), (f("Al"), f("Al2O3")), (f("Ca"), f("CaO"))]
        for b in bases:
            left_over = set().union(*(self.comp(i) for i in b)) - E
            gas = [f(g) for e, g in (("C", "CO2"), ("H", "H2O"), ("N", "NH3")) if e in left_over]
            add(b, gas)
            add(b, gas + [o2])
            if "O" in E and not any(t.simple[i] and not set(self.comp(i)) <= set(FUELS) for i in b):
                add(b | {o2}, gas)
            if "O" in left_over and not gas:                        # take the oxygen away with a metal, or with carbon in a furnace
                for metal, ash in oxide:
                    add(b | {metal}, [ash])
                add(b | {carbon}, [f("CO")])
        if "O" not in E and not E & set(HALOGENS):                  # halide and salt swap partners
            give = [d for d in self.donors if set(self.comp(d)) & E]
            for c in itertools.product(*[salt[e] + [int(t.pure[t.column[e]])] for e in need]) if len(need) <= 4 else ():
                halogens = {h for i in c for h in self.comp(i) if h in HALOGENS}
                if len(halogens) != 1:
                    continue
                for d in give:
                    metal = next(e for e in self.comp(d) if e in ("Li", "Na", "Mg", "Ca"))
                    if metal in E:
                        continue
                    by = f(metal + halogens.copy().pop() + ("2" if metal in ("Mg", "Ca") else ""))
                    keep = {i for i in c if not (t.simple[i] and set(self.comp(i)) <= set(self.comp(d)))}
                    for extra in ({}, {"N2"} if "N" in E else {}):
                        add(keep | {d}, [by] + [f(g) for g in extra])
        return out

    def make(self, product, top=10):
        """Ways to make a material (formula), fastest first. Returns a list of routes and the number of violent ones left out."""
        t = self.table
        x = self.find(product)
        if t.gas[x] or t.num["Tm"][x] < 320:
            raise ValueError(f"{product} is not a solid; the finder is made for solid materials")
        rows, amount = self.balanced([(x, a, b) for a, b in self.sets(x)])
        if not len(rows):
            return [], 0
        rows, amount = self.blend(rows, amount)
        fine = ~(((amount < 0) & t.simple[rows] & ~t.gas[rows]).any(1) & ((amount > 0) & (rows == t.find("O2"))).any(1))      # no oxygen gets away from a hot metal
        if not fine.any():
            return [], 0
        rows, amount = rows[fine], amount[fine]
        own, speed, sure = self.judge(rows, amount)
        left, by = amount < 0, (amount > 0) & (rows != x)
        hot = self.violent(rows, amount, own)
        usual = np.zeros(len(t))
        usual[list(self.used)] = np.log10(1 + np.array(list(self.used.values())))
        usual[t.simple | t.gas] = 3
        rare = (left & (usual[rows] < np.log10(5))).any(1)
        cost = (100 * speed - 20 * sure + 6 * (by & ~t.gas[rows]).sum(1) + 2 * left.sum(1) + (left & t.gas[rows]).sum(1) + 8 * rare
                - 1.5 * (left * usual[rows]).sum(1) / left.sum(1))
        routes, count, kinds = [], 0, {}
        for k in np.argsort(np.round(cost, 6), kind="stable"):
            kind = speed[k], frozenset(rows[k][left[k] & t.simple[rows[k]] & ~t.gas[rows[k]]]), frozenset(rows[k][by[k]])
            if hot[k] or kinds.get(kind, 0) >= 3:                   # three variations of the same idea are enough
                continue
            kinds[kind] = kinds.get(kind, 0) + 1
            r = self.route(self.reaction(rows[k], amount[k]))
            if r.drive > (-1. if r.speed == "F" else 0.):
                routes.append(r)
            count += 1
            if len(routes) >= 3 * top or count >= 12 * top:
                break
        routes = self.tidy(routes)
        routes = [r for r in routes if not self.doubt(r)] or routes
        waste = lambda r: any(not t.gas[i] for i in r.reaction.right[1:])      # a solid by-product has to be washed out afterwards
        routes.sort(key=lambda r: (r.speed == "F", r.lasts < r.own, not r.sure, waste(r), "SPF".index(r.speed)))
        return routes[:top], int(hot.sum())

    def doubt(self, r):
        """Would another mixture clearly win? Not asked for products that papers already report from fast reactions."""
        return r.gap > 2 * CLOSE and r.reaction.right[0] not in self.papers

    @staticmethod
    def tidy(routes):
        """Of routes with the same starting materials and main product keep the one with the most stable by-products (violent and calm ones apart)."""
        best, key = {}, lambda r: (frozenset(r.reaction.left), r.reaction.right[0], r.violent)
        for r in routes:
            if key(r) not in best or r.gap < best[key(r)].gap - 1e-6:
                best[key(r)] = r
        return [r for r in routes if best[key(r)] is r]

    def blend(self, rows, amount):
        """For oxides: put in only as much of one element as metal as the mixture needs to burn by itself."""
        t = self.table
        o2 = t.find("O2")
        key = lambda r, a: frozenset(int(i) for i, v in zip(r, a) if v < -1e-9)
        cold = {key(r, a): k for k, (r, a) in enumerate(zip(rows, amount))}
        new_rows, new_amount = [], []
        for k, (r, a) in enumerate(zip(rows, amount)):
            s = key(r, a)
            metal = [i for i in s if t.simple[i] and not t.gas[i]]
            if o2 not in s or len(metal) != 1 or not set(self.comp(metal[0])) <= set(FUELS):
                continue
            e = next(iter(self.comp(metal[0])))
            for c, j in cold.items():
                if s - {metal[0], o2} <= c - {o2} and len(c - s) == 1 and e in self.comp(next(iter(c - s))):
                    both = np.unique(np.concatenate([r[a != 0], rows[j][amount[j] != 0]]))
                    v1, v0 = (np.array([w[q == i].sum() for i in both]) for q, w in ((r, a), (rows[j], amount[j])))
                    o = int(np.flatnonzero(both == o2)[0])
                    least = v0[o] / (v0[o] - v1[o]) if v0[o] > 0 else 0.                    # enough metal to leave no oxygen over
                    new_rows += [both] * 9
                    new_amount += [np.where(np.abs(v := f * v1 + (1 - f) * v0) < 1e-9, 0, v) for f in least + (1 - least) * (np.arange(9) + (least == 0)) / 10]
                    break
        if not new_rows:
            return rows, amount
        k = max(rows.shape[1], *map(len, new_rows))
        pad = lambda v, fill: np.array([np.concatenate([q, np.full(k - len(q), fill)]) for q in v])
        nr, na = pad(new_rows, rows[0, 0]).astype(int), pad(new_amount, 0.)
        _, speed, sure = self.judge(nr, na)
        good = ((speed == 0) & sure).reshape(-1, 9)
        first = np.where(good.any(1), good.argmax(1), 0) + 9 * np.arange(len(good))
        first = first[good.any(1)]
        return np.concatenate([pad(rows, rows[0, 0]).astype(int), nr[first]]), np.concatenate([pad(amount, 0.), na[first]])

    # ---- start from given materials --------------------------------------------------------------------------------------
    def start(self, materials, top=10):
        """Reactions that the given starting materials (formulas) can undergo, fastest first. Violent ones lead the list as a warning."""
        t = self.table
        left = [self.find(m, True) for m in materials]
        if len(set(left)) != len(left) or not 1 <= len(left) <= 6:
            raise ValueError("give one to six different starting materials")
        steps = {1: 1, 2: 40, 3: 14, 4: 9, 5: 7, 6: 7}[len(left)]
        gases = [t.find(g) for g in "CO2 H2O NH3 N2 O2 CO HCl".split()]
        sets, seen = [], set()
        for n in range(len(left), 0, -1):
            for group in itertools.combinations(left, n):
                inside = t.within(np.flatnonzero(t.comp[list(group)].any(0)))
                c = t.comp[list(group)] / t.atoms[list(group), None]
                parts = [p for p in itertools.product(range(1, steps + 1), repeat=n) if sum(p) == steps] if n > 1 else [(1,)]
                outcome = sorted({frozenset(t.stable(np.array(p) @ c, hot, .01, trust=group)) - set(group) for p in parts for hot in (T0, 1300.)}, key=sorted)
                count = Counter(i for o in outcome for i in o)
                often = sorted(count, key=lambda i: (-count[i], i))[:12]
                often += [g for g in gases if g in inside and g not in often]
                known = [i for i in inside if i not in group and self.product(i)
                         and (t.measured[i] or i in self.papers or i in self.furnace or i in count or self.near(i))]
                extra = [()] + [(b,) for b in often] + list(itertools.combinations(often, 2))
                for x in known:
                    for by in extra + [tuple(sorted(o - {x})) for o in outcome if x in o and len(o) > 3]:
                        key = group, frozenset(by) | {x}
                        if x not in by and not set(by) & set(group) and key not in seen:
                            seen.add(key)
                            sets.append((x, group, by))
        rows, amount = self.balanced(sets)
        if not len(rows):
            return []
        own, speed, sure = self.judge(rows, amount)
        left_, right = amount < 0, amount > 0
        order = np.lexsort((right.sum(1), -left_.sum(1), ~sure, speed))
        hot = self.violent(rows, amount, own)[order]
        routes = []
        for k in np.r_[order[hot][:3 * top], order[~hot][:12 * top]]:
            r = self.route(self.reaction(rows[k], amount[k]))
            if r.drive > (-1. if r.speed == "F" else 0.):
                routes.append(r)
        routes = [r for r in self.tidy(routes) if r.violent or not self.doubt(r)]
        fame = lambda i: 0 if i in self.papers else 1 if i in self.furnace or t.simple[i] else 2
        routes.sort(key=lambda r: ("SPF".index(r.speed), r.lasts < r.own, not r.sure, r.gap > CLOSE, fame(r.reaction.right[0]), -len(r.reaction.left), len(r.reaction.right), r.gap))
        return ([r for r in routes if r.violent][:max(1, top // 3)] + [r for r in routes if not r.violent])[:top]

    def near(self, i):
        """Is a compound at most CLOSE above the most stable mixture of its elements?"""
        if i not in self.close:
            t = self.table
            best = t.stable(t.comp[i], T0, trust=[i])
            rows, n = [i, *best], np.array([-1., *best.values()])
            self.close[i] = i in best or -(n @ t.gibbs(rows, T0)) / t.atoms[i] < CLOSE * 1e3
        return self.close[i]

    def product(self, i):
        """Is this material worth making: solid, allowed, not one of the by-products?"""
        t = self.table
        return not t.gas[i] and t.num["Tm"][i] > 320 and i not in self.ash and problem(self.comp(i), False) is None

    def main_first(self, rows):
        """Order products so that the material people want comes first: most elements, no plain oxide of the reducing metal, no gas."""
        return sorted(rows, key=lambda i: (bool(self.table.gas[i]), i in self.ash, -len(self.comp(i)), -self.table.atoms[i]))

    def equation(self, text):
        """A reaction written out, 'Ti + 2 B -> TiB2'. Amounts are worked out anew."""
        sides = re.split(r"\s*(?:-+>|=+>?|→|⟶)\s*", text.strip())
        if len(sides) != 2 or not all(sides):
            raise ValueError("write a reaction as  A + B -> C + D")
        names = [[re.sub(r"^\d+(\.\d+)?\s*(?=[A-Z(\[])", "", p.strip()) for p in re.split(r"\s+\+\s+|\s*\+\s*(?=[\dA-Z(\[])", s)] for s in sides]
        left, right = [self.find(n, True) for n in names[0]], [self.find(n) for n in names[1]]
        b = self.table.balance(left, right)
        if b is None:
            raise ValueError("this reaction cannot be balanced in exactly one way with positive amounts")
        return self.route(Reaction(self.table, left, right, *b))
