"""Heat of reactions: formulas, balanced equations, and the temperature a reaction reaches by itself.

Energies come from measurements where they exist, otherwise from Materials Project calculations corrected towards
measurements (scripts/build_reaction_table.py). Heat contents follow one Einstein curve per material plus melting and boiling.
"""
import json
import re
from pathlib import Path

import numpy as np

R = 8.314462618                                                     # J/mol/K
EV = 96485.33                                                       # J/mol per eV
T0 = 298.15
T = np.arange(300., 5001., 10.)                                     # temperatures of the heat balance, K
DATA = Path(__file__).resolve().parents[2] / "models" / "reactions.npz"


def parse(text):
    """{'Ti': 1, 'B': 2} from 'TiB2'. Brackets, decimals and hydrates (CuSO4·5H2O) are fine."""
    s = re.sub(r"\s|_|\{|\}|\$", "", text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")))
    total, token = {}, re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)?|([(\[])|([)\]])(\d+(?:\.\d+)?)?")
    for part in re.split(r"[·•∙*]", s):
        m = re.match(r"(\d+(?:\.\d+)?)?(.*)$", part)
        factor, rest, stack, pos = float(m[1] or 1), m[2], [{}], 0
        while pos < len(rest):
            m = token.match(rest, pos)
            if not m or (m[4] and len(stack) < 2):
                raise ValueError(f"cannot read the formula {text!r}")
            if m[1]:
                stack[-1][m[1]] = stack[-1].get(m[1], 0) + float(m[2] or 1)
            elif m[3]:
                stack.append({})
            else:
                for k, v in stack.pop().items():
                    stack[-1][k] = stack[-1].get(k, 0) + v * float(m[5] or 1)
            pos = m.end()
        if len(stack) != 1 or not stack[0]:
            raise ValueError(f"cannot read the formula {text!r}")
        for k, v in stack[0].items():
            total[k] = total.get(k, 0) + factor * v
    if min(total.values()) <= 0:
        raise ValueError(f"cannot read the formula {text!r}")
    return total


def einstein(theta, t):
    """Heat content (J/mol of atoms) and entropy (J/mol/K) of a solid with one vibration temperature."""
    x = theta / t
    e = np.exp(-x)
    return 3 * R * theta * e / (1 - e), 3 * R * (x * e / (1 - e) - np.log1p(-e))


class Table:
    """All known materials with their energies and heat contents, per formula as named; J, mol and K."""

    def __init__(self, path=DATA):
        with np.load(path, allow_pickle=False) as z:
            self.names, self.elements = z["names"].tolist(), z["elements"].tolist()
            self.comp = np.zeros((len(self.names), len(self.elements)))
            self.comp[z["rows"], z["cols"]] = z["vals"]
            self.atoms = self.comp.sum(1)
            self.num = {k: z[k].astype(float) for k in ("theta", "A", "Tm", "Hm", "cpL", "Tb")}
            self.H, self.S, self.error = z["H"] * 1e3, z["S"].astype(float), z["error"] * EV * self.atoms
            self.mass = z["mass"]                                    # g/mol of the elements
            self.measured, self.gas = z["measured"], z["gas"]
            self.gas_cp = np.zeros((len(self.names), 3))
            self.gas_cp[self.gas] = z["gas_cp"]
            self.records = json.loads(z["records"].tobytes()) if "records" in z else {}
        self.column = {e: i for i, e in enumerate(self.elements)}
        self.known = len(self.names)                                 # rows from here on are compositions that somebody asked for
        self._index()

    def _index(self):
        self.fraction = self.comp / self.atoms[:, None]
        self.simple = (self.comp > 0).sum(1) == 1                     # elements
        self._weight = np.sqrt(np.arange(2, len(self.elements) + 2))   # one number per composition, to look formulas up quickly
        code = self.fraction @ self._weight
        self._order = np.argsort(code, kind="stable")
        self._code = code[self._order]
        has = self.comp > 0
        self._absent = [np.flatnonzero(has[:self.known, j]) for j in range(len(self.elements))]
        self.pure = np.array([np.flatnonzero(self.simple & has[:, j])[0] for j in range(len(self.elements))])   # row of each element

    def __len__(self):
        return len(self.names)

    def vector(self, comp):
        v = np.zeros(len(self.elements))
        for k, n in comp.items():
            if k not in self.column:
                raise ValueError(f"no data for the element {k}")
            v[self.column[k]] = n
        return v

    def find(self, formula):
        """Row of a material, or an error that says it is not known."""
        v = self.vector(parse(formula))
        v /= v.sum()
        a, b = np.searchsorted(self._code, v @ self._weight + np.array([-.003, .003]))
        rows = self._order[a:b]
        d = np.abs(self.fraction[rows] - v).max(1, initial=0)
        if not len(rows) or d.min() > 2e-4:
            raise ValueError(f"{formula} is not among the {self.known:,} known materials")
        return int(rows[np.argmin(d)])

    def heat(self, rows, t):
        """Heat content above 298 K (J) and entropy (J/K) of materials (rows) at the temperatures t (columns)."""
        rows, t = np.atleast_1d(rows), np.atleast_1d(np.asarray(t, float))
        n = self.atoms[rows][:, None]
        theta, a, tm, hm, cpl, tb = (self.num[k][rows][:, None] for k in ("theta", "A", "Tm", "Hm", "cpL", "Tb"))
        theta = np.maximum(theta, 5)
        h0, s0 = einstein(theta, T0)

        def solid(t):
            h, s = einstein(theta, t)
            return n * (h - h0 + a * (t * t - T0**2) / 2), n * (s - s0 + a * (t - T0))
        h, s = solid(t)
        at = np.where(np.isfinite(tm), np.maximum(tm, T0), 1e9)      # melting; room temperature if it is a liquid already
        hs, ss = solid(at)
        q = np.where(tm > T0, n * hm, 0)
        liquid = t >= at
        h = np.where(liquid, hs + q + n * cpl * (t - at), h)
        s = np.where(liquid, ss + q / at + n * cpl * np.log(t / at), s)
        b = np.where(np.isfinite(tb), tb, 1e9)                      # boiling, with Trouton's rule for its heat (within about 10 %)
        hb, sb = hs + q + n * cpl * (b - at), ss + q / at + n * cpl * np.log(b / at)
        cp = R * np.maximum(2.5, 3 * n - 2.5)
        vapour = t >= b
        h = np.where(vapour, hb + 100 * b + cp * (t - b), h)
        s = np.where(vapour, sb + 100 + cp * np.log(t / b), s)
        g = self.gas[rows]
        if g.any():
            c0, c1, c2 = self.gas_cp[rows[g]].T[:, :, None]
            h[g] = c0 * (t - T0) + c1 * (t * t - T0**2) / 2 - c2 * (1 / t - 1 / T0)
            s[g] = c0 * np.log(t / T0) + c1 * (t - T0) - c2 * (t**-2 - T0**-2) / 2
        return h, s + self.S[rows][:, None]

    def gibbs(self, rows, t):
        """Free energy at one temperature in J per formula (elements have H = 0 at 298 K)."""
        h, s = self.heat(rows, t)
        return self.H[np.atleast_1d(rows)] + h[:, 0] - t * s[:, 0]

    def add(self, formula):
        """Row of a material that need not be known: a new composition is treated as the best mixture of its known relatives.

        Returns the row and the rows of those relatives (none for a known material).
        """
        try:
            return self.find(formula), []
        except ValueError:
            v = self.vector(parse(formula))
        mix = self.stable(v)
        rows, n = np.array(list(mix)), np.array(list(mix.values()))
        if self.gas[rows].any() or self.simple[rows].all():
            raise ValueError(f"{formula} is not among the {self.known:,} known materials, and its known relatives do not add up to it")
        w = n * self.atoms[rows] / v.sum()
        self.names.append(formula)
        self.comp, self.atoms = np.vstack([self.comp, v]), np.append(self.atoms, v.sum())
        self.H, self.S = np.append(self.H, n @ self.H[rows]), np.append(self.S, n @ self.S[rows])
        self.error = np.append(self.error, np.sqrt((n * self.error[rows])**2 @ np.ones(len(rows)) + (2e3 * v.sum())**2))
        for k, a in self.num.items():
            self.num[k] = np.append(a, w @ a[rows] if k != "Tb" else np.nan)
        self.measured, self.gas = np.append(self.measured, False), np.append(self.gas, False)
        self.gas_cp = np.vstack([self.gas_cp, np.zeros(3)])
        self._index()
        return len(self) - 1, rows.tolist()

    def within(self, elements):
        """Rows of all known materials made of nothing but these elements (columns)."""
        ok = np.ones(self.known, bool)
        for j in set(range(len(self.elements))) - set(elements):
            ok[self._absent[j]] = False
        return np.flatnonzero(ok)

    def stable(self, atoms, t=T0, leave=1., trust=()):
        """What a mixture of these atoms turns into at the temperature t if it has the time: {row: amount}.

        atoms: amounts per element (one value per column); leave: pressure in bar at which gases leave.
        Materials whose energy was never measured start with a handicap of one standard error, except those in `trust`. New
        compositions (see add) take part only if they are in `trust`, so that nobody is offered what was only asked for before.
        The mixture of lowest free energy is found with the simplex method, starting from the pure elements.
        """
        use = np.flatnonzero(atoms > 1e-9)
        rows = np.r_[self.within(use), sorted(int(i) for i in trust if i >= self.known)].astype(int)
        a = self.comp[np.ix_(rows, use)].T
        g = self.gibbs(rows, t) + self.gas[rows] * R * t * np.log(leave) + self.error[rows] * ~(self.measured[rows] | np.isin(rows, trust))
        b = atoms[use] / atoms.sum() * (1 + 1e-7 * np.sqrt(np.arange(2, len(use) + 2)))      # a hair off, so that no step has size zero
        basis = np.searchsorted(rows, self.pure[use])
        for _ in range(500):
            m = a[:, basis]
            gain = (np.linalg.solve(m.T, g[basis]) @ a - g) / self.atoms[rows]
            j = int(np.argmax(gain))
            if gain[j] < 1e-3:
                break
            x, d = np.linalg.solve(m, b), np.linalg.solve(m, a[:, j])
            step = np.where(d > 1e-11, x / np.maximum(d, 1e-11), np.inf)
            basis[int(np.argmin(step))] = j
        x = np.linalg.solve(a[:, basis], b) * atoms.sum()
        return {int(rows[k]): float(v) for k, v in zip(basis, x) if v > 1e-5 * atoms.sum()}

    def balance(self, left, right):
        """Amounts that balance left -> right per formula of the first product, or None unless there is exactly one way."""
        a = np.concatenate([self.comp[left], -self.comp[right]]).T
        a = a[np.abs(a).sum(1) > 0]
        _, s, vt = np.linalg.svd(a)
        null = vt[(s > 1e-9 * s[0]).sum():]
        if len(null) != 1 or abs(null[0][len(left)]) < 1e-7:
            return None
        v = null[0] / null[0][len(left)]
        return None if v.min() < 1e-6 else (v[:len(left)], v[len(left):])


class Reaction:
    """A balanced reaction with its heat and the temperature it reaches by itself."""

    def __init__(self, table, left, right, n_left, n_right):
        self.table, self.left, self.right = table, [int(i) for i in left], [int(i) for i in right]
        self.n_left, self.n_right = np.asarray(n_left, float), np.asarray(n_right, float)
        self.heat = float(self.n_left @ table.H[self.left] - self.n_right @ table.H[self.right])        # J given off at 298 K
        self.atoms = float(self.n_right @ table.atoms[self.right])
        self.heat_error = float(np.sqrt(((self.n_left * table.error[self.left])**2).sum() + ((self.n_right * table.error[self.right])**2).sum()))
        self._need = None

    def own_temperature(self, start=T0, heat=None, diluent=0.):
        """Temperature of the products when no heat is lost. diluent: share of ready-made product mixed in."""
        if self._need is None:
            self._need = self.n_right @ self.table.heat(self.right, T)[0]
        f = 1 / (1 - diluent) if diluent < 1 else np.inf             # amount to heat, per amount that reacts
        have = (self.heat if heat is None else heat) + float(self.n_left @ self.table.heat(self.left, start)[0][:, 0])
        have += (f - 1) * float(np.interp(start, T, self._need)) if start > T[0] else 0
        return float(np.interp(have, self._need * f, T))

    def drive(self, t=T0):
        """Free energy given off at the temperature t in kJ per mol of atoms; positive means the reaction can happen."""
        g = self.table.gibbs
        return float(self.n_left @ g(self.left, t) - self.n_right @ g(self.right, t)) / 1e3 / self.atoms

    @property
    def first_melt(self):
        """Lowest melting point among the solid starting materials."""
        return float(np.nanmin(self.table.num["Tm"][[i for i in self.left if not self.table.gas[i]]], initial=1e9))

    def text(self, name=None, arrow=" → "):
        name = name or (lambda i: self.table.names[i])
        v = np.concatenate([self.n_left, self.n_right])
        m = next((m for m in range(1, 121) if np.abs(v * m - np.round(v * m)).max() < .01), 1)

        def side(rows, n):
            k = [f"{x * m:.0f}" if abs(x * m - round(x * m)) < .011 else f"{x * m:.3g}" for x in n]
            return " + ".join(("" if q == "1" else q + " ") + name(i) for q, i in zip(k, rows))
        return side(self.left, self.n_left) + arrow + side(self.right, self.n_right)

    __str__ = text
