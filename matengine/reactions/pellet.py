"""A pressed pellet that is lit at one end, computed cell by cell; and how long a furnace needs at another temperature.

The front speed cannot be told from the chemistry alone (powder size and pressing matter as much), so its scale comes
from 20 published speeds: about 6 mm/s, off by a factor of 1.7 in the typical case and of 2.8 for one in five.
What the simulation adds is how preheating, ready-made product mixed in, and the size of the pellet change the picture.
"""
import numpy as np
from numba import njit

R = 8.314462618
SPEED = 6.6e-3, .62, 2.8                                            # m/s at 1700 K, power of the own temperature, 80 % range as a factor
WIDTH = 6e-4                                                        # m, how far the heat runs ahead of the front
ZELDOVICH = 4.                                                      # how sharply the reaction speeds up with temperature
SWITCH = .85                                                        # a reaction sets in at this share of the lowest melting point (mixtures melt lower than pure materials)
LIVES = .70                                                         # the front dies if setting in takes more than this share of its own heat (found by simulation)
SPREAD = 300e3                                                      # J/mol, typical barrier for atoms moving through oxides
CELL = 5e-5                                                         # m


def front_speed(own_temperature):
    """Usual front speed in mm/s with the range that holds four of five published speeds."""
    v = SPEED[0] * (own_temperature / 1700) ** SPEED[1] * 1e3
    return v, v / SPEED[2], v * SPEED[2]


def lives(start, own, switch):
    """Does a front keep going? A quick stand-in for the simulation, right for pellets from 6 to 12 mm across."""
    return switch - start <= LIVES * (own - start)


@njit(cache=True)
def _run(cells, most, dt, a, start, hot, rise, k0, barrier, switch, loss, sigma):
    """Explicit steps until everything has reacted or the front is dead. Returns the number of steps and 400 frames."""
    room, t, new, u = 298.15, np.full(cells, start), np.zeros(cells), np.zeros(cells)
    temps, done, every = np.zeros((400, cells), np.float32), np.zeros((400, cells), np.float32), 1
    kept, before, s, burning = 0, -1., 0, True
    while s < most and burning:
        if s % every == 0:
            if kept == 400:                                         # keep every second frame from here on
                for f in range(200):
                    temps[f], done[f] = temps[2 * f], done[2 * f]
                kept, every = 200, every * 2
            if s % every == 0:
                temps[kept], done[kept] = t, u
                kept += 1
        lit = u[8] < .9                                             # the hot wire is switched off once the first half millimetre has reacted
        for i in range(cells):
            west = t[i - 1] if i else (max(hot, t[0]) if lit else t[0])
            east = t[i + 1] if i < cells - 1 else (t[-1] + start) / 2           # the far end stands on a plate that takes heat away
            x, q = t[i], 0.
            if x > switch and u[i] < 1:
                r = min(1., dt * k0 * np.exp(-barrier / x)) * (1 - u[i])
                u[i] += r
                q = r * rise
            new[i] = x + a * (west - 2 * x + east) + q - dt * (loss * (x - room) + sigma * (x**4 - room**4))
        t, new = new, t
        s += 1
        if s % 2000 == 0:
            now = u.sum()
            burning = now < .985 * cells and now > before + 1e-3
            before = now
    return s, every, temps[:kept], done[:kept]


def burn(own, plain, switch, start=298.15, length=.03, radius=.006, speed=None):
    """Simulate a pellet lit at one end.

    own: temperature the mixture reaches by itself from `start` (K), with any product mixed in
    plain: the same for the plain mixture at room temperature; it fixes how fast the material reacts
    switch: temperature at which the reaction sets in (K); length and radius in m; speed: front speed of the plain mixture in m/s
    Returns times (s), positions (m), temperatures (K) and reacted share per cell, the front speed (m/s) and the time until all is done.
    """
    speed = speed or front_speed(plain)[0] / 1e3
    alpha = speed * WIDTH                                           # materials with fast fronts are the ones that conduct heat well
    barrier = ZELDOVICH * plain**2 / max(plain - 298.15, 50.)
    k0 = .96 * speed**2 / alpha * ZELDOVICH * np.exp(barrier / plain)
    cells = max(40, int(round(length / CELL)))
    dt = .4 * CELL**2 / alpha
    heat = 2.5e6 * radius / 2                                       # J/m²/K, a pellet pressed to about 60 % of full density
    steps, every, temps, done = _run(cells, 400000, dt, .4, float(start), float(own), float(own - start), k0, barrier, float(switch), 15 / heat, .8 * 5.67e-8 / heat)
    t, share = np.arange(len(temps)) * every * dt, done.mean(1)
    went = done[-1, int(.95 * cells)] > .5
    at = [np.argmax(done[:, int(f * cells)] > .5) for f in (.35, .85)]
    return dict(time=t, position=(np.arange(cells) + .5) * CELL, temperature=temps, reacted=done, burned=bool(went),
                speed=float(.5 * length / (t[at[1]] - t[at[0]])) if went and at[1] > at[0] else 0.,
                seconds=float(t[np.argmax(share > .95)]) if share[-1] > .95 else float("nan"))


def furnace_time(celsius, hours, seconds=None, celsius_new=None):
    """Same progress in another time or at another temperature (rule of thumb: diffusion with a barrier of 300 kJ/mol).

    Give `seconds` to get the temperature that is needed (°C), or `celsius_new` to get the time (s).
    """
    a = 1 / (celsius + 273.15)
    if seconds is not None:
        return 1 / (a - R / SPREAD * np.log(hours * 3600 / seconds)) - 273.15
    return hours * 3600 * np.exp(SPREAD / R * (1 / (celsius_new + 273.15) - a))
