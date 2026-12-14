"""Donier et al. (2015), Eq. (9). Internal units D = J = 1."""
from functools import lru_cache
from math import erf, erfc, exp, isfinite, pi, sqrt

import numpy as np


@lru_cache(maxsize=12)
def gauss(n):
    """Gauss–Legendre nodes and weights on (0, 1)."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def root(balance, lo, hi, *, tol=2e-12, iterations=75):
    """Bisect a decreasing sign crossing. Never return an unconverged iterate."""
    left, right = balance(lo), balance(hi)
    if not (isfinite(left) and isfinite(right) and left >= 0 >= right and lo <= hi):
        raise ArithmeticError(f"unbracketed balance on [{lo}, {hi}]: {left}, {right}")
    if left == 0:
        return lo
    if right == 0:
        return hi
    for _ in range(iterations):
        mid = (lo + hi) / 2
        value = balance(mid)
        if not isfinite(value):
            raise ArithmeticError("nonfinite balance")
        if value == 0 or hi - lo <= tol:
            return mid
        if value > 0:
            lo = mid
        else:
            hi = mid
    raise ArithmeticError(f"bisection failed on [{lo}, {hi}]")


def history(t, y, rates, nodes):
    """Fix past cells at time t[-1]. Interpolate price linearly in physical time."""
    lag = np.sqrt(t[-1] - t)
    h = lag[-2]
    q, w = gauss(nodes)
    # u = sqrt(t_now - s) removes the singular kernel. Omit the current cell.
    # Rationalise the difference of nearly equal square roots for remote cells.
    width = np.diff(t[:-1]) / (lag[:-2] + lag[1:-1])
    u = lag[1:-1, None] + width[:, None] * q
    fraction = (1-q) * (lag[:-2, None] + u) / (lag[:-2] + lag[1:-1])[:, None]
    past = (y[:-1, None] + fraction * np.diff(y)[:, None]).ravel()
    weight = ((rates[:-1] * width)[:, None] * w / sqrt(pi)).ravel()
    inverse = 0.5 / u.ravel()

    def integral(x):
        z = abs(x - y[-1]) / (2 * h)
        # Exact Gaussian integral for the line ending at the unknown x.
        last = h / sqrt(pi) if z == 0 else h * erf(z) / (2 * z)
        return rates[-1] * last + np.sum(weight * np.exp(-((x - past) * inverse)**2))

    return integral


def solve(t, rates, *, D=1., J=1., nodes=6, stopped=None, decay_nodes=96):
    """Prices on N+1 nodes, N signed rates over [t_i,t_{i+1}).

    With stopped=(r,A), start at time 1 after the exact unit-duration buy,
    in unit D,J. This specialisation selects the falling branch for a mirror sell.
    """
    t, rates = np.asarray(t, float), np.asarray(rates, float)
    if (t.ndim != 1 or len(t) < 2 or rates.shape != (len(t)-1,)
            or not np.isfinite(t).all() or not np.isfinite(rates).all()
            or np.any(np.diff(t) <= 0) or not (0 < D < np.inf and 0 < J < np.inf)
            or t[0] != (1 if stopped else 0)):
        raise ValueError("need increasing finite times, one rate per cell and D,J > 0")
    rates = rates / J
    y = np.zeros_like(t)
    if stopped:
        if D != 1 or J != 1 or np.any(rates != -stopped[0]):
            raise ValueError("exact buy history requires unit D,J and a mirror sell")
        y[0] = stopped[1]
    maximum_rate = np.maximum.accumulate(abs(rates))
    for i, now in enumerate(t[1:], 1):
        contribution = history(t[:i+1], y[:i], rates[:i], nodes)
        prior = stopped_balance(now, *stopped, decay_nodes) if stopped else lambda x: -x
        bound = maximum_rate[i-1] * sqrt((now-t[0])/pi) + 1e-10
        try:
            y[i] = root(lambda x: prior(x) + contribution(x), -bound,
                        y[i-1] if stopped else bound)
        except ArithmeticError as exc:
            raise ArithmeticError(f"step {i}, t={now}: {exc}") from exc
    return y * sqrt(D)


def tail(x):
    """Decaying similarity solution of 2g'' + xg' - g = 0."""
    return exp(-x*x/4)/sqrt(pi) - x*erfc(x/2)/2


def stopped_balance(t, r, A, nodes=96):
    """Eq. (16) RHS minus x, for x <= A. Use a cancellation-safe continuation.

    Continue buying through t, then remove the fictitious sources on (1,t].
    Below the moving buy price the continued book is known analytically.
    """
    if t <= 1 or r <= 0 or A <= 0:
        raise ValueError("expected t > 1, r > 0, A > 0")
    q, w = gauss(nodes)
    # sqrt(s/t) = cos(theta), so sqrt(t-s) = sqrt(t) sin(theta).
    angle = np.arctan(sqrt(t-1))
    # Cluster at zero to resolve the narrow boundary layer at small r.
    u = sqrt(t) * np.sin(angle*q**2)
    future = A * sqrt(t) * np.cos(angle*q**2)
    weights = (2 * q * r * angle * sqrt(t/pi)) * w * np.cos(angle*q**2)
    c = tail(A) / A

    def balance(x):
        z = x / sqrt(t)
        continued = sqrt(t) * (tail(z) - c*z) / (1+c)
        return continued - np.sum(weights * np.exp(-((x-future)/(2*u))**2))

    return balance


def decay(times, r, A, nodes=96):
    """Independent post-stop roots. No marching or accumulated tail error."""
    return np.array([root(stopped_balance(t, r, A, nodes), 0., A) for t in times])


def information(t, m, T, gamma, zeta):
    """Exponential correlation in Eqs. (24)–(25), in raw price units."""
    t = np.asarray(t, float)
    end = np.minimum(t, T)
    return m * gamma * (end + np.expm1(-zeta*end) * np.exp(-zeta*(t-end)) / zeta)
