"""Independent audit of Donier et al. (2015), figures 3 and 6. No solver imports."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy import cos, exp, pi, sin, sqrt
import pdfplumber


@lru_cache(None)
def rule(n):
    """Open Fejér first rule on [0,1], even order."""
    theta = (np.arange(n) + .5)*pi/n
    j = np.arange(1, n//2 + 1)
    weights = (1 - 2*(cos(2*theta[:, None]*j)/(4*j*j - 1)).sum(axis=1))/n
    return (1-cos(theta))/2, weights


def amplitude(r, n):
    """Eq. (12) via s = sin²(theta), including the derivative for Newton."""
    v, w = rule(n)
    theta = pi*v/2
    z = cos(theta)/(2*(1+sin(theta)))
    a = 1.
    for _ in range(20):
        f = r*w*sqrt(pi)/2*sin(theta)*exp(-(a*z)**2)
        if abs(f.sum()-a) < 1e-13:
            return a
        a += (f.sum()-a)/(1+2*a*(f*z*z).sum())
    raise ArithmeticError("amplitude")


def buy(t, x, a, n):
    """Buy integral per unit rate and derivative wrt x. s = t sin²(theta)."""
    v, w = rule(n)
    maximum = np.arctan2(1., sqrt(t-1))[:, None]
    theta = maximum*(1-v**2)
    s_root = sqrt(t)[:, None]*sin(theta)
    d = 2*sqrt(t)[:, None]*cos(theta)
    z = (x[:, None]-a*s_root)/d
    value = w*2*v*maximum*s_root/sqrt(pi)*exp(-z*z)
    return value.sum(axis=1), (-2*z/d*value).sum(axis=1)


def stops(t, r, n):
    a = amplitude(r, n)
    x = np.zeros_like(t, dtype=float)
    for _ in range(30):
        f, g = buy(t, x, a, n)
        if np.max(abs(r*f-x)) < 1e-12:
            return x/a
        x += (r*f-x)/(1-r*g)
    raise ArithmeticError("decay")


def interpolate(x, u):
    """Barycentric interpolation matrix for Chebyshev–Lobatto nodes."""
    weights = (-1.)**np.arange(len(u))
    weights[[0, -1]] *= .5
    delta = x[..., None]-u
    exact = delta == 0
    b = weights/np.where(exact, 1., delta)
    b = np.where(exact.any(axis=-1, keepdims=True), exact, b)
    return b/b.sum(axis=-1, keepdims=True)


def reverse(n, m, goal=10):
    """Simultaneously solve for the whole normalized sell leg, u = sqrt(t-1)."""
    u = (1-cos(pi*np.arange(n+1)/n))/2
    t = 1+u[1:]**2
    v, w = rule(m)
    theta = v*pi/2
    # Sell source times s = 1 + u² sin²(theta). B samples the unknown polynomial.
    B = interpolate(u[1:, None]*sin(theta), u)
    d = 2*u[1:, None]*cos(theta)
    W = w*sqrt(pi)/2*u[1:, None]*sin(theta)
    y = sqrt(1+u*u)-2*u
    for r in np.linspace(.5, goal, 10):
        a = amplitude(r, m)
        for _ in range(25):
            f, g = buy(t, a*y[1:], a, m)
            z = a*(y[1:, None]-B@y)/d
            p = W*exp(-z*z)
            residual = y[1:]-(r/a)*(f-p.sum(axis=1))
            if abs(residual).max() < 2e-12:
                break
            h = -2*z*p/d
            jac = np.diag(1-r*g+r*h.sum(axis=1))-r*np.einsum('ij,ijk->ik', h, B[:, :, 1:])
            y[1:] -= np.linalg.solve(jac, residual)
        else:
            raise ArithmeticError(f"reversal at {r}")
    return u, y


def rms(x):
    return sqrt(np.mean(x*x))


def audit(doc):
    run = Path('runs/dynamics-001')
    data = np.genfromtxt(run/'reverse_10.csv', delimiter=',', names=True)
    delay = np.array([.1, .5, 1.])
    print("order, quadrature, delay to zero, normalized y at 1.1, 1.5, 2")
    for n, m in [(24, 48), (48, 96), (96, 192), (96, 384)]:
        u, y = reverse(n, m)
        price = interpolate(sqrt(delay), u)@y
        roots = np.polynomial.Chebyshev.fit(u, y, n, domain=[0, 1]).roots()
        crossing, = [v.real**2 for v in roots if abs(v.imag) < 1e-10 and 0 < v.real < 1]
        print(n, m, round(crossing, 9), price)
    saved = np.interp(1+delay, data['t'], data['y_over_yT'])
    print("saved reversal", saved)
    np.testing.assert_allclose(price, saved, atol=3e-5)
    times = np.array([2., 5., 10., 100.])
    stopped = np.genfromtxt(run/'stop_10.csv', delimiter=',', names=True)
    value = stops(times, 10, 192)
    print("direct decay", value)
    np.testing.assert_allclose(value, np.interp(times, stopped['t'], stopped['y_over_yT']),
                               rtol=0, atol=1e-10)

    # Infer nominal log-spaced sample times only after checking PDF coordinates.
    for r, path in zip([.1, 1., 10.], doc.pages[7].curves[6:9], strict=True):
        x, y_pdf = np.array(path['pts']).T
        log_t = np.arange(81)/40
        np.testing.assert_allclose(x, 308.008+56.65*log_t, atol=.06, rtol=0)
        t = 10**log_t[1:]
        actual = (97.446-y_pdf[1:])/87.1
        for label, rate in [('nominal', r), ('amplitude as rate', amplitude(r, 192))]:
            predicted = stops(t, rate, 192)
            error = 87.1*(np.log10(predicted)-actual)
            yield [3, r, label, rate, len(t), rms(error), max(abs(error)), 'PDF points']

    red = next(c for c in doc.pages[10].curves if c['stroking_color'][0] == .869141)
    x, y_pdf = np.array(red['pts']).T
    t, actual = (x-243.698)/79.825, (155.418-y_pdf)/83.
    # Insert the plotted sell history into Eq. (9) with an exact buy leg.
    # The PDF has duplicate abscissae near the switch. Average those ordinates.
    post = t > 1
    grid, index = np.unique(t[post], return_inverse=True)
    heights = np.bincount(index, weights=actual[post])/np.bincount(index)
    grid, heights = np.r_[1., grid], np.r_[1., heights]
    a = amplitude(10., 192)
    for now in [1.1, 1.5]:
        x_now = a*np.interp(now, grid, heights)
        positive = buy(np.array([now]), np.array([x_now]), a, 192)[0][0]
        for count in (50000, 100000):
            lag = np.linspace(0, sqrt(now-1), count+1)[1:]
            past = a*np.interp(now-lag**2, grid, heights)
            integrand = exp(-((x_now-past)/(2*lag))**2)
            negative = np.trapezoid(np.r_[1., integrand], dx=lag[0])/sqrt(pi)
            print("PDF residual (RHS - price)/A", now, count,
                  round((10*(positive-negative)-x_now)/a, 7))
    print("Approximate zero from PDF", np.interp(0, heights[::-1], grid[::-1]))
    for label, mask, predicted in [
            ('buy', (t > .02) & (t < .95), sqrt(t)),
            ('sell', (t > 1.01) & (t < 1.98), None)]:
        if predicted is None:
            estimate = interpolate(sqrt(t[mask]-1), u)@y
        else:
            estimate = predicted[mask]
        error = estimate-actual[mask]
        yield [6, 10, label, 10, len(error), rms(error), max(abs(error)), 'y/yT']


if __name__ == '__main__':
    with pdfplumber.open('materials/article.pdf') as doc:
        rows = list(audit(doc))
    with open('audit/results.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['figure', 'label_r', 'check', 'input_r', 'vertices', 'rms', 'max_abs', 'unit'])
        writer.writerows(rows)
