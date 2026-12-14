"""Run from articles/19-donier-2015 with python -m unittest discover -s tests."""
import csv
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from base import amplitudes
from solver import decay, history, information, root, solve, stopped_balance
from validation import direct_buy, read


class Numerics(unittest.TestCase):
    def test_bad_steps_and_failure(self):
        for t, m in [([0, 0], [1]), ([1, 2], [1]), ([0, 1], []), ([0, 1], [np.nan])]:
            with self.assertRaises(ValueError):
                solve(t, m)
        with self.assertRaises(ValueError):
            solve([0, 1], [1], J=0)
        with self.assertRaises(ArithmeticError):
            root(lambda x: x*x+1, 0, 2)
        with self.assertRaises(ArithmeticError):
            root(lambda x: .3-x, 0, 1, iterations=1)

    def test_singular_cell(self):
        # Even a constant path contributes on the cell containing the current time.
        f = history(np.array([0., .25]), np.array([0.]), np.array([2.]), 6)
        self.assertAlmostEqual(f(0), 1/np.sqrt(np.pi))
        u = np.linspace(0, .5, 10001)
        self.assertAlmostEqual(f(.7), 2*np.trapezoid(np.exp(-(1.4*u)**2), u)/np.sqrt(np.pi), 8)

    def test_scaling_sign_and_causality(self):
        t = np.linspace(0, 1, 41)
        m = np.repeat([2., 0., -1., 1.], 10)
        y = solve(t, m)
        self.assertTrue(y[10] > y[20] > y[30])
        np.testing.assert_allclose(solve(t, -m), -y, atol=1e-10)
        np.testing.assert_allclose(solve(4*t, 3*m, D=4, J=3), 4*y, atol=1e-10)
        np.testing.assert_array_equal(solve(t[:11], m[:10]), y[:11])
        np.testing.assert_array_equal(solve(t, m*0), 0)

    def test_linear_limit_and_switch(self):
        r = 1e-4
        t = np.linspace(0, 2, 101)
        expected = np.sqrt(t)-2*np.sqrt(np.maximum(0, t-1))
        actual = solve(t, np.repeat([r, -r], 50))*np.sqrt(np.pi)/r
        np.testing.assert_allclose(actual, expected, atol=5e-8)
        self.assertAlmostEqual(np.interp(0, actual[50:][::-1], t[50:][::-1]), 4/3, 3)

    def test_continuation_against_original_integral(self):
        rates = np.array([.1, 1, 10, 100, 1000])
        for r, A in zip(rates, amplitudes(rates, 96)[0]):
            for x in (-1., 0., A*.55):
                expected = direct_buy(1.5, x, r, A)-x
                self.assertAlmostEqual(stopped_balance(1.5, r, A)(x), expected, 8)

    def test_short_and_long_decay(self):
        r = 10.
        A = amplitudes(np.array([r]), 96)[0][0]
        short, far = decay([1.000001, 10000], r, A)
        self.assertAlmostEqual((1-short/A)/.001, 1, delta=.001)
        self.assertAlmostEqual(far*np.sqrt(40000*np.pi)/r, 1, delta=.001)

    def test_components(self):
        t = np.array([0, 1-1e-10, 1, 1+1e-10, 100.])
        np.testing.assert_allclose(information(t, 1, 1, .1, 1),
                                   [0, .1/np.e, .1/np.e, .1/np.e, .1], atol=1e-10)
        self.assertAlmostEqual(information(100., 2, 3, .1, 1), .6)


class SavedRun(unittest.TestCase):
    folder = Path('runs/dynamics-001')

    def test_handoff(self):
        for r in (1, 10, 100):
            data = read(self.folder/f'stop_{r}.csv')
            self.assertTrue(np.all(np.diff(data['t']) > 0))
            self.assertAlmostEqual(np.dot(data['m_next'][:-1], np.diff(data['t_fixed_Q'])), 1)
            np.testing.assert_allclose(data['y_fixed_Q'], data['y']/np.sqrt(r))
            for t in (.01, .1, 1.):
                self.assertEqual(np.count_nonzero(data['t'] == t), 1)
            # Eq. (8) at a saved price. Keep only the history before the stop.
            i = np.flatnonzero(data['t'] == 1)[0]
            self.assertEqual(data['m_next'][i], 0)
            x = data['y'][i]
            book_source = history(data['t'][:i+1], data['y'][:i], data['m_next'][:i], 8)
            self.assertAlmostEqual(book_source(x)-x, 0, delta=1e-5)

    def test_saved_reversal_equation(self):
        # Independent composite trapezoid on a uniform square-root lag grid.
        for r in (1, 10, 1000):
            data = read(self.folder/f'reverse_{r}.csv')
            A = data['y'][data['t'] == 1][0]
            for t in (1.1, 1.5, 2.):
                x = np.interp(t, data['t'], data['y'])
                u = np.linspace(0, np.sqrt(t-1), 250001)[1:]
                history_y = np.interp(t-u*u, data['t'], data['y'])
                kernel = np.exp(-((x-history_y)/(2*u))**2)
                sell = r/np.sqrt(np.pi)*np.trapezoid(np.r_[1., kernel], dx=u[0])
                residual = direct_buy(t, x, r, A)-sell-x
                self.assertLess(abs(residual)/A, 1e-4)

    def test_cost_from_saved_rates(self):
        trips = read(self.folder/'roundtrip.csv')
        for row in trips[trips['n'] == trips['n'].max()]:
            data = read(self.folder/f"reverse_{row['r']:g}.csv")
            dq = np.diff(data['t'])*data['m_next'][:-1]
            self.assertAlmostEqual(dq.sum(), 0)
            self.assertEqual(data['m_next'][data['t'] == 1][0], -row['r'])
            cost = dq @ ((data['y'][1:] + data['y'][:-1])/2)
            self.assertGreater(cost, 0)
            # Raw trapezoid on both legs vs analytic buy plus trapezoidal sell.
            self.assertAlmostEqual(cost/row['cost'], 1, delta=1e-5)

    def test_figure7_reuse(self):
        data = read(self.folder/'components.csv')
        mechanical = read(self.folder/'stop_1.csv')
        np.testing.assert_allclose(data['mechanical'], mechanical['y'], atol=1e-14)
        np.testing.assert_allclose(data['total'], data['mechanical']+data['information'])

    def test_against_reference(self):
        summary = json.loads((self.folder/'checks.json').read_text())
        self.assertLess(summary['max_execution_relative'], .001)
        self.assertLess(summary['max_direct_gap_r10'], .001)
        with (self.folder/'comparison.csv').open() as f:
            points = list(csv.DictReader(f))
        self.assertEqual(len(points), 45)
        for row in points:
            self.assertAlmostEqual(float(row['computed'])-float(row['pdf_approx']),
                                   float(row['delta']))
