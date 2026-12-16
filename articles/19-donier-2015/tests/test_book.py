"""Synthetic reader example. It is never used in the paper replication."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from book import Book, load_stop


class TestBook(unittest.TestCase):
    def test_synthetic_constant_buy_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'synthetic_stop.csv'
            path.write_text('t_over_T,t,y,y_over_yT,m_next,t_fixed_Q,y_fixed_Q\n'
                            '0,0,0,0,4,0,0\n'
                            '0.25,0.25,0.5,0.5,4,0.0625,0.25\n'
                            '1,1,1,1,0,0.25,0.5\n'
                            '4,4,0.25,0.25,0,1,0.125\n')
            t, y, T = load_stop(path, 4, 1., 1., fixed_volume=True)
        np.testing.assert_array_equal(t, [0., .0625, .25, 1.])
        np.testing.assert_array_equal(y, [0., .25, .5, .125])
        self.assertEqual(T, .25)
        equilibrium = Book(0., t, y, T, 4., 1., 1., 16)
        self.assertAlmostEqual(equilibrium.quote(0., .001, -1)[0], -np.sqrt(.002), places=11)
        self.assertAlmostEqual(equilibrium.quote(0., .001, +1)[0], np.sqrt(.002), places=11)
