"""Small CPU regression tests without model files or traces."""

import unittest
from types import SimpleNamespace

import numpy as np

from experiment import prior_error
from replay import Step, hints, simulate, trace
from secant import interpolate
from transport import contenders, score


class Causality(unittest.TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(9)
        x = rng.standard_normal((14, 32))
        err = rng.standard_normal((14, 20))
        pred = interpolate(x, err, 8)
        for i in range(14):
            start = i - i % 8
            past = x[start:i]
            a = past @ past.T / 32
            row = x[i] @ past.T / 32
            weights = np.linalg.solve(1 + a + a*a + .25*np.eye(len(a)), 1 + row + row*row)
            np.testing.assert_allclose(pred[i], weights @ err[start:i], atol=1e-10)
        err[4:] += 100
        x[5:] *= 3
        np.testing.assert_allclose(interpolate(x, err, 8)[:5], pred[:5])
        np.testing.assert_equal(prior_error(err, [8, 6])[[0, 8]], 0)

    def test_bias_space(self):
        z = np.linspace(-.2, .4, 12)
        b = np.zeros(12)
        b[0] = .2
        ids, margin = contenders(z, b, np.ones_like(b))
        self.assertEqual(ids[0], 0)
        self.assertTrue((margin >= 0).all())
        threshold = np.sort(score(z, b))[-11]
        np.testing.assert_allclose(score(z[ids] - margin, b[ids]), threshold)

    def test_admission(self):
        steps = [Step(set(), 0, 0, 1, 0, np.ones((28, 512), bool)) for _ in range(28)]
        steps[0].absent[2, 0] = False
        ids = np.zeros((1, 26, 2), dtype=int)
        ids[..., 1] = 1
        batch = hints(steps, (ids, np.ones_like(ids)), 2, .5, 1, .45)
        self.assertEqual(batch[0], [(2, 1, .45)])
        steps[2].cold = {0}
        steps[2].absent[2, :] = False
        self.assertEqual(hints(steps, (ids, np.ones_like(ids)), 2, .5, 1, .45)[0], batch[0])

    def test_cache(self):
        r = SimpleNamespace(prompt=[], ids=np.array([[[1, 2]], [[2, 3]], [[1, 4]]]), ds=SimpleNamespace(moe_blocks=[3]))
        a, b, c = trace(r, {3: (0, 1)}, 2, 1)
        self.assertEqual((a.cold, b.cold, c.cold, c.host), ({1, 2}, {3}, {4}, 1))
        self.assertTrue(a.absent[0, 3])
        self.assertFalse(b.absent[0, 1])

    def test_partial_and_duplicate(self):
        a = Step(set(), 0, 0, .5, 0, np.empty(0))
        b = Step({7}, 0, 0, .5, 0, np.empty(0))
        for key, expected in ((7, (1, 0)), (6, (0, 1))):
            stats, _ = simulate([a, b], [[(1, key, .1)]*2, []], {1: 2.23})
            self.assertEqual((stats['parts'], stats['waste']), expected)
            self.assertEqual(stats['ontime'], 0)
        a.window = 4
        stats, _ = simulate([a, b], [[(1, 7, .1)]*2, []], {1: 2.23})
        self.assertEqual((stats['issued'], stats['ontime'], stats['parts']), (1, 1, 2))
        stats, _ = simulate([a, b], [[(1, 7, 4.1)], []], {1: 2.23})
        self.assertEqual(stats['issued'], 0)


if __name__ == '__main__':
    unittest.main()
