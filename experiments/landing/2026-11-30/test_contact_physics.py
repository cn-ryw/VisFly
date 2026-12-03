import unittest

import numpy as np

from contact_physics import HARD_IMPACT, OUTSIDE_PAD, solve_contact


class ContactPhysicsTest(unittest.TestCase):
    def solve(self, *, x=2., z=.101, vz=-.15, previous=None):
        p, v, w = np.array([x, 0., z]), np.array([0., 0., vz]), np.zeros(3)
        support, inside, impact, failure, impulse = solve_contact(
            p, np.eye(3), v, w, 1. / .73, np.diag([126., 126., 81.]),
            np.array([1.75, 2.25, -.25, .25]), np.array([0., .0024]),
            np.zeros(4, dtype=bool) if previous is None else previous,
        )
        return p, v, support, inside, impact, failure, impulse

    def test_slow_contact_resolves_penetration(self):
        p, v, support, inside, impact, failure, impulse = self.solve()
        self.assertEqual(failure, 0)
        self.assertTrue(support.all() and inside.all())
        self.assertAlmostEqual(p[2], .1024)
        self.assertAlmostEqual(impact, .15)
        self.assertGreater(v[2], -.002)
        self.assertGreater(impulse, 0)

    def test_hard_impact_uses_pre_impulse_speed(self):
        _, v, _, _, impact, failure, _ = self.solve(vz=-2.)
        self.assertAlmostEqual(impact, 2.)
        self.assertGreater(v[2], -.01)
        self.assertEqual(failure, HARD_IMPACT)

    def test_contact_on_floor_outside_pad(self):
        _, _, support, _, _, failure, _ = self.solve(x=2.55, z=.099)
        self.assertTrue(support.all())
        self.assertEqual(failure, OUTSIDE_PAD)

    def test_departure_drops_support(self):
        p, v, support, _, impact, failure, impulse = self.solve(z=.107, vz=.2, previous=np.ones(4, dtype=bool))
        self.assertFalse(support.any())
        np.testing.assert_array_equal(p, [2., 0., .107])
        np.testing.assert_array_equal(v, [0., 0., .2])
        self.assertEqual((impact, failure), (0., 0))
        self.assertEqual(impulse, 0.)

    def test_slide_over_pad_edge_exposes_outside_feet(self):
        _, _, support, inside, _, failure, _ = self.solve(
            x=2.20, z=.099, previous=np.ones(4, dtype=bool)
        )
        self.assertEqual(int(inside.sum()), 2)
        self.assertLessEqual(int(support.sum()), 2)
        self.assertEqual(failure, OUTSIDE_PAD)


if __name__ == "__main__":
    unittest.main()
