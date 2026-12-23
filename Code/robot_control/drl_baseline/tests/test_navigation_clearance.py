"""Geometry and scan-only steering checks without an Isaac process."""
import math
import unittest

import numpy as np

from drl_baseline.avoidance import Avoidance, associate, centres
from drl_baseline.route_clearance import clear, repair


# Use a point obstacle to make the swept-volume boundary testable without a USD scene.
def obstacle(location):
    return lambda centre, half: np.all(abs(centre - location) <= half)


def arc(x, y, start=-1., stop=1., n=23):
    theta = math.atan2(y, x) + np.linspace(start, stop, n)
    return [x, y] - .25 * np.column_stack((np.cos(theta), np.sin(theta)))


class RouteTests(unittest.TestCase):
    def test_middle_of_long_edge_and_reverse(self):
        for route in ([[0.,0.,0.], [4.,0.,0.]], [[4.,0.,0.], [0.,0.,0.]]):
            low = obstacle([2., .20, .03])
            self.assertFalse(clear(route, low))
            result = repair(route, low)
            self.assertTrue(clear(result, low))
            np.testing.assert_array_equal(result[[0,-1]], route)
            self.assertGreater(np.max(abs(result[:, 1])), .2)

    def test_vertical_band_and_diagonal(self):
        route = [[0.,0.,0.], [1.,1.,0.]]
        self.assertFalse(clear(route, obstacle([.30,.70,.025])))
        self.assertTrue(clear(route, obstacle([.50,.50,.005])))
        self.assertTrue(clear(route, obstacle([.50,.50,.49])))

    def test_endpoints_fixed_and_no_escape(self):
        route = [[0.,0.,0.], [1.,0.,0.]]
        self.assertIsNone(repair(route, obstacle([.04,.02,.1])))
        self.assertIsNone(repair(route, lambda p,h: True))
        np.testing.assert_array_equal(repair(route, lambda p,h: False), route)
        with self.assertRaises(ValueError):
            clear([[0.,0.,0.],[1.,math.nan,0.]], None)

    def test_retains_corners_height_and_immutable_input(self):
        path = np.array([[0.,0.,.001],[1.,1.,.002],[1.,4.,.001]])
        source = path.copy()
        q = obstacle([1.13, 2.5, .04])
        adjusted = repair(path, q)
        self.assertTrue(clear(adjusted, q))
        np.testing.assert_array_equal(path, source)
        np.testing.assert_array_equal(repair(adjusted, q), adjusted)


# These cases exercise only the optional scripted controller, including how its tracking behaves
# when the robot itself rotates.
class AvoidanceTests(unittest.TestCase):
    def test_partial_arc_wrap_and_wall(self):
        points = np.vstack([arc(2, 1, -.6, .35), arc(-2, -.5)])
        found = centres(np.roll(points, 7, axis=0))
        np.testing.assert_allclose(found[found[:, 0].argsort()], [[-2,-.5], [2,1]], atol=1e-8)
        self.assertFalse(len(centres(np.column_stack((np.ones(20), np.linspace(-.2,.2,20))))))

    def test_matching_exclusive_and_ages_out(self):
        tracks = associate([], np.array([[1.,0.]]), 0.)
        tracks = associate(tracks, np.array([[.9,0.],[.86,0.]]), .1)
        self.assertEqual(sorted(t.samples for t in tracks), [1,2])
        self.assertAlmostEqual(tracks[0].velocity[0], -1.)
        self.assertEqual(len(associate(tracks, [], .4)), 2)
        self.assertEqual(len(associate(tracks, [], .6)), 0)

    def test_static_pedestrian_during_robot_motion(self):
        controller = Avoidance()
        for i in range(5):
            p = np.array([i*.04,0.,0.])
            action = controller({'goal':[.1,0.]}, arc(1-p[0], .2), p, i*.1)
            self.assertEqual(action,[.6,0.])
        self.assertEqual(controller.tracks[0].samples,5)

    def test_crossing_occlusion_reset_and_bounds(self):
        controller = Avoidance()
        for t in (0.,.1,.2):
            action = controller({'goal':[.1,0.]}, arc(.65, 1.4-t), np.zeros(3), t)
        self.assertNotEqual(controller.choice, 'base')
        self.assertTrue(np.all(np.abs(action) <= 1))
        empty = np.empty((0,2))
        controller({'goal':[.1,0.]}, empty, np.zeros(3), .3)
        self.assertNotEqual(controller.choice, 'base')
        self.assertEqual(controller({'goal':[.1,0.]}, empty, np.zeros(3), 0.), [.6,0.])
        self.assertFalse(controller.tracks)

    def test_slows_for_perpendicular_crossing_on_either_side(self):
        for side in (-1, 1):
            c = Avoidance()
            c({'goal':[.1,0.]}, arc(1.96,side*1.14), np.zeros(3), 0.)
            action = c({'goal':[.1,0.]}, arc(1.96,side*1.05), np.zeros(3), .1)
            self.assertEqual(c.choice,'slow')
            self.assertAlmostEqual((action[0]+1)/4, .10)

    def test_no_slowdown_for_cleared_or_distant_crossing(self):
        for x,y in [(1.96,.5), (3.4,-1.05), (-1.9,-1.)]:
            c = Avoidance()
            c({'goal':[.1,0.]}, arc(x,y-.09), np.zeros(3), 0.)
            action = c({'goal':[.1,0.]}, arc(x,y), np.zeros(3), .1)
            self.assertEqual(action,[.6,0.])

    def test_turn_replaces_misleading_straight_line_prediction(self):
        tracks = []
        for i,p in enumerate([[1.7,-.4],[1.7,-.31],[1.7,-.22],[1.61,-.22]]):
            tracks = associate(tracks, np.array([p]), i*.1)
        self.assertEqual(len(tracks),1)
        np.testing.assert_allclose(tracks[0].velocity, [-.9,0.], atol=1e-10)

    def test_crossing_at_rotated_pose(self):
        c = Avoidance()
        pose = np.array([3., 7., math.pi/2])
        c({'goal':[.1,0.]}, arc(1.96,-1.14), pose, .0)
        c({'goal':[.1,0.]}, arc(1.96,-1.05), pose, .1)
        self.assertEqual(c.choice,'slow')
        np.testing.assert_allclose(c.tracks[0].velocity,[-.9,0.],atol=1e-10)

    def test_ordinary_velocity_changes_still_smoothed(self):
        tracks = []
        for i,p in enumerate([[1.7,-.4],[1.7,-.31],[1.7,-.24]]):
            tracks = associate(tracks, np.array([p]), i*.1)
        self.assertAlmostEqual(tracks[0].velocity[1], .77)

if __name__ == '__main__':
    unittest.main()
