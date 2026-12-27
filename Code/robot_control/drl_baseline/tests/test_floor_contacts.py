"""Side contacts, floor support and mixed PhysX callbacks without an Isaac installation."""

from types import SimpleNamespace
import unittest

import numpy as np

from drl_baseline.floor_contacts import FLOOR, FLOOR_MESHES, FloorSupport
from drl_baseline.hospital_navigation import CROWD_ROOT
from drl_baseline.isaac_episode import BASE, IsaacEpisode, reward_outcome
from examples.thesis_4_4_4.archived_episode import ArchivedEpisode


POINTS = np.array([[0., 0., .001], [1., 0., .001], [1., 1., .001], [0., 1., .001]])
FACES = [0, 1, 2, 0, 2, 3]
WALL = "/root/hospital/Wall"
PERSON = CROWD_ROOT + "/person_03"


def hit(position=(.5, .5, .001), nz=.2):
    return SimpleNamespace(position=position, normal=(0., np.sqrt(1 - nz**2), nz))


def pair(other, offset=0, count=1, reverse=False, shape=None):
    names = [(BASE, BASE + "/wheel"), (other, shape or other)]
    (a, first), (b, second) = names[::-1] if reverse else names
    return SimpleNamespace(actor0=a, actor1=b, collider0=first, collider1=second,
                           contact_data_offset=offset, num_contact_data=count)


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.b = IsaacEpisode.__new__(IsaacEpisode)
        self.b.path_from_id = str
        self.b._floor_supports = {FLOOR: FloorSupport.from_mesh(POINTS, FACES)}
        self.b.contact = False
        self.b.contact_body = None

    def test_only_shared_interior_edges_are_support(self):
        for sense in (True, False):
            self.b._on_contact([pair(FLOOR, reverse=sense)], [hit((.50, .506, .004))])
        self.assertFalse(self.b.contact)
        self.assertTrue(self.b._floor_supports[FLOOR].supports((.3, .3, .001)))
        flipped = FloorSupport.from_mesh(POINTS, [0, 1, 3, 1, 2, 3])
        self.assertTrue(flipped.supports((.3, .7, .001)))
        self.assertFalse(flipped.supports((.3, .3, .001)))

    def test_boundary_height_and_non_seam_contacts_still_stop(self):
        for p in ((0., 0., .001), (.015, .015, .001), (.5, .5, .03), (.5, .8, .001),
                  (-.5, -.5, .001), (.5, .5, float("nan"))):
            with self.subTest(p=p):
                self.b.contact = False
                self.b._on_contact([pair(FLOOR)], [hit(p)])
                self.assertTrue(self.b.contact)

    def test_fail_closed_on_unverified_geometry(self):
        for faces in ([], [0, 1, 2], [0, 1, 6], [0, 0, 0], [0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 3, 2]):
            self.assertIsNone(FloorSupport.from_mesh(POINTS, faces))
        p = POINTS.copy()
        p[3, 2] += .005
        self.b._floor_supports[FLOOR] = FloorSupport.from_mesh(p, FACES)
        self.assertIsNone(self.b._floor_supports[FLOOR])
        self.b._on_contact([pair(FLOOR)], [hit()])
        self.assertTrue(self.b.contact)

    def test_outer_join_requires_continuous_support_at_floor_height(self):
        edge = (.5, -.005, .002)
        for plane, supported in ((None, False), (.002, False), (-.002, False), (float("nan"), False),
                                 (.001, True), (0., True)):
            with self.subTest(plane=plane):
                floor = FloorSupport.from_mesh(POINTS, FACES, plane_height=plane)
                self.assertEqual(floor.supports(edge), supported)
                self.assertFalse(floor.supports((.5, -.03, .002)))
                self.assertFalse(floor.supports((.5, .0, .03)))

    def test_supported_join_does_not_hide_an_obstacle_on_the_seam(self):
        self.b._floor_supports[FLOOR] = FloorSupport.from_mesh(POINTS, FACES, plane_height=0.)
        point = hit((.5, .002, .001))
        self.b._on_contact([pair(FLOOR), pair(WALL, 1)], [point, point])
        self.assertEqual(self.b.contact_body, WALL)
        self.b._on_contact([pair(PERSON), pair(FLOOR, 1)], [point, point])
        self.assertEqual(self.b.contact_body, PERSON)

    def test_distinct_obstacle_even_at_identical_position(self):
        for header in (pair(WALL), pair(FLOOR, shape=FLOOR + "/trim"),
                       pair(PERSON, reverse=True), pair(WALL, shape=FLOOR)):
            self.b.contact = False
            self.b._on_contact([header], [hit()])
            self.assertTrue(self.b.contact)

    def test_surveyed_meshes_use_their_own_geometry_and_keep_real_hits(self):
        self.assertEqual({name.split("/")[3] for name in FLOOR_MESHES},
                         {"Geo_M1_Floor23", "Geo_M2_Floor6", "Geo_M2_Floor7", "Geo_M1_Floor15"})
        self.b._floor_supports = {
            path: FloorSupport.from_mesh(POINTS + [2*i, 0, 0], FACES, plane_height=0.)
            for i, path in enumerate(FLOOR_MESHES)
        }
        for i, path in enumerate(FLOOR_MESHES):
            with self.subTest(path=path):
                other = FLOOR_MESHES[(i+1) % len(FLOOR_MESHES)]
                point = hit((2*i + .5, .5, .001))
                self.b.contact, self.b.contact_body = False, None
                self.b._on_contact([pair(path, reverse=True)], [point])
                self.assertFalse(self.b.contact)
                for header in (pair(other), pair(path, shape=other), pair(path, shape=path + "/trim")):
                    self.b.contact, self.b.contact_body = False, None
                    self.b._on_contact([header], [point])
                    self.assertTrue(self.b.contact)
                self.b.contact, self.b.contact_body = False, None
                self.b._on_contact([pair(path), pair(WALL, 1)], [point, point])
                self.assertEqual(self.b.contact_body, WALL)
                self.b._on_contact([pair(PERSON, reverse=True), pair(path, 1)], [point, point])
                self.assertEqual(self.b.contact_body, PERSON)

    def test_threshold_and_unverified_panel_never_inherit_floor_support(self):
        door = "/root/hospital/Geo_M_DoorFloor17/Geo_M_DoorFloor/Geo_M_DoorFloor"
        self.assertIsNone(FloorSupport.from_stage(None, None, door))
        for body in (door, FLOOR_MESHES[1], FLOOR + "0"):
            self.b.contact, self.b.contact_body = False, None
            self.b._on_contact([pair(body)], [hit()])
            self.assertEqual(self.b.contact_body, body)

    def test_mixed_points_and_pedestrian_priority_across_ticks(self):
        self.b._on_contact([pair(FLOOR, offset=1, count=2)],
                           [hit(), hit(), hit((.5, .5, .04))])
        self.assertEqual(self.b.contact_body, FLOOR)
        self.b._on_contact([pair(FLOOR), pair(PERSON, 1, reverse=True), pair(WALL, 2)],
                           [hit(), hit(nz=-.64), hit()])
        self.b._on_contact([pair(FLOOR)], [hit()])
        self.assertTrue(self.b.contact)
        self.assertEqual(self.b.contact_body, PERSON)

    def test_self_contact_and_vertical_normal_cutoff(self):
        self.b._on_contact([pair(BASE), pair(WALL, 1), pair(WALL, 2)], [hit(), hit(nz=.65), hit(nz=-1)])
        self.assertFalse(self.b.contact)
        self.b._on_contact([pair(WALL)], [hit(nz=-.649)])
        self.assertTrue(self.b.contact)

    def test_clearance_and_obstacle_term_are_independent(self):
        self.b._on_contact([pair(FLOOR)], [hit()])
        for gap, breach in ((.299, True), (.30, True), (.301, False)):
            parts, collision, *_ = reward_outcome(2., 1.99, gap, 0., self.b.contact, False, .1)
            self.assertEqual(collision, breach)
            self.assertEqual(parts["obstacle"], -20. if breach else -.2 * (1.2 - gap))
        self.assertTrue(IsaacEpisode._check_floor_seams)
        self.assertFalse(ArchivedEpisode._check_floor_seams)
