"""Identify side-normal reports at verified seams and supported panel rims."""

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np


# Exact surveyed shapes only. Raised doorway thresholds are deliberately absent.
FLOOR = "/root/hospital/Geo_M1_Floor23/Geo_M1_Floor/Geo_M1_Floor"
FLOOR_MESHES = (
    FLOOR,
    "/root/hospital/Geo_M2_Floor6/Geo_M2_Floor/Geo_M2_Floor",
    "/root/hospital/Geo_M2_Floor7/Geo_M2_Floor/Geo_M2_Floor",
    "/root/hospital/Geo_M1_Floor15/Geo_M1_Floor/Geo_M1_Floor",
)
GROUND = "/root/hospital/GroundPlane/CollisionPlane"
SEAM_TOLERANCE = 0.010  # m, including the contact manifold's offset from the triangle
BOUNDARY_MARGIN = 0.020  # m, protect unsupported edges
MAX_FLOOR_OFFSET = 0.001  # m, measured floor skin above the continuous collision plane


def _distance_sq(x, y, segment):
    a, b, dx, dy = segment
    u = min(1., max(0., ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy)))
    return (x - a - u * dx) ** 2 + (y - b - u * dy) ** 2


@dataclass(frozen=True)
class FloorSupport:
    height: float
    seams: tuple
    boundary: tuple
    supported_boundary: bool = False

    @classmethod
    def from_mesh(cls, points, indices, *, plane_height=None):
        """Only upward, non-degenerate triangles on one plane can form a support patch."""
        xyz = np.asarray(points, dtype=float)
        faces = np.asarray(indices)
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all()
                or np.ptp(xyz[:, 2]) > 1e-6 or faces.ndim != 1 or not faces.size
                or faces.size % 3 or not np.issubdtype(faces.dtype, np.integer)
                or faces.min() < 0 or faces.max() >= len(xyz)):
            return None
        edges = Counter()
        for a, b, c in faces.reshape(-1, 3):
            if np.cross(xyz[b] - xyz[a], xyz[c] - xyz[a])[2] <= 0:
                return None
            edges.update(((a, b), (b, c), (c, a)))
        if max(edges.values()) > 1:
            return None
        seams, boundary = [], []
        for a, b in edges:
            internal = (b, a) in edges
            if internal and a > b:
                continue
            line = (*xyz[a, :2], *(xyz[b, :2] - xyz[a, :2]))
            (seams if internal else boundary).append(tuple(map(float, line)))
        if seams and boundary:
            height = float(xyz[0, 2])
            backed = plane_height is not None and 0 <= height - plane_height <= MAX_FLOOR_OFFSET + 1e-6
            return cls(height, tuple(seams), tuple(boundary), backed)
        return None

    @staticmethod
    def _ground_height(stage, cache):
        """Only an enabled, horizontal, static PhysX plane guarantees support beyond the rim."""
        from pxr import UsdPhysics

        ground = stage.GetPrimAtPath(GROUND)
        if (not ground or ground.GetTypeName() != "Plane" or ground.HasAPI(UsdPhysics.RigidBodyAPI)
                or not ground.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdPhysics.CollisionAPI(ground).GetCollisionEnabledAttr().Get()
                or ground.GetAttribute("axis").Get() != "Z"):
            return None
        transform = np.asarray(cache.GetLocalToWorldTransform(ground))
        normal = np.cross(transform[0, :3], transform[1, :3])
        if (np.isfinite(transform).all() and normal[2] > 0 and transform[2, 2] > 0
                and np.linalg.norm(normal[:2]) <= 1e-8 * normal[2]):
            return float(transform[3, 2])
        return None

    @classmethod
    def from_stage(cls, stage, cache, path=FLOOR):
        """Check one surveyed mesh in its own world coordinates before simulation."""
        if path not in FLOOR_MESHES:
            return None
        from pxr import UsdGeom, UsdPhysics

        prim = stage.GetPrimAtPath(path)
        if (not prim or not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.RigidBodyAPI)
                or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or prim.GetAttribute("physics:approximation").Get() != "none"):
            return None
        mesh = UsdGeom.Mesh(prim)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        points = mesh.GetPointsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if (not counts or any(n != 3 for n in counts) or not points or indices is None
                or len(indices) != 3 * len(counts)):
            return None
        transform = np.asarray(cache.GetLocalToWorldTransform(prim))
        world = np.asarray(points) @ transform[:3, :3] + transform[3, :3]
        return cls.from_mesh(world, indices, plane_height=cls._ground_height(stage, cache))

    def supports(self, position):
        x, y, z = (float(position[k]) for k in range(3))
        if not all(map(math.isfinite, (x, y, z))) or abs(z - self.height) > SEAM_TOLERANCE:
            return False
        rim_sq = min(_distance_sq(x, y, edge) for edge in self.boundary)
        if not self.supported_boundary and rim_sq <= BOUNDARY_MARGIN ** 2:
            return False
        return (rim_sq <= SEAM_TOLERANCE ** 2
                or any(_distance_sq(x, y, edge) <= SEAM_TOLERANCE ** 2 for edge in self.seams))
