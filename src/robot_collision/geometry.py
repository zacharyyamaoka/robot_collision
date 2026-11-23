"""Geometry: robot_msgs shapes -> coal (hpp-fcl) collision objects, local bounding boxes, and the
one narrowphase call every method shares.

WHY coal: it is the narrowphase MoveIt (FCL), Pinocchio and mplib run, so "in collision" here is the
same predicate as there. A mesh becomes a BVH (``BVHModelOBBRSS``), as FCL does with URDF meshes;
primitives stay analytic.
"""

from __future__ import annotations

from dataclasses import dataclass

import coal
import numpy as np

from robot_msgs.shape import Mesh, SolidPrimitive

from .world import Body, Shape, World


def coal_geometry(geometry: SolidPrimitive | Mesh) -> coal.CollisionGeometry:
    """The coal object for one robot_msgs shape (ROS conventions: centred, cylinders along z)."""
    if isinstance(geometry, Mesh):
        vertices = np.asarray(geometry.vertices, float)
        triangles = np.asarray(geometry.triangles, np.int64)
        model = coal.BVHModelOBBRSS()
        # WHY sized beginModel + addVertices/addTriangles: coal 3.0.3's Python binding rejects the
        # bare beginModel() and numpy arrays in addSubModel (found by lane A, 2026-11-23).
        model.beginModel(len(triangles), len(vertices))
        model.addVertices(vertices)
        model.addTriangles(triangles)
        model.endModel()
        return model
    kind = int(geometry.type)
    d = np.asarray(geometry.dimensions, float)
    if kind == SolidPrimitive.BOX:
        return coal.Box(*d[:3])
    if kind == SolidPrimitive.SPHERE:
        return coal.Sphere(d[0])
    if kind == SolidPrimitive.CYLINDER:
        return coal.Cylinder(d[1], d[0])  # coal: (radius, length); ROS: dimensions = (height, radius)
    if kind == SolidPrimitive.CONE:
        return coal.Cone(d[1], d[0])
    return coal_geometry(geometry.to_mesh())


def local_corners(shape: Shape) -> np.ndarray:
    """The 8 corners of the shape's bounding box, in its BODY frame ``(8, 3)``."""
    low, high = (np.asarray(p.as_array(), float) for p in shape.geometry.bounding_box())
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                        for z in (low[2], high[2])])
    return corners @ shape.origin[:3, :3].T + shape.origin[:3, 3]


def body_corners(body: Body) -> np.ndarray:
    """Corners of every collision shape's box, body frame ``(8 * shapes, 3)``: their hull bounds
    the body, so the world-axis box of these points (at any pose) contains the body."""
    if not body.shapes:
        return np.zeros((0, 3))
    return np.concatenate([local_corners(s) for s in body.shapes])


def world_boxes(world: World, poses: np.ndarray) -> np.ndarray:
    """Axis-aligned world box of every body at every pose: ``(N, B, 2, 3)`` (min, max).
    Conservative: each box contains its body (corners of the local boxes, transformed). A body
    without collision geometry gets an empty box (min = +inf, max = -inf)."""
    n, b = poses.shape[:2]
    out = np.empty((n, b, 2, 3))
    out[:, :, 0] = np.inf
    out[:, :, 1] = -np.inf
    for k, body in enumerate(world.bodies):
        corners = body_corners(body)
        if not len(corners):
            continue
        pts = np.einsum("nij,cj->nci", poses[:, k, :3, :3], corners) + poses[:, k, None, :3, 3]
        out[:, k, 0] = pts.min(axis=1)
        out[:, k, 1] = pts.max(axis=1)
    return out


@dataclass
class Narrowphase:
    """coal objects for every body's shapes, built once; `collide` asks one body pair at one pose.

    `margin` (m) is coal's ``security_margin``: a pair closer than it counts as touching. 0 is
    MoveIt's predicate. One instance is not thread-safe (it reuses request/result objects).
    """

    world: World
    margin: float = 0.0

    def __post_init__(self) -> None:
        self.geoms = [[(coal_geometry(s.geometry), s.origin) for s in body.shapes] for body in self.world.bodies]
        self.request = coal.CollisionRequest()
        self.request.security_margin = float(self.margin)
        self.request.num_max_contacts = 1
        self.result = coal.CollisionResult()
        self.calls = 0  # shape-pair narrowphase calls made, the cost every method is measured by

    def collide(self, i: int, j: int, pose_i: np.ndarray, pose_j: np.ndarray) -> bool:
        """True when any collision shape of body `i` at `pose_i` touches any of body `j` at `pose_j`."""
        for geom_a, origin_a in self.geoms[i]:
            ta = pose_i @ origin_a
            tf_a = coal.Transform3s(ta[:3, :3], ta[:3, 3])
            for geom_b, origin_b in self.geoms[j]:
                tb = pose_j @ origin_b
                self.result.clear()
                self.calls += 1
                if coal.collide(geom_a, tf_a, geom_b, coal.Transform3s(tb[:3, :3], tb[:3, 3]),
                                self.request, self.result):
                    return True
        return False
