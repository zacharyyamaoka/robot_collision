"""URDF adapter: a robot description in, a `World` out (bodies + one pure batched FK).

    from robot_collision.urdf import world_from_urdf, world_from_description

    world = world_from_urdf("ur5e.urdf")                       # a path, or the XML text
    left = world_from_urdf("ur5e.urdf", prefix="left_", base=mount)  # a second copy in a cell
    world = world_from_description(robot_description)          # anything with to_urdf_string()

- **Bodies**: one per link that has ``<collision>`` geometry, in URDF document order (MoveIt pairs
  only links with collision geometry). box / sphere / cylinder become robot_msgs `SolidPrimitive`s,
  a ``<mesh>`` a robot_msgs `Mesh` read with trimesh (imported lazily, cached per file and scale).
  ``<visual>`` geometry becomes the body's `visuals`, with the URDF material colour; a visual that
  cannot be read (a ``.dae`` needs pycollada) is drawn with the link's collision shapes instead, and
  ``world.meta["visual_fallback"]`` says which and why. A collision mesh that cannot be read is an
  error: dropping it would silently change the ACM.
- **FK** is read straight from the joint tree: revolute, continuous (sampled in [-pi, pi], as MoveIt's
  ``setToRandomPositions``), prismatic and fixed joints, and ``<mimic>`` joints driven from their
  master (not in `World.joint_names`). Batched ``(N, dof) -> (N, B, 4, 4)``; a link no joint moves is
  computed once and broadcast, so its pose is bitwise the same in every sample. Floating and planar
  joints are held at their origin (they move a whole subtree rigidly, which no self-collision
  verdict depends on) and ``world.meta["notes"]`` says so.
- **Adjacent** is MoveIt setup assistant's rule (``computeConnectionGraph``): the link graph has an
  edge per joint (fixed joints too); every link WITHOUT collision geometry connects all its
  neighbours to each other, repeated until nothing changes; two links are Adjacent when both have
  geometry and share an edge.
- `default_q` is left to `World` (MoveIt's 0, or the middle of the limits when 0 is outside).

WHY no URDF library (urdfpy, yourdfpy, Pinocchio): the runtime deps are numpy + robot_msgs + coal,
and a joint tree is a page of `xml.etree` (ported from robot_reach.urdf, robot_* leaves never import
each other). xacro must be expanded first.

Importing this module also registers the URDF example worlds in `examples.EXAMPLES` (``ur5``,
``panda``, ``ur_cell``), from the fixtures vendored under ``fixtures/`` (see VENDORED.txt there), and
the closed-chain ones of `robot_collision.loops` (``four_bar``, and ``bam_fb`` when bam_ws is here).
"""

from __future__ import annotations

import functools
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_msgs.shape import Mesh, SolidPrimitive

from . import examples
from .world import Body, Shape, World, combine, static_world

MOVABLE = ("revolute", "continuous", "prismatic")
FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLE_ROBOT_DATA = FIXTURES / "example-robot-data"
UR5_URDF = EXAMPLE_ROBOT_DATA / "robots/ur_description/urdf/ur5_robot.urdf"
UR5_SRDF = EXAMPLE_ROBOT_DATA / "robots/ur_description/srdf/ur5.srdf"
PANDA_URDF = EXAMPLE_ROBOT_DATA / "robots/panda_description/urdf/panda.urdf"
PANDA_SRDF = EXAMPLE_ROBOT_DATA / "robots/panda_description/srdf/panda.srdf"


# ── parsing ───────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, eq=False)
class UrdfJoint:
    name: str
    kind: str  # revolute | continuous | prismatic | fixed | floating | planar
    parent: str
    child: str
    origin: np.ndarray  # (4, 4) parent link -> joint frame at zero
    axis: np.ndarray  # (3,) unit, joint frame
    lower: float
    upper: float
    mimic: tuple[str, float, float] | None = None  # (master joint, multiplier, offset)

    @property
    def movable(self) -> bool:
        return self.kind in MOVABLE


@dataclass(frozen=True, eq=False)
class UrdfGeometry:
    """One ``<visual>`` or ``<collision>`` of a link."""

    link: str
    role: str  # "visual" | "collision"
    origin: np.ndarray  # (4, 4) link frame -> geometry frame
    kind: str  # "mesh" | "box" | "cylinder" | "sphere"
    filename: str | None = None
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    size: tuple[float, ...] = ()  # box (x, y, z); cylinder (radius, length); sphere (radius,)
    rgba: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, eq=False)
class UrdfModel:
    name: str
    links: tuple[str, ...]
    joints: tuple[UrdfJoint, ...]
    geometries: tuple[UrdfGeometry, ...]


def _floats(text: str | None, n: int, default: float = 0.0) -> np.ndarray:
    if text is None:
        return np.full(n, default)
    values = [float(v) for v in text.split()]
    if len(values) != n:
        raise ValueError(f"expected {n} numbers, got {text!r}")
    return np.array(values)


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF rpy: fixed-axis roll about X, then pitch about Y, then yaw about Z = Rz Ry Rx."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _origin(element: ET.Element) -> np.ndarray:
    m = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        m[:3, :3] = rpy_matrix(*_floats(origin.get("rpy"), 3))
        m[:3, 3] = _floats(origin.get("xyz"), 3)
    return m


def _joint(element: ET.Element) -> UrdfJoint:
    name, kind = element.get("name"), element.get("type")
    parent, child = element.find("parent"), element.find("child")
    if name is None or kind is None or parent is None or child is None:
        raise ValueError(f"joint {name!r}: needs a name, a type, a <parent> and a <child>")
    axis_element = element.find("axis")
    axis = np.array([1.0, 0.0, 0.0]) if axis_element is None else _floats(axis_element.get("xyz"), 3)
    norm = float(np.linalg.norm(axis))
    if kind in MOVABLE and norm < 1e-12:
        raise ValueError(f"joint {name!r}: zero-length axis")
    axis = axis / norm if norm > 0 else axis  # URDF does not require a unit axis
    if kind == "continuous":
        # WHY +-pi: MoveIt samples a continuous joint in [-pi, pi]; one turn holds every posture once
        lower, upper = -np.pi, np.pi
    elif kind in ("revolute", "prismatic"):
        limit = element.find("limit")
        # the URDF spec's defaults: a missing lower/upper is 0, said truthfully rather than guessed
        lower = float(limit.get("lower", 0.0)) if limit is not None else 0.0
        upper = float(limit.get("upper", 0.0)) if limit is not None else 0.0
    else:
        lower = upper = 0.0
    mimic_element = element.find("mimic")
    mimic = None
    if mimic_element is not None:
        mimic = (mimic_element.get("joint"), float(mimic_element.get("multiplier", 1.0)),
                 float(mimic_element.get("offset", 0.0)))
    return UrdfJoint(name, kind, parent.get("link"), child.get("link"), _origin(element), axis, lower, upper, mimic)


def _rgba(text: str) -> tuple[float, float, float, float]:
    values = [float(v) for v in text.split()]
    if len(values) == 3:
        values.append(1.0)
    if len(values) != 4:
        raise ValueError(f"rgba needs 4 numbers, got {text!r}")
    return tuple(values)


def _geometries(root: ET.Element) -> tuple[UrdfGeometry, ...]:
    named: dict[str, tuple] = {}
    for material in root.iter("material"):  # top-level and inline named materials alike
        color = material.find("color")
        if material.get("name") and color is not None and color.get("rgba"):
            named.setdefault(material.get("name"), _rgba(color.get("rgba")))
    out = []
    for link in root.findall("link"):
        for role in ("visual", "collision"):
            for element in link.findall(role):
                geometry = element.find("geometry")
                if geometry is None or len(geometry) == 0:
                    continue
                g = geometry[0]
                rgba = None
                material = element.find("material")
                if material is not None:
                    color = material.find("color")
                    rgba = _rgba(color.get("rgba")) if color is not None and color.get("rgba") \
                        else named.get(material.get("name"))
                common = {"link": link.get("name"), "role": role, "origin": _origin(element), "rgba": rgba}
                if g.tag == "mesh":
                    scale = tuple(_floats(g.get("scale"), 3, 1.0)) if g.get("scale") else (1.0, 1.0, 1.0)
                    out.append(UrdfGeometry(kind="mesh", filename=g.get("filename"), scale=scale, **common))
                elif g.tag == "box":
                    out.append(UrdfGeometry(kind="box", size=tuple(_floats(g.get("size"), 3)), **common))
                elif g.tag == "cylinder":
                    size = (float(g.get("radius", 0.0)), float(g.get("length", 0.0)))
                    out.append(UrdfGeometry(kind="cylinder", size=size, **common))
                elif g.tag == "sphere":
                    out.append(UrdfGeometry(kind="sphere", size=(float(g.get("radius", 0.0)),), **common))
                else:
                    raise ValueError(f"link {link.get('name')!r}: unknown {role} geometry <{g.tag}>")
    return tuple(out)


def parse_urdf(xml: str) -> UrdfModel:
    """URDF XML text -> `UrdfModel` (links, joints, geometry)."""
    root = ET.fromstring(xml)
    if root.tag != "robot":
        raise ValueError(f"not a URDF: root element <{root.tag}>, expected <robot> (expand xacro first)")
    joints = tuple(_joint(element) for element in root.findall("joint"))
    links = [element.get("name") for element in root.findall("link")]
    for joint in joints:  # tolerate a link only a joint names
        for link in (joint.parent, joint.child):
            if link not in links:
                links.append(link)
    return UrdfModel(root.get("name", "robot"), tuple(links), joints, _geometries(root))


def _read(source) -> tuple[UrdfModel, Path | None]:
    """A path, URDF XML text, or anything with ``to_urdf_string()`` -> (model, file or None)."""
    if hasattr(source, "to_urdf_string"):
        return parse_urdf(source.to_urdf_string()), None
    if isinstance(source, Path) or not str(source).lstrip().startswith("<"):
        path = Path(source).expanduser().resolve()
        return parse_urdf(path.read_text()), path
    return parse_urdf(str(source)), None


# ── geometry ──────────────────────────────────────────────────────────────────────────────────


def resolve_mesh(filename: str, base_dir: Path | None, package_dirs: Sequence = ()) -> Path | None:
    """A URDF mesh reference -> an existing file, or None.

    ``package://pkg/rest`` is looked for as ``<root>/pkg/rest`` and, when a root is itself named
    ``pkg``, ``<root>/rest``, for every root in `package_dirs`, then the URDF's folder and each of
    its ancestors (what a ROS-less loader can know of the package tree)."""
    if filename.startswith("file://"):
        path = Path(filename[len("file://"):])
        return path if path.exists() else None
    if filename.startswith("package://"):
        package, _, rest = filename[len("package://"):].partition("/")
        roots = [Path(d).expanduser() for d in package_dirs]
        if base_dir is not None:
            roots += [base_dir, *base_dir.parents]
        for root in roots:
            for candidate in (root / package / rest, root / rest if root.name == package else None):
                if candidate is not None and candidate.exists():
                    return candidate
        return None
    path = Path(filename)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path if path.exists() else None


@functools.lru_cache(maxsize=512)
def _load_mesh(path: str, scale: tuple[float, float, float], mtime_ns: int) -> Mesh:
    """A mesh file as a robot_msgs `Mesh`, scaled; cached per (file, scale, mtime). Raises with the
    reason (a ``.dae`` without pycollada, an unreadable file)."""
    import trimesh  # the urdf extra: only mesh files need it

    loaded = trimesh.load(path, force="mesh")
    vertices = np.asarray(loaded.vertices, float) * np.asarray(scale, float)
    faces = np.asarray(loaded.faces, np.int64)
    if not len(faces):
        raise ValueError(f"{path}: no triangles")
    return Mesh(vertices=vertices, triangles=faces)


def _shape(geometry: UrdfGeometry, base_dir: Path | None, package_dirs) -> Shape:
    if geometry.kind == "mesh":
        path = resolve_mesh(geometry.filename or "", base_dir, package_dirs)
        if path is None:
            raise FileNotFoundError(f"{geometry.filename} not found (package_dirs={list(package_dirs)})")
        solid = _load_mesh(str(path), tuple(float(s) for s in geometry.scale), path.stat().st_mtime_ns)
    elif geometry.kind == "box":
        solid = SolidPrimitive.box(*geometry.size)
    elif geometry.kind == "cylinder":
        radius, length = geometry.size
        solid = SolidPrimitive.cylinder(length, radius)  # ROS dimensions: (height, radius)
    else:
        solid = SolidPrimitive.sphere(geometry.size[0])
    return Shape(solid, geometry.origin, geometry.rgba)


# ── kinematics ────────────────────────────────────────────────────────────────────────────────


def _rotations(axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Rodrigues, batched over theta: (N,) -> (N, 3, 3)."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    s, c = np.sin(theta)[:, None, None], np.cos(theta)[:, None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


@dataclass(frozen=True)
class _Step:
    """One joint of the tree, in parent-before-child order."""

    parent: int
    child: int
    origin: np.ndarray
    kind: str  # "fixed" | "revolute" | "prismatic" (continuous is revolute here)
    axis: np.ndarray
    dof: int  # which q column drives it (-1: fixed)
    multiplier: float
    offset: float
    moving: bool  # False: the child's pose does not depend on q


class _Kinematics:
    """The joint tree compiled for batched FK of a chosen set of links."""

    def __init__(self, model: UrdfModel):
        by_child: dict[str, UrdfJoint] = {}
        children: dict[str, list[UrdfJoint]] = {}
        for joint in model.joints:
            if joint.child in by_child:
                raise ValueError(f"{model.name}: link {joint.child!r} has two parent joints; a URDF is a tree")
            by_child[joint.child] = joint
            children.setdefault(joint.parent, []).append(joint)
        roots = [link for link in model.links if link not in by_child]
        if len(roots) != 1:
            raise ValueError(f"{model.name}: expected exactly one root link, found {roots}")
        self.root = roots[0]
        self.notes: list[str] = []

        joints = {j.name: j for j in model.joints}
        actuated = [j for j in model.joints if j.movable and j.mimic is None]
        index = {j.name: k for k, j in enumerate(actuated)}

        def drive(joint: UrdfJoint, depth: int = 0) -> tuple[int, float, float]:
            if joint.name in index:
                return index[joint.name], 1.0, 0.0
            master = joints.get(joint.mimic[0]) if joint.mimic else None
            if master is None or not master.movable:
                raise ValueError(f"{model.name}: mimic joint {joint.name!r} follows {joint.mimic and joint.mimic[0]!r}, "
                                 "which is not a movable joint")
            if depth > len(joints):
                raise ValueError(f"{model.name}: mimic joints form a cycle at {joint.name!r}")
            k, multiplier, offset = drive(master, depth + 1)
            return k, joint.mimic[1] * multiplier, joint.mimic[1] * offset + joint.mimic[2]

        self.links = list(model.links)
        link_index = {link: k for k, link in enumerate(self.links)}
        moving = {self.root: False}
        steps, queue = [], [self.root]
        while queue:  # breadth first: every parent before its children
            link = queue.pop(0)
            for joint in children.get(link, []):
                if joint.kind in ("floating", "planar"):
                    self.notes.append(f"{joint.kind} joint {joint.name!r} held at its origin")
                if joint.movable:
                    k, multiplier, offset = drive(joint)
                    kind = "prismatic" if joint.kind == "prismatic" else "revolute"
                else:
                    k, multiplier, offset, kind = -1, 0.0, 0.0, "fixed"
                moving[joint.child] = moving[link] or joint.movable
                steps.append(_Step(link_index[link], link_index[joint.child], joint.origin, kind, joint.axis,
                                   k, multiplier, offset, moving[joint.child]))
                queue.append(joint.child)
        if len(steps) != len(model.joints):
            raise ValueError(f"{model.name}: joints that do not hang from the root {self.root!r}")
        self.steps = tuple(steps)
        self.actuated = tuple(actuated)

    def poser(self, links: Sequence[str], base: np.ndarray):
        """``fk(q) -> (N, len(links), 4, 4)``: the pure batched FK of `links`, placed by `base`."""
        wanted = [self.links.index(link) for link in links]
        # only the steps on the way to a wanted link are needed (tool0, ee frames are skipped)
        parent_of = {s.child: s for s in self.steps}
        needed: set[int] = set()
        for k in wanted:
            while k in parent_of and k not in needed:
                needed.add(k)
                k = parent_of[k].parent
        steps = [s for s in self.steps if s.child in needed]
        # constant links (no movable joint above them) are computed once, here
        constant = {self.links.index(self.root): np.array(base, float)}
        for s in steps:
            if not s.moving:
                constant[s.child] = constant[s.parent] @ s.origin
        moving_steps = [s for s in steps if s.moving]
        root = self.links.index(self.root)

        def fk(q: np.ndarray) -> np.ndarray:
            q = np.asarray(q, float)
            n = q.shape[0]
            frames: dict[int, np.ndarray] = {}
            for s in moving_steps:
                parent = frames[s.parent] if s.parent in frames else constant[s.parent]
                frame = parent @ s.origin  # a fresh array when the parent moves
                if frame.ndim == 2:
                    frame = np.broadcast_to(frame, (n, 4, 4)).copy()
                if s.kind != "fixed":
                    theta = s.multiplier * q[:, s.dof] + s.offset
                    if s.kind == "prismatic":
                        frame[:, :3, 3] += (frame[:, :3, :3] @ s.axis) * theta[:, None]
                    else:
                        frame[:, :3, :3] = frame[:, :3, :3] @ _rotations(s.axis, theta)
                frames[s.child] = frame
            out = np.empty((n, len(wanted), 4, 4))
            for column, k in enumerate(wanted):
                out[:, column] = frames[k] if k in frames else constant.get(k, constant[root])
            return out

        return fk


def moveit_adjacent(links: Iterable[str], edges: Iterable[tuple[str, str]], has_geometry: set[str]) -> frozenset:
    """MoveIt setup assistant's Adjacent pairs (``computeConnectionGraph`` + ``disableAdjacentLinks``):
    one edge per joint; each link without geometry connects all its neighbours to each other, until
    nothing changes; pairs of linked links that both have geometry are Adjacent."""
    graph: dict[str, set[str]] = {link: set() for link in links}
    for a, b in edges:
        graph[a].add(b)
        graph[b].add(a)
    changed = True
    while changed:
        changed = False
        for link, neighbours in graph.items():
            if link in has_geometry:
                continue
            around = sorted(neighbours)
            for x, a in enumerate(around):
                for b in around[x + 1:]:
                    if b not in graph[a]:
                        graph[a].add(b)
                        graph[b].add(a)
                        changed = True
    return frozenset((a, b) if a <= b else (b, a) for a, neighbours in graph.items() for b in neighbours
                     if a != b and a in has_geometry and b in has_geometry)


# ── front doors ───────────────────────────────────────────────────────────────────────────────


def world_from_urdf(source, *, package_dirs: Sequence = (), name: str | None = None, prefix: str = "",
                    group: str | None = None, base=None, visuals: bool = True) -> World:
    """A `World` from a URDF path or XML text (module docstring for what is read and how).

    - `package_dirs`: roots to resolve ``package://`` against (before the URDF's own ancestors).
    - `name`: the world's name (default ``prefix + robot name``); `prefix` renames every link and
      joint (two copies of one arm in a cell); `group`: every body's group (default: the name).
    - `base`: 4x4 world pose of the root link (default identity).
    - `visuals`: read ``<visual>`` geometry for the viewer (False skips those files entirely)."""
    model, path = _read(source)
    base_dir = None if path is None else path.parent
    package_dirs = tuple(package_dirs)
    kinematics = _Kinematics(model)
    name = name if name is not None else prefix + model.name
    group = group if group is not None else name

    collision: dict[str, list[Shape]] = {}
    for geometry in model.geometries:
        if geometry.role == "collision":
            collision.setdefault(geometry.link, []).append(_shape(geometry, base_dir, package_dirs))
    visual: dict[str, list[Shape]] = {}
    fallback: dict[str, str] = {}
    if visuals:
        for geometry in model.geometries:
            if geometry.role != "visual" or geometry.link in fallback:
                continue
            try:
                visual.setdefault(geometry.link, []).append(_shape(geometry, base_dir, package_dirs))
            except Exception as exc:  # report, never hide: meta names each fallback and its reason
                fallback[geometry.link] = f"{type(exc).__name__}: {exc}"
                # WHY the collision shapes in the visual's colour: the link is still drawn, truthfully
                visual[geometry.link] = [Shape(s.geometry, s.origin, geometry.rgba)
                                         for s in collision.get(geometry.link, [])]

    linked = [link for link in model.links if link in collision]
    bodies = tuple(Body(prefix + link, group, tuple(collision[link]), tuple(visual.get(link, ())))
                   for link in linked)
    base = np.eye(4) if base is None else np.asarray(base, float).reshape(4, 4)
    fk = kinematics.poser(linked, base)
    adjacent = moveit_adjacent(model.links, ((j.parent, j.child) for j in model.joints), set(collision))
    meta = {
        "source": str(path) if path is not None else "<urdf text>",
        "robot": model.name,
        "prefix": prefix,
        "links_without_collision": [link for link in model.links if link not in collision],
        "mimic_joints": [prefix + j.name for j in model.joints if j.movable and j.mimic is not None],
        "visual_fallback": fallback,
        "notes": kinematics.notes,
    }
    return World(
        bodies=bodies,
        joint_names=tuple(prefix + j.name for j in kinematics.actuated),
        lower=np.array([j.lower for j in kinematics.actuated], float),
        upper=np.array([j.upper for j in kinematics.actuated], float),
        fk=fk,
        adjacent=frozenset((prefix + a, prefix + b) for a, b in adjacent),
        name=name,
        meta=meta,
    )


def world_from_description(desc, **kw) -> World:
    """`world_from_urdf` for anything with ``to_urdf_string()``: a bam ``RobotDescription`` or a
    bam_robot_descriptions ``SceneDocument``.

    WHY duck-typed: bam_robot_descriptions is a sibling package and is never imported here. Its
    meshes resolve through `package_dirs` (an in-memory URDF has no folder of its own)."""
    # WHY build() first: bam_robot_descriptions' parameter dataclasses (BamFbArmCad, ...) are
    # recipes; .build() returns the URDF-mirror value that has to_urdf_string() (found 2026-11-23
    # passing BamFbArmCad() in, the "pass my robot description in" case Zach asked for).
    if not hasattr(desc, "to_urdf_string") and callable(getattr(desc, "build", None)):
        desc = desc.build()
    if not hasattr(desc, "to_urdf_string"):
        raise TypeError(f"{type(desc).__name__} has neither to_urdf_string() nor build()")
    return world_from_urdf(desc.to_urdf_string(), **kw)


# ── example worlds (registered in examples.EXAMPLES when the fixtures are present) ────────────


def _pose(x=0.0, y=0.0, z=0.0, yaw_deg=0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rpy_matrix(0.0, 0.0, np.radians(yaw_deg))
    m[:3, 3] = (x, y, z)
    return m


def _box_body(name: str, size, at=(0.0, 0.0, 0.0), rgba=(0.45, 0.47, 0.5, 1.0)) -> tuple[Body, np.ndarray]:
    return Body(name, "scene", (Shape(SolidPrimitive.box(*size), rgba=rgba),)), _pose(*at)


def _bin_body(name: str, outer=(0.40, 0.30, 0.25), wall=0.01, at=(0.0, 0.0, 0.0)) -> tuple[Body, np.ndarray]:
    """An open-top bin: a floor plate and four walls (five boxes, one body), its frame at the
    centre of its footprint on the ground."""
    x, y, z = outer
    rgba = (0.2, 0.45, 0.75, 1.0)
    plates = [
        ((x, y, wall), (0.0, 0.0, wall / 2)),
        ((wall, y, z), (-(x - wall) / 2, 0.0, z / 2)),
        ((wall, y, z), ((x - wall) / 2, 0.0, z / 2)),
        ((x - 2 * wall, wall, z), (0.0, -(y - wall) / 2, z / 2)),
        ((x - 2 * wall, wall, z), (0.0, (y - wall) / 2, z / 2)),
    ]
    shapes = tuple(Shape(SolidPrimitive.box(*size), _pose(*offset), rgba) for size, offset in plates)
    return Body(name, "scene", shapes), _pose(*at)


# The cell's layout, metres. WHY each number:
# - the arms stand on 0.70 m pedestals either side of a 0.55 m wide conveyor whose belt top (0.60 m)
#   is below their bases, so both reach the belt and the bin beside them, and their reaches meet
#   over the belt (the cross-robot pairs a cell ACM exists for);
# - at q = 0 a UR5 lies stretched out along its base's +x axis at shoulder height (0.82 m to the
#   ee box, measured from this URDF), so each base is turned (+-90 deg) to point that pose along the
#   conveyor, the two in opposite directions, clear of the belt, the bins and each other: MoveIt
#   calls a pair touching at the default pose "Default" and never checks it again, so a cell whose
#   default pose overlaps hides real collisions. Only base_link touches its pedestal there;
# - each bin stands on the floor beside its arm's pedestal, opposite the stretched-out side.
CELL_PEDESTAL = 0.70
CELL_ARM_X = 0.55
CELL_BELT_TOP = 0.60


def ur_cell(urdf: Path = UR5_URDF, *, visuals: bool = True) -> World:
    """Two UR5s facing each other across a conveyor, a bin beside each, pedestals, a floor: the
    multi-robot + scene case (``World.prefixed``/``placed`` via `world_from_urdf`, `combine`,
    `static_world`)."""
    h = CELL_PEDESTAL
    left = world_from_urdf(urdf, prefix="left_", base=_pose(-CELL_ARM_X, 0.0, h, yaw_deg=90.0),
                           group="left_ur5", visuals=visuals)
    right = world_from_urdf(urdf, prefix="right_", base=_pose(CELL_ARM_X, 0.0, h, yaw_deg=-90.0),
                            group="right_ur5", visuals=visuals)
    grey = (0.3, 0.3, 0.32, 1.0)
    scene = static_world([
        _box_body("floor", (4.0, 4.0, 0.02), (0.0, 0.0, -0.01), rgba=(0.75, 0.75, 0.72, 1.0)),
        _box_body("left_pedestal", (0.24, 0.24, h), (-CELL_ARM_X, 0.0, h / 2), rgba=grey),
        _box_body("right_pedestal", (0.24, 0.24, h), (CELL_ARM_X, 0.0, h / 2), rgba=grey),
        _box_body("conveyor", (0.55, 2.4, CELL_BELT_TOP), (0.0, 0.0, CELL_BELT_TOP / 2), rgba=(0.15, 0.15, 0.15, 1.0)),
        _bin_body("left_bin", at=(-CELL_ARM_X - 0.10, -0.45, 0.0)),
        _bin_body("right_bin", at=(CELL_ARM_X + 0.10, 0.45, 0.0)),
    ], name="cell_scene")
    return combine(left, right, scene, name="ur_cell")


if UR5_URDF.exists():

    @examples.register("ur5")
    def example_ur5() -> World:
        """A UR5 alone (example-robot-data): self-collision of a 6-DOF arm with mesh links."""
        return world_from_urdf(UR5_URDF, name="ur5")

    @examples.register("ur_cell")
    def example_ur_cell() -> World:
        """Two UR5s across a conveyor with two bins, pedestals and a floor: the most pairs."""
        return ur_cell()


if PANDA_URDF.exists():

    @examples.register("panda")
    def example_panda() -> World:
        """A Franka Panda with its hand (example-robot-data): mesh links, box fingers, a mimic joint."""
        return world_from_urdf(PANDA_URDF, name="panda")


# WHY imported last: the closed-chain worlds (robot_collision.loops) are URDF worlds too, and every caller that
# registers the URDF examples imports this module (the frozen ruler, the CLI, the viewer); loops imports from here.
from . import loops  # noqa: E402,F401
