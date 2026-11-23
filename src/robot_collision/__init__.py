"""robot_collision — the Allowed Collision Matrix for any robot, several robots, or robots + scene.

    from robot_collision import analyze
    from robot_collision.urdf import world_from_urdf

    world = world_from_urdf("ur5e.urdf")          # or World(bodies=..., fk=my_pure_fk, ...)
    result = analyze(world)                       # every body pair: Adjacent/Default/Always/Never/Checked
    acm = result.acm()                            # robot_msgs.manipulation.AllowedCollisionMatrix

See README.md; the method contract is `analysis.py`'s docstring.
"""

from .analysis import (
    DEFAULT_ALWAYS_FRACTION,
    DEFAULT_SAMPLES,
    VERDICTS,
    CollisionAnalysis,
    analyze,
    brute,
    classify,
)
from .world import Body, Shape, World, combine, moveit_default, static_world

__all__ = [
    "DEFAULT_ALWAYS_FRACTION",
    "DEFAULT_SAMPLES",
    "VERDICTS",
    "Body",
    "CollisionAnalysis",
    "Shape",
    "World",
    "analyze",
    "brute",
    "classify",
    "combine",
    "moveit_default",
    "static_world",
]
__version__ = "0.1.0"
