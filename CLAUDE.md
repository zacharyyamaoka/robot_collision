# robot_collision — working notes for Claude Code

The Allowed Collision Matrix (ACM) for any robot, robots, or robot + scene. Zach's ask: daily note
2026-11-23 "Colllsiion viewer" (~/zach_brain/Sources/Daily Notes/Daily Note - Nov 23 2026.md).

- Runtime deps: numpy + robot_msgs + coal. trimesh (URDF meshes) and viser (viewer) are extras, imported lazily.
- The ACM is `robot_msgs.manipulation.AllowedCollisionMatrix`. Never define another ACM type here.
- `World` (world.py) is the input contract: bodies + ONE pure batched FK. Adapters (urdf.py) build Worlds; the core never parses files.
- `tests/test_acceptance.py` is the FROZEN ruler: fast == brute verdicts on every `EXAMPLES` world. Never edit it to make a method pass; change it only alone, as its own commit, when Zach changes the spec.
- `brute` is the reference and stays dumb. Every shortcut lives in fast.py and must be exact w.r.t. brute on the same samples (no heuristics that can flip a verdict).
- Verdict rules are MoveIt setup assistant's (source read 2026-11-23): Adjacent (geometry-less links bridged), Default (MoveIt default state), Always (> 95 % of samples, or all), Never (0), Checked.
- Host: when the arm is powered (`pgrep -af arm_hold`), prefix heavy commands `nice -n 10 taskset -c 2-5,16,17`, ≤2 heavy processes, write video/frames to /dev/shm first.
- Verify viewer changes with the headless-viser skill (real browser), not only unit tests.
- Angles shown to humans in degrees; data in radians, SI.
