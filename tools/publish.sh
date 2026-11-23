#!/usr/bin/env bash
# Publish robot_collision: a PUBLIC GitHub repo + the landing page on GitHub Pages.
# Zach's step (a first public push reaches other people); everything else is prepared.
# Before running: robot_msgs' AllowedCollisionMatrix is on robot_msgs main (public) but in no PyPI
# release yet, and the [viz] extra needs viser-3d-viewer, which has no remote; the core installs
# from git without either (pip install "robot-msgs @ git+https://github.com/zacharyyamaoka/robot_msgs").
set -euo pipefail
REPO=zacharyyamaoka/robot_collision
cd "$(dirname "$0")/.."
gh repo create "$REPO" --public --source . --remote origin --push \
  --description "Allowed Collision Matrix for any robot, robots, or robot + scene: fast, proved equal to brute force, viewed in viser."
gh api -X POST "repos/$REPO/pages" -f build_type=workflow >/dev/null 2>&1 || true
gh workflow run pages --repo "$REPO" >/dev/null 2>&1 || true
echo "repo:  https://github.com/$REPO"
echo "page:  https://zacharyyamaoka.github.io/robot_collision/ (live once the pages workflow finishes)"
