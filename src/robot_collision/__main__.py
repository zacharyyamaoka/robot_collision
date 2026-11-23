"""``python -m robot_collision <command>``: ``view`` opens the viewer (viewer.py); every other command
(``acm``, ``bench``, ``examples``) is cli.py's."""

import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "view":
        from .viewer import main as view_main

        return view_main(argv[1:]) or 0
    from .cli import main as cli_main

    return cli_main(argv) or 0


if __name__ == "__main__":
    raise SystemExit(main())
