"""Allow running DjPython via ``python -m djpython``."""

from djpython.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
