"""Module entrypoint for ``python -m autoshift_edge_diagnostics``."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
