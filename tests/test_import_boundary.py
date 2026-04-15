from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "autoshift_edge_diagnostics"


def test_package_does_not_import_repo_external_modules():
    disallowed_prefixes = ("dv_src", "scripts")
    failures = []

    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                if name.startswith(disallowed_prefixes):
                    failures.append(f"{path}: {name}")

    assert failures == []
