#!/usr/bin/env python3
"""Check that changes to Python files since a git revision touch docstrings only.

For every changed ``.py`` file (``git diff --name-only <rev>``), the syntax tree of the file at ``<rev>`` and of the
working copy are compared with every docstring removed (the first string-literal statement of the module and of each
class and function). Any other difference (code, comments are ignored by the parser anyway) is reported.

Usage:
    pixi run python tools/check_docstring_only.py [REV]   # REV defaults to HEAD; exit 1 on a non-docstring change
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _strip(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def _dump(src: str) -> str:
    return ast.dump(_strip(ast.parse(src)), include_attributes=False)


def main(argv=None) -> int:
    rev = (argv or sys.argv[1:] or ["HEAD"])[0]
    names = subprocess.run(["git", "diff", "--name-only", rev, "--", "*.py"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    bad = []
    for name in names:
        path = ROOT / name
        if not path.is_file():
            bad.append(f"{name}: deleted")
            continue
        old = subprocess.run(["git", "show", f"{rev}:{name}"], cwd=ROOT, capture_output=True, text=True)
        if old.returncode != 0:
            bad.append(f"{name}: new file")
            continue
        if _dump(old.stdout) != _dump(path.read_text(encoding="utf-8")):
            bad.append(f"{name}: code changed (not only docstrings)")
    for b in bad:
        print(b)
    print(f"{len(names)} changed file(s); {'docstrings only' if not bad else str(len(bad)) + ' with other changes'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
