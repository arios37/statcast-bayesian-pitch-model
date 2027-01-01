"""The notebooks need a download to run, so check their calls into src without running them."""

import ast
import importlib
import inspect
import json

import pytest

from src.export_posteriors import ROOT


@pytest.mark.parametrize("path", sorted((ROOT / "notebooks").glob("*.ipynb")), ids=lambda p: p.stem)
def test_calls_match_current_signatures(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    source = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
    tree = ast.parse(source)
    functions = {
        alias.name: getattr(importlib.import_module(node.module), alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module.startswith("src.")
        for alias in node.names
    }
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        fn = functions.get(getattr(call.func, "id", None))
        if fn is not None:
            inspect.signature(fn).bind(*call.args, **{k.arg: k.value for k in call.keywords})
