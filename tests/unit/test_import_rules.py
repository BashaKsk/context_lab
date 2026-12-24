import ast
from pathlib import Path

ROOT = Path(__file__).parents[2]


def imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""


def test_only_ui_code_touches_streamlit():
    engine = [path for path in (ROOT / "src").rglob("*.py") if ROOT / "src/ui" not in path.parents]
    assert engine
    for path in engine:
        bad = [name for name in imports(path) if name.startswith(("streamlit", "src.ui"))]
        assert not bad, f"{path.relative_to(ROOT)} imports {bad}"
