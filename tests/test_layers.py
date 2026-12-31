"""Which package may import which; the stages never import each other."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src"
MAY_IMPORT = {
    "post_common": {"post_common"},
    "asr_side": {"asr_side", "post_common"},
    "ondevice": {"post_common"},
    "llm_side": {"post_common"},
    "name_bench": {"name_bench", "asr_side", "post_common"},
}
WITHIN = {"asr_side/retrieve": {"asr_side.phonemes"}}


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return {m for m in out if m.split(".")[0] in MAY_IMPORT}


@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")), ids=str)
def test_imports_stay_in_their_layer(path: Path) -> None:
    package = path.relative_to(SRC).parts[0]
    found = _imports(path)
    assert {m.split(".")[0] for m in found} <= MAY_IMPORT[package]
    if package in ("asr_side", "ondevice"):
        name = path.relative_to(SRC).with_suffix("").as_posix()
        own = {m for m in found if m.split(".")[0] == package}
        assert own <= WITHIN.get(name, set())
