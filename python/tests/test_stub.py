"""Checks that the type stubs and ``__all__`` match the built extension module.

The stubs ``ruopus/_ruopus/__init__.pyi`` and ``lowlevel.pyi`` are generated
by ``tools/build_python.py`` and ship only in the wheel it builds. Install
that wheel to run the stub check; with an editable or ``uv run`` install there
are no stubs and the check is skipped. ``mypy.stubtest`` imports the installed
package and compares every class, method, signature and attribute against the
stubs.
"""

import subprocess
import sys
from pathlib import Path

import pytest

import ruopus
import ruopus._ruopus as ext


def test_all_lists_every_public_name():
    public = {name for name in dir(ext) if not name.startswith("_")}
    assert sorted(public - set(ruopus.__all__)) == []
    assert sorted(set(ruopus.__all__) - set(dir(ruopus))) == []
    assert len(ruopus.__all__) == len(set(ruopus.__all__)), "duplicate names in __all__"


def test_stub_matches_runtime(tmp_path):
    pytest.importorskip("mypy")
    stub = Path(ruopus.__file__).parent / "_ruopus" / "__init__.pyi"
    if not stub.exists():
        pytest.skip("no stubs installed; install the wheel from tools/build_python.py")
    result = subprocess.run(
        [sys.executable, "-m", "mypy.stubtest", "ruopus"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr
