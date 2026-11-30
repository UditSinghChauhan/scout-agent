"""The package installs cleanly: prompts ship in the wheel, the console script exists, and an
installed Scout keeps its data in the working directory rather than in site-packages."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scout.config import REPO_ROOT, project_root

PROMPTS = sorted(p.name for p in (REPO_ROOT / "scout" / "prompts").glob("*.md"))


def test_project_root_is_the_checkout_next_to_pyproject(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (tmp_path / "scout").mkdir()
    assert project_root(tmp_path / "scout") == tmp_path


def test_project_root_is_the_cwd_for_an_installed_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site-packages" / "scout"
    site.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert project_root(site) == work


def test_this_checkout_is_its_own_project_root() -> None:
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_wheel_ships_prompts_and_the_scout_script(tmp_path: Path) -> None:
    pytest.importorskip("hatchling")
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(tmp_path)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    [wheel] = tmp_path.glob("scout_agent-*.whl")
    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
        entry_points = next(n for n in names if n.endswith(".dist-info/entry_points.txt"))
        scripts = zf.read(entry_points).decode()
    assert PROMPTS and {f"scout/prompts/{p}" for p in PROMPTS} <= names
    assert "scout/ui/streamlit_app.py" in names
    assert "scout = scout.__main__:app" in scripts
    assert not any(n.startswith(("tests/", "app/", "examples/", "data/")) for n in names)
