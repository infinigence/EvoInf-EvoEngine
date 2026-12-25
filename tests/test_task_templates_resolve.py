"""Task templates name real files, so a copied template is runnable as written.

The bring-up template is the first thing a new target author copies. When the
model lanes moved under ``enginetailor/models/<family>/`` it kept naming the old
flat paths, so every copy pointed workers at files that do not exist.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from orchestrate.campaign.collect import parse_front_matter
from orchestrate.guard import _MODEL_MODULE_RE

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = sorted((ROOT / "tasks").glob("TEMPLATE*.md"))
BRINGUP = ROOT / "tasks" / "TEMPLATE.bringup.md"
PATH_RE = re.compile(r"\b((?:enginetailor|orchestrate|scripts|tests)/[A-Za-z0-9_./{}-]+\.(?:py|sh|md))")
MODULE_RE = re.compile(r"python -m ((?:enginetailor|orchestrate)(?:\.[A-Za-z0-9_{}]+)+)")
NEW = "{{FAM}}"


def _base_inventory() -> set[str]:
    lines = (ROOT / "base-manifest.paths").read_text().splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def _existing_references(text: str) -> tuple[set[str], set[str]]:
    paths = {p for p in PATH_RE.findall(text) if "{{" not in p}
    modules = {m for m in MODULE_RE.findall(text) if "{{" not in m}
    return paths, modules


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.name)
def test_new_task_defaults_to_hiker(template):
    assert parse_front_matter(template.read_text())["worker_executor"] == "hiker"


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.name)
def test_template_references_exist(template):
    paths, modules = _existing_references(template.read_text())
    if (ROOT / ".base-source.json").is_file():
        # base drops the target tooling that optimization templates name;
        # only the bring-up template must be complete there.
        paths &= _base_inventory()
    missing = sorted(p for p in paths if not (ROOT / p).exists())
    assert not missing, f"{template.name} names missing files: {missing}"
    missing = sorted(m for m in modules if importlib.util.find_spec(m) is None)
    assert not missing, f"{template.name} runs missing modules: {missing}"


def test_bringup_deliverables_follow_the_lane_layout():
    text = BRINGUP.read_text()
    created = {p for p in PATH_RE.findall(text) if NEW in p}
    assert created, "the bring-up template must name the files a new family creates"
    for path in created:
        assert path.startswith(f"enginetailor/models/{NEW}/"), path
    model = f"enginetailor/models/{NEW}/model.py".replace(NEW, "newfamily")
    assert _MODEL_MODULE_RE.match(model), "guard.py would reject the template's oracle path"
    for module in (m for m in MODULE_RE.findall(text) if NEW in m):
        assert module.startswith(f"enginetailor.models.{NEW}."), module


def test_bringup_references_ship_in_base():
    """A bring-up starts from base, so everything it points at must be in base."""
    paths, _ = _existing_references(BRINGUP.read_text())
    absent = sorted(paths - _base_inventory())
    assert not absent, f"TEMPLATE.bringup.md points at files outside base: {absent}"
