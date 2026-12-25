"""Behavior of the tracked-Markdown link gate: it survives a fixture tree and
reconciles the repository's own tree."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_markdown_links as links


def test_reports_the_line_of_a_broken_relative_link(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "present.md").write_text("a document\n", encoding="utf-8")
    (tmp_path / "docs" / "good.md").write_text("See [the doc](present.md).\n", encoding="utf-8")
    (tmp_path / "docs" / "bad.md").write_text("See [the doc](missing.md).\n", encoding="utf-8")

    assert links.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "docs/bad.md:1\tmissing.md" in out
    assert "docs/good.md" not in out


def test_repository_markdown_links_reconcile(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    assert links.main(["--include-main"]) == 0
    assert "all resolve" in capsys.readouterr().out


def test_directory_links_resolve_with_a_posix_inventory(tmp_path, capsys):
    model = tmp_path / "packages" / "model"
    model.mkdir(parents=True)
    (model / "README.md").write_text("# Model\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("See [the model](packages/model/).\n", encoding="utf-8")

    assert links.main(["--root", str(tmp_path)]) == 0
    assert "all resolve" in capsys.readouterr().out


def test_reports_the_line_of_a_broken_fragment(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("## Run a model\n", encoding="utf-8")
    (tmp_path / "docs" / "bad.md").write_text(
        "See [run](guide.md#run-a-model) and [missing](guide.md#run-a-model-1).\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines()[0] == "docs/bad.md:1\tguide.md#run-a-model-1"


def test_duplicate_headings_and_html_anchors(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        '# Notes\n<a class="section" id="setup"></a>\n<a id = "news"></a>\n# Notes\n\n'
        "[ok](#notes-1) [ok](#setup) [ok](#news) [bad](#notes-2)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines()[0] == "guide.md:6\t#notes-2"


def test_slugs_use_the_rendered_heading_text(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "# [Install](https://example.com) **now**\n\n[go](#install-now)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 0
    assert "all resolve" in capsys.readouterr().out


def test_angle_brackets_inside_code_spans_stay_in_the_slug(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "### Stage `<N+1>` ready\n\n[ok](#stage-n1-ready)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 0
    assert "all resolve" in capsys.readouterr().out


def test_leading_rule_without_a_closing_marker_keeps_headings(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "---\n\n# Install\n\n[ok](#install)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 0
    assert "all resolve" in capsys.readouterr().out


def test_indented_atx_lines_are_not_headings(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "# Real\n\n    # Code\n\n[ok](#real) [bad](#code)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines()[0] == "guide.md:5\t#code"


def test_longer_fence_contains_shorter_fences(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "````md\n```\n# Not a heading\n```\n````\n\n# Real\n\n"
        "[ok](#real) [bad](#not-a-heading)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines()[0] == "guide.md:9\t#not-a-heading"


def test_setext_headings_are_anchors(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "Install\n=======\n\nUsage\n-----\n\n[ok](#install) [ok](#usage) [bad](#missing)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "guide.md:7\t#missing"


def test_links_inside_fences_are_ignored(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "# Real\n\n```md\n[example](#not-a-real-section)\n```\n\n[ok](#real)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 0
    assert "all resolve" in capsys.readouterr().out


def test_code_fence_headings_are_not_anchors(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "# Real\n\n```\n# Fake\n```\n\n[ok](#real) [bad](#fake)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines()[0] == "guide.md:7\t#fake"


def test_inline_code_stays_in_the_heading_anchor(tmp_path, capsys):
    (tmp_path / "guide.md").write_text(
        "## Run the `base` path\n\n[run](#run-the-base-path)\n",
        encoding="utf-8",
    )

    assert links.main(["--root", str(tmp_path)]) == 0
    assert "all resolve" in capsys.readouterr().out


def test_main_links_are_checked_only_against_the_full_tree(tmp_path, capsys):
    guide = tmp_path / "docs/guide.md"
    guide.parent.mkdir()
    guide.write_text(f"[full guide]({links.PUBLIC_MAIN}full%20guide.md#intro)\n")
    args = ["--root", str(tmp_path)]
    assert links.main(args) == 0
    assert links.main([*args, "--include-main"]) == 1
    assert "docs/guide.md:1" in capsys.readouterr().out
    (tmp_path / "full guide.md").write_text("# Intro\n", encoding="utf-8")
    assert links.main([*args, "--include-main"]) == 0
