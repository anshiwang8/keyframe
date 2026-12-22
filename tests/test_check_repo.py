"""scripts/check_repo.py: Markdown links, anchors and the tracked-file policy."""

from scripts.check_repo import anchors, file_problems, link_problems, slug


def write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return sorted(files)


def test_github_heading_slugs_and_duplicates():
    assert slug("Stage 8: when is a keyframe needed?") == "stage-8-when-is-a-keyframe-needed"
    assert slug("[Back](x.md) to `the` README") == "back-to-the-readme"
    text = "# Reproduce\n## Reproduce\n```\n# not a heading\n```\n<a id='custom'></a>\n"
    assert anchors(text) == {"reproduce", "reproduce-1", "custom"}


def test_links_files_folders_and_anchors(tmp_path):
    files = write(
        tmp_path,
        {
            "README.md": (
                "[ok](docs/a.md#results) [dir](docs/) [img](docs/fig.png) [web](https://x.y)\n"
                "[self](#top) `[code](nowhere.md)`\n# Top\n"
                "```\n[fenced](nowhere.md)\n```\n"
            ),
            "docs/a.md": "## Results\n[up](../README.md#top) [space](my%20file.csv)\n",
            "docs/fig.png": "",
            "docs/my file.csv": "",
        },
    )
    assert link_problems(tmp_path, files) == []


def test_broken_links_are_reported(tmp_path):
    files = write(
        tmp_path,
        {
            "README.md": "[gone](docs/missing.md)\n[bad](docs/a.md#nope)\n[out](../x.md)\n",
            "docs/a.md": "# Results\n[self](#missing)\n",
        },
    )
    problems = link_problems(tmp_path, files)
    assert len(problems) == 4
    assert problems[0].startswith("README.md:1: missing link target")
    assert "README.md:2: no heading for #nope" in problems[1]
    assert "leaves the repository" in problems[2]
    assert problems[3].startswith("docs/a.md:2: no heading for #missing")


def test_untracked_link_target_is_reported(tmp_path):
    files = write(tmp_path, {"README.md": "[local](runs/out.json)\n"})
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/out.json").write_text("{}")  # exists locally, but not tracked
    assert "missing link target" in link_problems(tmp_path, files)[0]


def test_forbidden_folders_and_large_files(tmp_path):
    files = write(
        tmp_path,
        {"data/README.md": "", "data/x.npz": "", "runs/r.json": "", "docs/big.mp4": "x" * 11},
    )
    problems = file_problems(tmp_path, files, max_bytes=10)
    assert problems == [
        "data/x.npz: datasets, run outputs and weights must stay untracked",
        "docs/big.mp4: 0.0 MB exceeds the 9.53674e-06 MB limit",
        "runs/r.json: datasets, run outputs and weights must stay untracked",
    ]
