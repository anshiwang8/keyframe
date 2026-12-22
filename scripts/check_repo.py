"""Repository checks for CI (standard library only).

1. Links: every relative link in a tracked Markdown file points to a tracked file or folder,
   and every #anchor into a Markdown file names one of its headings (GitHub heading slugs).
2. Files: no tracked datasets, run outputs or detector weights (data/, runs/, weights/) and
   no tracked file larger than MAX_MB.

    python scripts/check_repo.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

MAX_MB = 10
FORBIDDEN = ("data/", "runs/", "weights/")
ALLOWED = {"data/README.md"}  # the only tracked file under a forbidden folder

FENCE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
CODE_SPAN = re.compile(r"`[^`]*`")
TARGET = re.compile(r"\]\(\s*<?([^)\s>]+)>?")  # inline links and images, incl. nested ones
HTML_ID = re.compile(r"""<a\s[^>]*(?:id|name)\s*=\s*["']([^"']+)["']""", re.I)
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def tracked(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return [f for f in out.split("\0") if f]


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: link text kept, markup and punctuation dropped."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"<[^>]+>", "", text).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def markdown_lines(text: str):
    """(line number, line) outside fenced code blocks."""
    fenced = False
    for i, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            yield i, line


def anchors(text: str) -> set[str]:
    seen: dict[str, int] = {}
    out = set(HTML_ID.findall(text))
    for _, line in markdown_lines(text):
        m = HEADING.match(line)
        if m:
            base = slug(m.group(1))
            n = seen.get(base, 0)
            seen[base] = n + 1
            out.add(base if n == 0 else f"{base}-{n}")
    return out


def link_problems(root: Path, files: list[str]) -> list[str]:
    tracked_set = set(files)
    folders = {str(p) for f in files for p in PurePosixPath(f).parents}
    cache: dict[str, set[str]] = {}

    def anchors_of(path: str) -> set[str]:
        if path not in cache:
            cache[path] = anchors((root / path).read_text(encoding="utf-8"))
        return cache[path]

    problems = []
    for md in (f for f in files if f.endswith(".md")):
        here = PurePosixPath(md).parent
        for line_no, line in markdown_lines((root / md).read_text(encoding="utf-8")):
            for target in TARGET.findall(CODE_SPAN.sub("", line)):
                if SCHEME.match(target):
                    continue  # http(s), mailto and other absolute URLs
                path, _, anchor = unquote(target).partition("#")
                dest = md
                if path:
                    parts = []
                    for part in (here / path).parts:
                        if part == "..":
                            if not parts:
                                parts = None
                                break
                            parts.pop()
                        elif part not in (".", ""):
                            parts.append(part)
                    dest = "/".join(parts) if parts else ""
                    if parts is None or not dest:
                        problems.append(f"{md}:{line_no}: link leaves the repository: {target}")
                        continue
                    if dest not in tracked_set and dest.rstrip("/") not in folders:
                        problems.append(f"{md}:{line_no}: missing link target: {target}")
                        continue
                if anchor and dest.endswith(".md") and anchor not in anchors_of(dest):
                    problems.append(f"{md}:{line_no}: no heading for #{anchor} in {dest}")
    return problems


def file_problems(root: Path, files: list[str], max_bytes: int = MAX_MB * 1024 * 1024):
    problems = []
    for f in files:
        if f.startswith(FORBIDDEN) and f not in ALLOWED:
            problems.append(f"{f}: datasets, run outputs and weights must stay untracked")
        path = root / f
        if path.is_file() and path.stat().st_size > max_bytes:
            mb = path.stat().st_size / 1024 / 1024
            problems.append(f"{f}: {mb:.1f} MB exceeds the {max_bytes / 1024 / 1024:g} MB limit")
    return problems


def main() -> int:
    root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    files = tracked(root)
    problems = link_problems(root, files) + file_problems(root, files)
    for p in problems:
        print(p)
    docs = sum(f.endswith(".md") for f in files)
    print(f"{len(problems)} problem(s) in {len(files)} tracked files, {docs} Markdown files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
