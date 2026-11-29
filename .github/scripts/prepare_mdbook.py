#!/usr/bin/env python3
"""Prepare an mdBook source tree from README.md and docs/ (agent-man frontmatter)."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs"
SITE_SRC = ROOT / "_site_src"
BOOK_TOML = ROOT / "book.toml"
REPO_BLOB_BASE = "https://github.com/toyoshim-i/aun/blob/main"

FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, text[match.end() :]


def rewrite_readme(text: str) -> str:
    text = text.replace("](docs/", "](")
    text = text.replace('src="docs/', 'src="')
    text = re.sub(r"\]\((bench|examples)/([^)]+)\)", rf"]({REPO_BLOB_BASE}/\1/\2)", text)
    return text


def main() -> None:
    if SITE_SRC.exists():
        shutil.rmtree(SITE_SRC)
    shutil.copytree(DOCS_DIR, SITE_SRC)

    readme_src = ROOT / "README.md"
    if readme_src.exists():
        (SITE_SRC / "README.md").write_text(
            rewrite_readme(readme_src.read_text(encoding="utf-8")), encoding="utf-8"
        )

    guides: list[tuple[str, str, str]] = []
    rules: list[tuple[str, str, str]] = []

    for md_path in sorted(SITE_SRC.rglob("*.md")):
        if md_path.name == "README.md":
            continue
        raw = md_path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)
        md_path.write_text(body, encoding="utf-8")

        rel = md_path.relative_to(SITE_SRC).as_posix()
        doc_id = meta.get("id", md_path.stem)
        title = meta.get("title", doc_id)
        category = meta.get("category", "guide").lower()

        if category == "rule":
            rules.append((doc_id, title, rel))
        else:
            guides.append((doc_id, title, rel))

    summary_lines = ["# Summary", "", "[Aun](README.md)", ""]
    if guides:
        summary_lines.append("# Guides")
        for _, title, rel in guides:
            summary_lines.append(f"- [{title}]({rel})")
        summary_lines.append("")
    if rules:
        summary_lines.append("# Diagnostic Rules")
        for doc_id, title, rel in rules:
            summary_lines.append(f"- [{doc_id}: {title}]({rel})")
        summary_lines.append("")

    (SITE_SRC / "SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")

    BOOK_TOML.write_text(
        '\n'.join(
            [
                "[book]",
                'title = "Aun — Z80 Systems Programming Language"',
                'language = "en"',
                'src = "_site_src"',
                "",
                "[output.html]",
                'git-repository-url = "https://github.com/toyoshim-i/aun"',
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
