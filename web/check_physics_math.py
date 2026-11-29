#!/usr/bin/env python3
"""Check physics lecture notes, summaries and 2026 exam preparation for broken MathJax.

Run: python3 web/check_physics_math.py
This is structural validation, not a proof of scientific correctness.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHYSICS = ROOT / "subjects" / "physics"
MATH = re.compile(
    r"(?<!\\)\x24{2}[\s\S]*?(?<!\\)\x24{2}"
    r"|(?<!\\)\x24(?:\\.|[^$\n])+\x24"
    r"|\\\([^\n]*?\\\)"
    r"|\\\[[\s\S]*?\\\]"
)
DISPLAY = chr(36) * 2


def check(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    source = re.sub(r"\A---\r?\n[\s\S]*?\r?\n---\r?\n", "", source)
    source = re.sub(r"(?m)^\x60{3}[\s\S]*?^\x60{3}", "", source)
    problems: list[str] = []
    matches = list(MATH.finditer(source))
    leftover = MATH.sub("", source)

    if len(re.findall(r"(?<!\\)\x24{2}", source)) % 2:
        problems.append("odd number of display math delimiters")
    if re.search(r"(?<!\\)\x24", leftover):
        problems.append("unpaired dollar delimiter")

    for index, match in enumerate(matches, start=1):
        block = match.group()
        size = 2 if block.startswith((DISPLAY, r"\(", r"\[")) else 1
        tex = block[size:-size]
        if not tex.strip():
            problems.append(f"math #{index}: empty formula")
        depth = 0
        for position, char in enumerate(tex):
            if position and tex[position - 1] == "\\":
                continue
            if char == "{":
                depth += 1
            if char == "}":
                depth -= 1
            if depth < 0:
                problems.append(f"math #{index}: unexpected closing brace")
                break
        if depth > 0:
            problems.append(f"math #{index}: {depth} missing closing brace(s)")
        if len(re.findall(r"\\left\b", tex)) != len(re.findall(r"\\right\b", tex)):
            problems.append(f"math #{index}: unbalanced left/right delimiters")
        if len(re.findall(r"\\begin\{([^}]+)\}", tex)) != len(
            re.findall(r"\\end\{([^}]+)\}", tex)
        ):
            problems.append(f"math #{index}: unbalanced begin/end environments")

    # Obsidian embeds and standard Markdown image links.
    local_assets = re.findall(r"!\[\[(assets/[^|\]]+)", source)
    local_assets += re.findall(r"!\[[^\]]*\]\((assets/[^)]+)\)", source)
    for asset in sorted(set(local_assets)):
        if not (path.parent / asset).is_file():
            problems.append(f"missing local asset: {asset}")
    return problems


def main() -> int:
    files: list[Path] = []
    for layer in ("notes", "summaries"):
        files.extend(
            sorted(
                p for p in (PHYSICS / layer).glob("[0-9][0-9] - *.md")
                if p.stem[:2] != "00"
            )
        )
    exam_docs = sorted((PHYSICS / "exam").glob("Экзамен 2026 - *.md"))
    files.extend(exam_docs)
    problems: list[str] = []
    for path in files:
        for problem in check(path):
            problems.append(f"{path.relative_to(ROOT)}: {problem}")
    if len(files) != 56 + 11:
        problems.append(
            f"Expected 56 physics notes/summaries and 11 exam preparation files, "
            f"found {len(files)} (exam: {len(exam_docs)})"
        )
    if problems:
        print("\n".join("ERROR: " + p for p in problems), file=sys.stderr)
        return 1
    print(f"Physics MathJax and diagram validation: {len(files)} files OK "
          f"(including {len(exam_docs)} exam documents)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
