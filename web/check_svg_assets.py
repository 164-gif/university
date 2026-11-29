#!/usr/bin/env python3
"""Validate SVG diagrams, Markdown references and generated website copies.

Usage: python3 web/check_svg_assets.py [--site _site]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
IMAGE = re.compile(r'!\[[^\]\n]*\]\(([^)\n]+\.svg(?:[?#][^)\n]*)?)\)', re.I)
OBSIDIAN = re.compile(r'!\[\[([^\]\n]+\.svg(?:\|[^\]\n]*)?)\]\]', re.I)


def files_with_extension(ext: str) -> list[Path]:
    return sorted(
        p for base in (ROOT / 'subjects', ROOT / 'cohorts') if base.exists()
        for p in base.rglob('*') if p.is_file() and p.suffix.lower() == ext
    )


def referenced_svg_paths(source: str) -> list[str]:
    return [match.group(1) for regex in (IMAGE, OBSIDIAN) for match in regex.finditer(source)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, help='Also verify generated static site assets')
    args = parser.parse_args()
    errors: list[str] = []
    svg_files = files_with_extension('.svg')
    markdown_files = files_with_extension('.md')
    if not svg_files:
        errors.append('No SVG files found')

    for path in svg_files:
        try:
            root = ET.parse(path).getroot()
            if not root.tag.endswith('}svg') and root.tag != 'svg':
                errors.append(f'{path.relative_to(ROOT)}: root element is not <svg>')
        except ET.ParseError as exc:
            errors.append(f'{path.relative_to(ROOT)}: invalid SVG XML: {exc}')

    references = 0
    for path in markdown_files:
        # Instruction files contain examples of embed syntax, not real assets.
        if path.name.endswith('RULES.md'):
            continue
        for raw in referenced_svg_paths(path.read_text(encoding='utf-8')):
            raw = raw.partition('|')[0].strip().strip('<>')
            raw = unquote(raw.split('#')[0].split('?')[0])
            if not raw or raw.startswith(('https://', 'http://', 'data:')):
                continue
            references += 1
            asset = (ROOT / raw if raw.startswith(('subjects/', 'cohorts/'))
                     else path.parent / raw).resolve()
            if not asset.is_file():
                errors.append(f'{path.relative_to(ROOT)}: missing SVG link {raw}')

    if args.site:
        site = args.site.resolve()
        manifest_path = site / 'content.json'
        if not manifest_path.is_file():
            errors.append(f'Built site missing content.json: {manifest_path}')
        else:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            published = set(manifest.get('assets', []))
            for path in svg_files:
                relative = path.relative_to(ROOT)
                target = site / 'content' / relative
                if relative.as_posix() not in published:
                    errors.append(f'Missing from content.json: {relative}')
                if not target.is_file():
                    errors.append(f'Missing published SVG: {target}')
                elif target.read_bytes() != path.read_bytes():
                    errors.append(f'Published SVG differs from source: {relative}')

    if errors:
        for issue in errors:
            print('ERROR:', issue, file=sys.stderr)
        print(f'SVG validation failed: {len(errors)} issue(s)', file=sys.stderr)
        return 1
    print(f'SVG validation passed: {len(svg_files)} files, {references} Markdown image references' +
          ('; published copies match' if args.site else ''))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
, '', source)
        source = re.sub(r'`[^`\n]*`', '', source)
        for raw in referenced_svg_paths(source):
            raw = raw.partition('|')[0].strip().strip('<>')
            raw = unquote(raw.split('#')[0].split('?')[0])
            if not raw or raw.startswith(('https://', 'http://', 'data:')):
                continue
            references += 1
            asset = (ROOT / raw if raw.startswith(('subjects/', 'cohorts/'))
                     else path.parent / raw).resolve()
            if not asset.is_file():
                errors.append(f'{path.relative_to(ROOT)}: missing SVG link {raw}')

    if args.site:
        site = args.site.resolve()
        manifest_path = site / 'content.json'
        if not manifest_path.is_file():
            errors.append(f'Built site missing content.json: {manifest_path}')
        else:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            published = set(manifest.get('assets', []))
            for path in svg_files:
                relative = path.relative_to(ROOT)
                target = site / 'content' / relative
                if relative.as_posix() not in published:
                    errors.append(f'Missing from content.json: {relative}')
                if not target.is_file():
                    errors.append(f'Missing published SVG: {target}')
                elif target.read_bytes() != path.read_bytes():
                    errors.append(f'Published SVG differs from source: {relative}')

    if errors:
        for issue in errors:
            print('ERROR:', issue, file=sys.stderr)
        print(f'SVG validation failed: {len(errors)} issue(s)', file=sys.stderr)
        return 1
    print(f'SVG validation passed: {len(svg_files)} files, {references} Markdown image references' +
          ('; published copies match' if args.site else ''))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
