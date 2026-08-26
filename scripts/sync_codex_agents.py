#!/usr/bin/env python3
"""Regenerate `.codex/agents/*.toml` from the `.claude/agents/*.md` originals.

The two directories are the same agent specifications for two execution paths.
Hand-editing both is how they drift, so `.claude` is the single source of truth
and this script projects it. Run it after changing any agent specification;
`--check` fails when the projection is stale.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CLAUDE_AGENTS = REPO / ".claude" / "agents"
CODEX_AGENTS = REPO / ".codex" / "agents"


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Purpose: Separate an agent spec's YAML front matter from its body.

    Input:
        text: Full Markdown agent specification.
    Output:
        Front-matter mapping and the instruction body.
    """
    if not text.startswith("---\n"):
        raise ValueError("agent spec must start with YAML front matter")
    _, raw_front, body = text.split("---\n", 2)
    front: dict[str, str] = {}
    for line in raw_front.splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition(":")
        front[key.strip()] = value.strip()
    return front, body.lstrip("\n")


def render_toml(front: dict[str, str], body: str) -> str:
    """Purpose: Render one Codex agent definition.

    Input:
        front: Parsed front matter with `name` and `description`.
        body: Instruction body.
    Output:
        TOML document text.
    """
    for field in ("name", "description"):
        if field not in front:
            raise ValueError(f"agent spec front matter is missing {field!r}")
    if '"""' in body:
        raise ValueError("agent body may not contain a TOML triple quote")
    name = front["name"].strip('"')
    description = front["description"].strip('"').replace('"', '\\"')
    return (
        f'name = "{name}"\n'
        f'description = "{description}"\n'
        f'developer_instructions = """\n{body.rstrip()}"""\n'
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero when a projection is stale instead of rewriting it",
    )
    args = parser.parse_args()

    CODEX_AGENTS.mkdir(parents=True, exist_ok=True)
    stale: list[str] = []
    for source in sorted(CLAUDE_AGENTS.glob("*.md")):
        front, body = split_front_matter(source.read_text(encoding="utf-8"))
        rendered = render_toml(front, body)
        target = CODEX_AGENTS / f"{source.stem}.toml"
        current = target.read_text(encoding="utf-8") if target.is_file() else None
        if current == rendered:
            continue
        stale.append(target.name)
        if not args.check:
            target.write_text(rendered, encoding="utf-8")

    if args.check:
        if stale:
            print("stale codex agents: " + ", ".join(stale), file=sys.stderr)
            return 1
        print("codex agents are in sync")
        return 0
    print("regenerated: " + (", ".join(stale) if stale else "nothing"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
