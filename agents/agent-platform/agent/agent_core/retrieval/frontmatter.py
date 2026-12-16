"""Parse ``key: value`` frontmatter between ``---`` fences from markdown files."""
from __future__ import annotations


def parse(text: str) -> tuple[dict, str]:
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        raise ValueError("bad frontmatter: missing opening fence")
    meta: dict = {}
    close = -1
    for i in range(1, len(lines)):
        line = lines[i]
        if line == "---":
            close = i
            break
        if ":" not in line:
            raise ValueError("bad frontmatter: line without ':'")
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1]
            meta[key] = [p.strip() for p in inner.split(",") if p.strip()] if inner.strip() else []
        else:
            meta[key] = value
    if close == -1:
        raise ValueError("bad frontmatter: missing closing fence")
    body = "\n".join(lines[close + 1:])
    if body and text.endswith("\n"):
        body += "\n"
    return meta, body
