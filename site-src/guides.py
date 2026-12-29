"""Render repository guides using CommonMark with tables and relative links."""

import html
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]


def guides(link, github, code):
    md = MarkdownIt("commonmark", {"html": False}).enable(
        ["table", "strikethrough"]
    )
    files = sorted((ROOT / "docs").rglob("*.md")) + [
        ROOT / "CONTRIBUTING.md",
        ROOT / "kernels/README.md",
    ]
    destinations = {
        f: f.relative_to(ROOT).with_suffix(".html").as_posix() for f in files
    }

    def fence(tokens, i, options, env):
        token = tokens[i]
        lang = token.info.split()[0] if token.info else "text"
        return (
            code(
                lang if re.fullmatch(r"[a-zA-Z0-9_+-]+", lang) else "text",
                token.content,
            )
            + "\n"
        )

    md.renderer.rules["fence"] = md.renderer.rules["code_block"] = fence
    for source, path in destinations.items():
        tokens = md.parse(source.read_text())
        if tokens[0].tag != "h1":
            raise ValueError(f"Expected a page title in {source}")
        title = tokens[1].content.replace("`", "")
        for token in tokens:
            for child in token.children or []:
                attr = {"link_open": "href", "image": "src"}.get(child.type)
                if not attr:
                    continue
                url = urlsplit(child.attrGet(attr))
                if url.scheme or url.netloc or not url.path:
                    continue
                target = (source.parent / unquote(url.path)).resolve()
                name = target.relative_to(ROOT).as_posix()
                if target in destinations:
                    value = link(path, destinations[target])
                elif name.startswith("docs/images/"):
                    value = link(path, name)
                else:
                    value = github(name, "tree" if target.is_dir() else "blob")
                child.attrSet(
                    attr, value + ("#" + url.fragment if url.fragment else "")
                )
        body = md.renderer.render(tokens[3:], md.options, {})
        body = (
            f'<p class="trail"><a href="{link(path, "docs.html")}">Guide library</a> / {html.escape(source.parent.name)}</p>'
            + body
        )
        yield (
            path,
            dict(
                title=title, description=title + " · MetalSci technical guide"
            ),
            body,
            source.relative_to(ROOT).as_posix(),
        )
