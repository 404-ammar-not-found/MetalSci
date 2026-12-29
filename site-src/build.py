#!/usr/bin/env python3
"""Build the MetalSci documentation site. Requires markdown-it-py (see requirements.txt).

    python3 site-src/build.py                       # -> /tmp/metalsci-site
    python3 site-src/build.py --out _site           # (used by the Pages workflow)
    python3 -m http.server -d /tmp/metalsci-site 8000

Pages are HTML fragments in pages/ with a `<!--meta {...} -->` header. Example
pages are generated from examples/examples.json, the .py scripts and their
captured outputs (see capture.py). Every link is relative, so the output works
at a GitHub project-pages subpath, at a domain root and from file://.

The build fails if an internal link or anchor is broken, if a GitHub link to
this repository's main branch names a file that does not exist in the checkout,
or if an example has no captured output.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import keyword
import os
import re
import shutil
import sys
import tokenize
from pathlib import Path

import guides
import reference
from captures import load_examples
from site_links import local_target, rel

SRC = Path(__file__).resolve().parent
REPO_ROOT = SRC.parent
REPO = "https://github.com/" + os.environ.get(
    "METALSCI_REPO", "404-ammar-not-found/MetalSci"
)
BRANCH = "main"
SITE_NAME = "MetalSci"

# Sidebar: (section, [(output path, label)]).
NAV = (
    (
        "Get started",
        [
            ("index.html", "Overview"),
            ("install.html", "Installation"),
            ("quickstart.html", "Quickstart"),
            ("examples/index.html", "Runnable examples"),
        ],
    ),
    (
        "User guide",
        [
            ("guide.html", "Tensors & data movement"),
            ("docs/features/core/TENSORS.html", "Tensor contracts"),
            ("docs/features/core/COMPILATION.html", "Compilation & layouts"),
            ("docs/features/core/GRAPHS.html", "Graphs & asynchronous work"),
            (
                "docs/features/engineering/RESIDENT_PIPELINES.html",
                "Pipelines & calibration",
            ),
        ],
    ),
    (
        "Scientific computing",
        [
            ("science.html", "Choosing an algorithm"),
            ("docs/features/linalg/LINALG.html", "Linear algebra"),
            ("docs/features/signal/SIGNAL.html", "Signal processing"),
            ("docs/features/optimize/CURVE_FITTING.html", "Optimisation"),
            ("docs/features/cluster/EMEANS.html", "Clustering"),
            ("resident.html", "Spectral workflows"),
        ],
    ),
    (
        "Evidence",
        [
            ("benchmarks.html", "Performance & accuracy"),
            ("numerics.html", "Numerical guarantees"),
            ("measurements.html", "Measured spectra"),
        ],
    ),
    (
        "Reference",
        [
            ("api.html", "Python API"),
            ("docs.html", "All guides"),
            ("docs/ARCHITECTURE.html", "Runtime & integrations"),
            ("CONTRIBUTING.html", "Contributing"),
        ],
    ),
)


# ---------------------------------------------------------------- highlighting
BUILTINS = frozenset(
    {
        "print",
        "range",
        "len",
        "abs",
        "float",
        "int",
        "str",
        "dict",
        "list",
        "set",
        "tuple",
        "enumerate",
        "zip",
        "map",
        "isinstance",
        "sum",
        "min",
        "max",
        "round",
        "sorted",
        "open",
        "super",
        "type",
        "object",
        "Exception",
        "ValueError",
        "RuntimeError",
        "SystemExit",
        "AssertionError",
    }
)
CONSTS = frozenset({"True", "False", "None"})
# Python 3.12 tokenises f-strings into parts.
FSTRING_TYPES = tuple(
    getattr(tokenize, n)
    for n in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")
    if hasattr(tokenize, n)
)


def _span(cls: str, text: str) -> str:
    return f'<span class="tok-{cls}">{html.escape(text, quote=False)}</span>'


def highlight_python(code: str) -> str:
    lines = code.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))
    out, pos, prev = [], 0, None
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return html.escape(code, quote=False)
    for tok in toks:
        if tok.type == tokenize.ENDMARKER:
            break
        s = starts[tok.start[0] - 1] + tok.start[1]
        e = starts[tok.end[0] - 1] + tok.end[1]
        if s < pos:
            continue
        out.append(html.escape(code[pos:s], quote=False))
        text = code[s:e]
        cls = None
        if tok.type == tokenize.COMMENT:
            cls = "com"
        elif tok.type == tokenize.STRING or tok.type in FSTRING_TYPES:
            cls = "str"
        elif tok.type == tokenize.NUMBER:
            cls = "num"
        elif tok.type == tokenize.NAME:
            if text in CONSTS:
                cls = "con"
            elif keyword.iskeyword(text) or text in ("match", "case"):
                cls = "kw"
            elif prev is not None and prev.string in ("def", "class"):
                cls = "fn"
            elif text in BUILTINS:
                cls = "bi"
        elif tok.type == tokenize.OP and text == "@":
            cls = "kw"
        out.append(_span(cls, text) if cls else html.escape(text, quote=False))
        pos = e
        if tok.type not in (
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
        ):
            prev = tok
    out.append(html.escape(code[pos:], quote=False))
    return "".join(out)


def highlight_bash(code: str) -> str:
    out = []
    for line in code.splitlines(keepends=True):
        m = re.match(r"^(\s*)(#.*)$", line.rstrip("\n"))
        if m:
            out.append(
                html.escape(m.group(1))
                + _span("com", m.group(2))
                + line[len(line.rstrip("\n")) :]
            )
            continue
        body, nl = line.rstrip("\n"), line[len(line.rstrip("\n")) :]
        cm = re.search(r"\s(#\s.*)$", body)
        comment = ""
        if cm:
            comment, body = cm.group(1), body[: cm.start(1)]
        esc = html.escape(body, quote=False)
        esc = re.sub(
            r"^(\s*)([\w./-]+)",
            lambda m: m.group(1) + f'<span class="tok-fn">{m.group(2)}</span>',
            esc,
            count=1,
        )
        esc = re.sub(
            r"(\s)(--?[\w-]+)", r'\1<span class="tok-kw">\2</span>', esc
        )
        out.append(esc + (_span("com", comment) if comment else "") + nl)
    return "".join(out)


CODE_RE = re.compile(
    r'<pre><code class="language-(\w+)">(.*?)</code></pre>', re.S
)


def render_code(lang: str, code: str, label: str | None = None) -> str:
    code = code.strip("\n")
    body = (
        highlight_python(code)
        if lang == "python"
        else highlight_bash(code)
        if lang in ("bash", "sh")
        else html.escape(code, quote=False)
    )
    lab = label or {"python": "Python", "bash": "Shell", "text": "Output"}.get(
        lang, lang
    )
    return (
        f'<div class="code" data-lang="{lang}"><div class="code-head"><span>{html.escape(lab)}</span>'
        f'</div><pre tabindex="0"><code class="language-{lang}">{body}</code></pre></div>'
    )


def highlight_blocks(content: str) -> str:
    return CODE_RE.sub(
        lambda m: render_code(m.group(1), html.unescape(m.group(2))), content
    )


# ---------------------------------------------------------------- page model
META_RE = re.compile(r"^\s*<!--meta\s+(\{.*?\})\s*-->", re.S)
HEAD_RE = re.compile(r"<(h[23])([^>]*)>(.*?)</\1>", re.S)
TAG_RE = re.compile(r"<[^>]+>")


def slugify(text: str) -> str:
    text = html.unescape(TAG_RE.sub("", text)).lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "section"


def plain(htm: str) -> str:
    htm = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", htm, flags=re.S)
    htm = re.sub(r'<div class="code-head">.*?</div>', " ", htm, flags=re.S)
    # Inline tags join text; block tags separate it.
    htm = re.sub(
        r"</?(span|code|a|strong|em|sub|sup|kbd|mark)\b[^>]*>", "", htm
    )
    return re.sub(r"\s+", " ", html.unescape(TAG_RE.sub(" ", htm))).strip()


def page_sections(content: str, url: str, title: str):
    """Resolve each section once, before layout adds navigation to the page."""
    seen = set()
    parts, toc, search = [], [], []
    start, target, label = 0, url, ""

    def append_body(end):
        body = content[start:end]
        parts.append(body)
        search.append({"t": title, "h": label, "u": target, "x": plain(body)})

    for match in HEAD_RE.finditer(content):
        tag, attrs, inner = match.groups()
        if (
            "no-toc" in attrs
        ):  # Card titles remain part of the surrounding body.
            continue
        append_body(match.start())
        explicit = re.search(r"""\sid\s*=\s*(["'])(.*?)\1""", attrs)
        base = explicit[2] if explicit else slugify(inner)
        hid, i = base, 2
        while hid in seen:
            hid, i = f"{base}-{i}", i + 1
        seen.add(hid)
        attr = f' id="{hid}"'
        if explicit:
            attrs = attrs[: explicit.start()] + attr + attrs[explicit.end() :]
        else:
            attrs += attr
        anchor = f'<a class="anchor" href="#{hid}" aria-label="Link to this section">#</a>'
        parts.append(f"<{tag}{attrs}>{inner}{anchor}</{tag}>")
        label = plain(inner)
        toc.append((tag, hid, label))
        start, target = match.end(), f"{url}#{hid}"
    append_body(len(content))
    return "".join(parts), toc, search


def gh(path: str, kind: str = "blob") -> str:
    return f"{REPO}/{kind}/{BRANCH}/{path}"


def expand(content: str, page_path: str) -> str:
    """Template helpers usable inside page fragments."""
    content = content.replace("{{repo}}", REPO)
    content = re.sub(
        r"\{\{gh:([^}]+)\}\}", lambda m: gh(m.group(1).strip()), content
    )
    content = re.sub(
        r"\{\{tree:([^}]+)\}\}",
        lambda m: gh(m.group(1).strip(), "tree"),
        content,
    )
    content = re.sub(
        r"\{\{link:([^}]+)\}\}",
        lambda m: rel(page_path, m.group(1).strip()),
        content,
    )
    return content.replace(
        "{{root}}", rel(page_path, "index.html")[: -len("index.html")] or "./"
    )


# ---------------------------------------------------------------- examples
def example_page(ex: dict, manifest: dict) -> tuple[dict, str]:
    env = ex["env"]
    fname = f"{ex['id']}.py"
    env_bits = [
        f"{env.get('device', 'Apple GPU')}",
        f"macOS {env.get('macos', '?')}",
        f"Python {env.get('python', '?')}",
        f"MetalSci {env.get('metalsci', '?')}",
        f"NumPy {env.get('numpy', '?')}",
    ]
    if "jax" in env and "jax" in ex["requires"].lower():
        env_bits.append(f"JAX {env['jax']}")
    doc = ex["doc"]
    api = " · ".join(
        f'<a href="{rel(ex["path"], manifest[symbol]["url"])}"><code>{symbol}</code></a>'
        for symbol in ex["symbols"]
    )
    content = f"""
<p class="lede">{html.escape(ex["summary"])}</p>
<dl class="facts">
  <div><dt>API</dt><dd>{api}</dd></div>
  <div><dt>Requires</dt><dd>{html.escape(ex["requires"])} (<a href="{{{{link:install.html}}}}">install</a>)</dd></div>
  <div><dt>Background</dt><dd><a href="{gh(doc)}">{html.escape(doc.split("/")[-1])}</a></dd></div>
</dl>
<div class="actions">
  <a class="btn primary" href="{fname}" download>Download {fname}</a>
  <button class="btn" type="button" data-copy-target="src-{ex["id"]}">Copy code</button>
  <a class="btn ghost" href="#expected-output">Expected output</a>
</div>
<h2 id="run-it">Run it</h2>
<p>This page does not run Python in the browser. Download the script, then run it on an
Apple Silicon Mac from the root of a MetalSci checkout with the native library built.
Compare your output with the captured run below.</p>
<pre><code class="language-bash"># from the root of your MetalSci checkout
.venv/bin/python ~/Downloads/{fname}</code></pre>
<h2 id="source">Source</h2>
<div id="src-{ex["id"]}">{render_code("python", ex["code"], fname)}</div>
<h2 id="expected-output">Expected output</h2>
<p class="provenance">Verbatim stdout captured by <a href="{gh("site-src/capture.py")}"><code>site-src/capture.py</code></a>
on {html.escape(", ".join(env_bits))}, {html.escape(env.get("captured", ""))}. Exit status 0.
Timings depend on your hardware and load; error figures depend only on the seed and arithmetic.</p>
{render_code("text", ex["output"], "stdout")}
<h2 id="how-to-read-it">How to read it</h2>
<p>{html.escape(ex["read"])}</p>
"""
    meta = {
        "title": ex["title"],
        "description": ex["summary"],
        "section": "Examples",
    }
    return meta, content


def examples_index(exs: list[dict]) -> tuple[dict, str]:
    cards = []
    for ex in exs:
        tags = "".join(f"<li>{html.escape(t)}</li>" for t in ex["tags"][:3])
        cards.append(f"""<article class="card">
  <h3 class="no-toc"><a href="{ex["id"]}.html">{html.escape(ex["title"])}</a></h3>
  <p>{html.escape(ex["summary"])}</p>
  <p class="card-meta"><code>{html.escape(ex["api"])}</code></p>
  <ul class="tags" aria-label="Topics">{tags}</ul>
  <p class="card-links"><a href="{ex["id"]}.py" download>Download .py</a></p>
</article>""")
    content = f"""
<p class="lede">{len(exs)} self-contained scripts, each a small scientific experiment with a
known answer. Every script is downloadable, uses fixed seeds and asserts its own
result. The <em>expected output</em> on each page is the real stdout of that script,
captured on an Apple M4 Pro. Nothing on this site is simulated or executed in the browser.</p>
<div class="callout"><strong>Before you run them:</strong> build MetalSci from source
(<a href="{{{{link:install.html}}}}">Installation</a>) and run the scripts with the project's
<code>.venv/bin/python</code>. The gradient example also needs the <code>jax</code> extra and an
FFI-enabled build. Script-only changes are re-captured with
<code>.venv/bin/python site-src/capture.py</code>.</div>
<h2 id="experiments">Choose an experiment</h2>
<div class="cards">{"".join(cards)}</div>
<h2 id="more-examples">More examples in the repository</h2>
<ul>
<li><a href="{gh("examples/scientific/fit_curves.py")}"><code>examples/scientific/fit_curves.py</code></a>: fit your own <code>.npz</code> traces from the command line, with plotting.</li>
<li><a href="{gh("examples/scientific/train_mnist.py")}"><code>examples/scientific/train_mnist.py</code></a>: the resident GPU MLP with its correctness gate and benchmark.</li>
<li><a href="{gh("examples/control", "tree")}"><code>examples/control/</code></a>: LQR, Kalman filtering, MPPI and system identification through <code>bsolve</code>.</li>
<li><a href="{gh("examples/integrations/ffi_jit.py")}"><code>examples/integrations/ffi_jit.py</code></a>: a Metal matmul inside <code>jax.jit</code> through the XLA FFI.</li>
</ul>
"""
    return {
        "title": "Examples",
        "description": "Runnable, downloadable MetalSci examples with captured outputs.",
        "section": "Examples",
    }, content


# ---------------------------------------------------------------- layout
def nav_html(page_path: str, nav) -> str:
    out = ['<nav class="sidenav" aria-label="Documentation">']
    for section, items in nav:
        out.append(f'<p class="nav-section">{html.escape(section)}</p><ul>')
        for path, label in items:
            cur = ' aria-current="page"' if path == page_path else ""
            out.append(
                f'<li><a href="{rel(page_path, path)}"{cur}>{html.escape(label)}</a></li>'
            )
        out.append("</ul>")
    out.append("</nav>")
    return "".join(out)


def toc_html(toc) -> str:
    if sum(t == "h2" for t, _, _ in toc) < 2:
        return ""
    lis = "".join(
        f'<li class="toc-{t}"><a href="#{i}">{html.escape(x)}</a></li>'
        for t, i, x in toc
    )
    return f'<nav class="toc" aria-labelledby="toc-title"><p id="toc-title">On this page</p><ul>{lis}</ul></nav>'


def prevnext_html(page_path: str, order: list[tuple[str, str]]) -> str:
    paths = [p for p, _ in order]
    if page_path not in paths:
        return ""
    i = paths.index(page_path)
    parts = []
    if i > 0:
        p, label = order[i - 1]
        parts.append(
            f'<a class="pn prev" href="{rel(page_path, p)}"><span>Previous</span>{html.escape(label)}</a>'
        )
    else:
        parts.append("<span></span>")
    if i + 1 < len(order):
        p, label = order[i + 1]
        parts.append(
            f'<a class="pn next" href="{rel(page_path, p)}"><span>Next</span>{html.escape(label)}</a>'
        )
    return f'<nav class="prevnext" aria-label="Pager">{"".join(parts)}</nav>'


def render(
    layout: str,
    page_path: str,
    meta: dict,
    content: str,
    nav,
    order,
    source: str,
) -> tuple[str, list]:
    if source.startswith("site-src/"):
        content = expand(content, page_path)
        content = highlight_blocks(content)
    if not re.match(r"\s*<h1[\s>]", content):
        content = f"<h1>{html.escape(meta['title'])}</h1>" + content
    content, toc, search = page_sections(content, page_path, meta["title"])
    heading = re.match(r"\s*<h1[^>]*>.*?</h1>", content, re.S)
    header, content = heading.group(), content[heading.end() :]
    root = rel(page_path, "index.html")[: -len("index.html")] or "./"
    title = meta["title"]
    outline = toc_html(toc)
    full_title = (
        title if page_path == "index.html" else f"{title} | {SITE_NAME}"
    )
    repl = {
        "version": reference.version(),
        "title": html.escape(full_title),
        "description": html.escape(meta.get("description", "")),
        "root": root,
        "nav": nav_html(page_path, nav),
        "toc": outline,
        "mobile_toc": (
            '<details class="mobile-toc"><summary>On this page</summary>'
            + outline.replace('id="toc-title"', 'id="mobile-title"').replace(
                'aria-labelledby="toc-title"', 'aria-labelledby="mobile-title"'
            )
            + "</details>"
        )
        if outline
        else "",
        "header": header,
        "content": content,
        "prevnext": prevnext_html(page_path, order),
        "repo": REPO,
        "source": gh(source),
    }
    out = re.sub(
        r"\{\{(\w+)\}\}", lambda m: repl.get(m.group(1), m.group(0)), layout
    )
    return out, search


# ---------------------------------------------------------------- checks
HREF_RE = re.compile(r'(?:href|src)="([^"]+)"')
ID_RE = re.compile(r'\sid="([^"]+)"')


def tracked_paths() -> set[str] | None:
    """Files and directories git tracks: a GitHub link only resolves for these."""
    import subprocess

    try:
        files = subprocess.run(
            ["git", "ls-files"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None
    out = set(files)
    for f in files:
        parts = f.split("/")
        out.update("/".join(parts[:i]) for i in range(1, len(parts)))
    return out


def check_links(out_dir: Path) -> list[str]:
    errors, ids = [], {}
    tracked = tracked_paths()
    # 404.html is served at arbitrary depths and deliberately uses absolute URLs.
    pages = sorted(p for p in out_dir.rglob("*.html") if p.name != "404.html")
    for p in pages:
        anchors = ID_RE.findall(p.read_text())
        if len(set(anchors)) != len(anchors):
            errors.append(f"{p}: duplicate anchor")
        ids[p.resolve()] = set(anchors)
    gh_prefixes = (f"{REPO}/blob/{BRANCH}/", f"{REPO}/tree/{BRANCH}/")
    for p in pages:
        for href in HREF_RE.findall(p.read_text()):
            href = html.unescape(href)
            if href.startswith(gh_prefixes):
                path = (
                    href.split(f"/{BRANCH}/", 1)[1].split("#")[0].rstrip("/")
                )
                if path.startswith("site-src/"):  # ships with the site itself
                    ok = (REPO_ROOT / path).exists()
                else:
                    ok = (
                        path in tracked
                        if tracked is not None
                        else (REPO_ROOT / path).exists()
                    )
                if not ok:
                    errors.append(
                        f"{p.relative_to(out_dir)}: GitHub link to untracked or missing {path}"
                    )
                continue
            resolved = local_target(p, href)
            if resolved is None:
                continue
            tp, frag = resolved
            if not tp.exists():
                errors.append(f"{p.relative_to(out_dir)}: broken link {href}")
            elif (
                frag
                and tp.suffix == ".html"
                and frag not in ids.get(tp, set())
            ):
                errors.append(
                    f"{p.relative_to(out_dir)}: missing anchor {href}"
                )
    return errors


# ---------------------------------------------------------------- main
def build(out_dir: Path) -> None:
    if (
        out_dir.resolve() in (SRC, *SRC.parents)
        or SRC in out_dir.resolve().parents
    ):
        raise SystemExit("error: refusing to write output inside site-src/")
    if out_dir.exists():
        if (
            any(out_dir.iterdir())
            and not (out_dir / "search-index.js").is_file()
        ):
            raise SystemExit("error: refusing to replace a non-site directory")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    layout = (SRC / "templates" / "layout.html").read_text()
    css_hash = hashlib.sha256(
        (SRC / "assets" / "style.css").read_bytes()
    ).hexdigest()[:12]
    layout = layout.replace("{{css_hash}}", css_hash)
    exs = load_examples()

    refs, directory, manifest = reference.pages(
        gh("").rstrip("/"), render_code, exs
    )
    documents = list(guides.guides(rel, gh, render_code))
    pages = refs + documents
    order = [it for _, items in NAV for it in items]
    sections = {}
    for path, meta, _, source in documents:
        category = (
            source.split("/")[2]
            if source.startswith("docs/features/")
            else "Overview"
        )
        sections.setdefault(category, []).append(
            f'<li><a href="{path}">{html.escape(meta["title"])}</a></li>'
        )
    library = "".join(
        f"<h2>{label.capitalize()}</h2><ul>{''.join(items)}</ul>"
        for label, items in sections.items()
    )
    for f in sorted((SRC / "pages").glob("*.html")):
        raw = f.read_text()
        m = META_RE.match(raw)
        if not m:
            raise SystemExit(
                f"error: {f.name} has no <!--meta {{...}} --> header"
            )
        body = (
            raw[m.end() :]
            .replace("{{namespaces}}", directory)
            .replace("{{library}}", library)
        )
        pages.append(
            (f.name, json.loads(m.group(1)), body, f"site-src/pages/{f.name}")
        )
    meta, content = examples_index(exs)
    pages.append(
        (
            "examples/index.html",
            meta,
            content,
            "site-src/examples/examples.json",
        )
    )
    for ex in exs:
        meta, content = example_page(ex, manifest)
        pages.append(
            (ex["path"], meta, content, f"site-src/examples/{ex['id']}.py")
        )

    if len(pages) != len({p[0] for p in pages}):
        raise ValueError("Duplicate page path")
    search = []
    for path, meta, content, source in pages:
        htm, entries = render(layout, path, meta, content, NAV, order, source)
        # Guide links stay on the site, including those from curated entry points.
        for target, _, _, origin in documents:
            if origin != source:
                htm = htm.replace(
                    'href="' + gh(origin) + '"',
                    'href="' + rel(path, target) + '"',
                )
                htm = htm.replace(
                    'href="' + gh(origin) + "#",
                    'href="' + rel(path, target) + "#",
                )
        dest = out_dir / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(htm)
        search.extend(entries)

    indexed = {e["u"] for e in search}
    for name, item in manifest.items():
        if item["url"] not in indexed:
            raise ValueError(f"Unsearchable API: {name}")
    (out_dir / "api-index.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"{len(manifest)} API entries, {len(documents)} guides, {len(exs)} captured scripts"
    )
    shutil.copytree(REPO_ROOT / "docs/images", out_dir / "docs/images")
    # Static assets, downloadable scripts, and repository images.
    shutil.copytree(SRC / "assets", out_dir / "assets")
    for ex in exs:
        shutil.copy2(
            SRC / "examples" / f"{ex['id']}.py",
            out_dir / "examples" / f"{ex['id']}.py",
        )
    img_dir = out_dir / "assets" / "img"
    img_dir.mkdir(exist_ok=True)
    for name in (
        "curve_fit.png",
        "refine_accuracy.png",
        "hyperspectral_peaks.png",
    ):
        src = REPO_ROOT / "docs" / "images" / name
        if src.exists():
            shutil.copy2(src, img_dir / name)
    # A script rather than JSON so search also works when opened from file://.
    (out_dir / "search-index.js").write_text(
        "window.__METALSCI_SEARCH__="
        + json.dumps(search, separators=(",", ":"))
        + ";\n"
    )
    (out_dir / ".nojekyll").write_text("")
    # GitHub Pages serves 404.html at any depth, so it must not use relative URLs.
    shutil.copy2(SRC / "templates" / "404.html", out_dir / "404.html")

    errors = check_links(out_dir)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(f"error: {len(errors)} broken link(s)")
    n_pages = len(list(out_dir.rglob("*.html")))
    print(f"built {n_pages} pages, {len(search)} search entries -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out", default="/tmp/metalsci-site", type=Path)
    a = ap.parse_args()
    build(a.out)


if __name__ == "__main__":
    main()
