"""Audit built documentation. Optional browser and native checks are independent."""

import argparse
import ast
import html
import importlib
import inspect
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import build
import captures
from public_api import inventory, module
from site_links import local_target, rel


def snippets(profile="build/fit-profile.json"):
    for path in sorted((build.SRC / "pages").glob("*.html")):
        for lang, body in build.CODE_RE.findall(path.read_text()):
            if lang == "python":
                source = html.unescape(body).replace(
                    "build/fit-profile.json", profile
                )
                compile(source, str(path), "exec")
                yield path.stem, source


def check_calls(source, known):
    """Check direct references in Python recipes without evaluating user expressions."""
    tree = ast.parse(source)
    aliases = {"ms": "metalsci", "metalsci": "metalsci"}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "metalsci"
        ):
            for item in node.names:
                key = node.module + "." + item.name
                assert key in known, key
                aliases[item.asname or item.name] = key
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.startswith("metalsci.") and item.asname:
                    aliases[item.asname] = item.name
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(
            node.value, (ast.Name, ast.Attribute)
        ):
            base, _, attr = ast.unparse(node).partition(".")
            if base in aliases and "(" not in attr:
                key = aliases[base] + "." + attr
                assert key in known, key


def evidence():
    text = (build.SRC / "pages/benchmarks.html").read_text()
    for script in re.findall(r"python (benchmarks/[\w/]+\.py)", text):
        assert (build.REPO_ROOT / script).is_file(), script
    ratios = re.findall(r"<td>([0-9.]+)×</td>", text)
    assert ratios, "Missing comparison measurements"
    for row in re.findall(r"<tr>(.*?)</tr>", text):
        if "×</td>" not in row:
            continue
        samples = re.findall(r"([0-9.]+) ± ([0-9.]+)", row)
        ratio = float(re.search(r"([0-9.]+)×</td>", row)[1])
        assert len(samples) in (2, 3) and ratio > 0, row
        lo, hi = [], []
        for value, mad in samples:
            half = 0.5 * 10 ** -len(value.partition(".")[2])
            assert float(value) > half and float(mad) >= 0, row
            lo.append(float(value) - half)
            hi.append(float(value) + half)
        assert lo[0] / hi[-1] - 0.005 <= ratio <= hi[0] / lo[-1] + 0.005, row


def check_section_links():
    content = """<h1>Guide</h1><p>Intro</p>
        <h2 id="fit">First</h2><p>One</p>
        <h3 id="fit">Second</h3><p>Two</p>
        <h3 class="no-toc">Card</h3>
        <h2>Fit</h2><p>Three</p><h2>Fit</h2><p>Four</p>"""
    page, entries = build.render(
        "{{toc}}{{header}}{{content}}",
        "guide.html",
        {"title": "Guide"},
        content,
        [],
        [],
        "guide.md",
    )
    ids = ["fit", "fit-2", "fit-3", "fit-4"]
    assert re.findall(r'<h[23] id="([^"]+)"', page) == ids
    assert (
        re.findall(r'href="#([^"]+)"', page) == ids + ids
    )  # Contents, then anchors.
    assert [e["u"] for e in entries] == ["guide.html"] + [
        f"guide.html#{i}" for i in ids
    ]
    assert [e["h"] for e in entries] == ["", "First", "Second", "Fit", "Fit"]
    assert [e["x"] for e in entries] == [
        "Guide Intro",
        "One",
        "Two Card",
        "Three",
        "Four",
    ]


def check_captures():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "examples.json").write_text('[{"id":"demo"}]')
        script = directory / "demo.py"
        script.write_text("print(42)")
        captures.publish(
            script, subprocess.CompletedProcess([], 0, "42\n"), {}
        )
        saved = captures.load_examples(directory)
        assert saved[0]["output"] == "42\n"
        for code, stdout in [(0, " \n"), (1, "partial")]:
            try:
                captures.publish(
                    script, subprocess.CompletedProcess([], code, stdout), {}
                )
            except ValueError:
                assert captures.load_examples(directory) == saved
            else:
                raise AssertionError("Invalid capture accepted")
        for path in (script, directory / "outputs/demo.txt"):
            original = path.read_text()
            path.write_text(original + "\n")
            try:
                captures.load_examples(directory)
            except ValueError:
                path.write_text(original)
            else:
                raise AssertionError(f"Stale capture accepted: {path}")


def check_local_links():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp).resolve()
        page = out / "index.html"
        target = out / "nested/guide/index.html"
        target.parent.mkdir(parents=True)
        target.write_text('<h1 id="fit">Fit</h1>')
        href = "nested/guide/?v=2#fit"
        page.write_text(f'<a href="{href}">Guide</a>')
        assert local_target(page, href) == (target, "fit")
        assert local_target(
            target, rel("nested/guide/index.html", "index.html")
        ) == (page, "")
        assert local_target(page, "//example.org/guide.html") is None
        assert not build.check_links(out)
        target.write_text("<h1>Fit</h1>")
        assert build.check_links(out) == [f"index.html: missing anchor {href}"]


def audit(out):
    check_local_links()
    check_section_links()
    check_captures()
    manifest = json.loads((out / "api-index.json").read_text())
    index = json.loads(
        (out / "search-index.js")
        .read_text()
        .split("=", 1)[1]
        .strip()
        .removesuffix(";")
    )
    targets = {e["u"]: e for e in index}
    assert len(targets) == len(index), "Duplicate search targets"
    pages = {
        f.relative_to(out).as_posix(): f.read_text()
        for f in out.rglob("*.html")
        if f.name != "404.html"
    }
    reachable, pending = set(), ["index.html"]
    while pending:
        path = pending.pop()
        if path in reachable:
            continue
        reachable.add(path)
        body = pages[path]
        assert body.count("<h1") == 1 and "<main " in body, path
        assert path in targets, path
        assert not re.search(
            r"{{(?:link:|gh:|tree:|namespaces|library|root)", body
        ), path
        for href in re.findall(r'href="([^"]+)"', body):
            resolved = local_target(out / path, html.unescape(href))
            if resolved and resolved[0].suffix == ".html":
                pending.append(resolved[0].relative_to(out).as_posix())
    assert not pages.keys() - reachable, pages.keys() - reachable
    expected = {row.name: row for rows in inventory().values() for row in rows}
    assert manifest.keys() == expected.keys(), (
        manifest.keys() ^ expected.keys()
    )
    for name, row in expected.items():
        item = manifest[name]
        target = targets[item["url"]]
        assert target["h"] == name and item["signature"] == row.signature, name
        if row.kind != "module":
            assert " ".join(row.signature.split()) in target["x"], name
        assert item["source"] == f"{row.source}#L{row.line}", name
    for src in build.REPO_ROOT.glob("docs/**/*.md"):
        assert (
            src.relative_to(build.REPO_ROOT).with_suffix(".html").as_posix()
            in pages
        ), src
    evidence()
    known = set(expected) | set(inventory())
    for path in (build.SRC / "pages").glob("*.html"):
        for lang, body in build.CODE_RE.findall(path.read_text()):
            if lang == "python":
                check_calls(html.unescape(body), known)
    for ex in build.load_examples():
        check_calls(ex["code"], known)
        assert (out / ex["path"]).with_suffix(".py").read_text() == ex["code"]
    print("Inventory:", dict(Counter(r.kind for r in expected.values())))
    print(
        f"{len(reachable)} reachable pages; {len(list(snippets()))} curated Python blocks parsed"
    )


def runtime():
    sys.path.insert(0, str(build.REPO_ROOT))
    # Local only: imports JAX, MLX and the native library; never emulate Metal in CI.
    checked = 0
    for name, rows in inventory().items():
        if name == "Returned objects":
            continue
        mod = importlib.import_module(name)
        exports = module(name)[2]
        assert list(getattr(mod, "__all__", exports)) == exports, name
        names = {r.name for r in rows}
        for key in exports:
            obj = getattr(mod, key)
            if inspect.isclass(obj):
                for attr, value in vars(obj).items():
                    # sklearn installs metadata-routing descriptors outside the class body.
                    if (
                        type(value).__module__
                        == "sklearn.utils._metadata_requests"
                    ):
                        continue
                    if not attr.startswith("_"):
                        assert f"{name}.{key}.{attr}" in names, (
                            name,
                            key,
                            attr,
                        )
        for row in rows:
            if (
                row.kind not in ("class", "function", "method")
                or "(" not in row.signature
            ):
                continue
            obj = mod
            for part in row.name[len(name) + 1 :].split("."):
                obj = getattr(obj, part)
            actual = list(inspect.signature(obj).parameters.values())
            if actual and actual[0].name == "self":
                actual.pop(0)
            args = (
                ast.parse(
                    "def f"
                    + row.signature[row.signature.index("(") :]
                    + ":pass"
                )
                .body[0]
                .args
            )
            params = [
                *args.posonlyargs,
                *args.args,
                args.vararg,
                *args.kwonlyargs,
                args.kwarg,
            ]
            assert [p.name for p in actual] == [p.arg for p in params if p], (
                row.name
            )
            checked += 1
    print(f"{checked} runtime signatures matched")
    pages: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        profile = str(Path(tmp) / "profile.json")
        subprocess.run(
            [
                sys.executable,
                "benchmarks/optimize/calibrate_fit.py",
                "--output",
                profile,
                "--models",
                "exponential",
                "--batches",
                "1",
                "--samples",
                "1024",
            ],
            cwd=build.REPO_ROOT,
            check=True,
        )
        for page, snippet in snippets(profile):
            pages.setdefault(page, []).append(snippet)
        # Only --runtime runs trusted repository examples. Blocks on a page share state.
        for page, blocks in pages.items():
            print(f"Running {page}.html", flush=True)
            subprocess.run(
                [sys.executable, "-"],
                input="\n\n".join(blocks),
                text=True,
                cwd=build.REPO_ROOT,
                check=True,
            )
    print("Executed all curated Python blocks")


def browser(out, channel, axe):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        engine = pw.chromium.launch(
            channel=channel if channel != "chromium" else None
        )
        page = engine.new_page(reduced_motion="reduce")
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        for width in (320, 768, 920, 1440):
            page.set_viewport_size({"width": width, "height": 800})
            paths = [
                "index.html",
                "api.html",
                "benchmarks.html",
                "reference/metalsci.html",
                "docs/features/core/TENSORS.html",
                "examples/projection.html",
            ]
            if axe and width in (320, 1440):
                paths = sorted(
                    f.relative_to(out).as_posix() for f in out.rglob("*.html")
                )
            for path in paths:
                page.goto((out / path).as_uri())
                page.evaluate("document.fonts.ready")
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                ), (
                    width,
                    path,
                )
                assert page.locator("img:not([alt])").count() == 0, path
                if axe and width in (320, 1440):
                    page.add_script_tag(path=str(axe))
                    violations = page.evaluate(
                        "async () => (await axe.run()).violations.map(v => [v.id, v.nodes[0].target])"
                    )
                    assert not violations, (path, width, violations)
            page.goto((out / "examples/projection.html").as_uri())
            if width <= 900:
                page.click(".menu-btn")
                assert page.locator("#sidebar a:focus").count() == 1
                page.keyboard.press("Escape")
                assert page.locator(".menu-btn:focus").count() == 1
            page.keyboard.press("/")
            for term, target in [
                ("ms.tensor", "metalsci.tensor"),
                ("compile_pointwise", "metalsci.compile_pointwise"),
                ("ms.linalg.batched_lu", "metalsci.linalg.batched_lu"),
            ]:
                page.fill("#search-input", term)
                page.wait_for_selector("#sr-0")
                assert target in page.locator("#sr-0").inner_text(), term
            page.keyboard.press("Enter")
            page.wait_for_url(
                "**/reference/metalsci.linalg.html#metalsci-linalg-batched_lu"
            )
            page.click(".theme-btn")
            assert page.locator("html").get_attribute("data-theme") in (
                "light",
                "dark",
            )
        no_js = engine.new_page(
            java_script_enabled=False, viewport={"width": 375, "height": 800}
        )
        no_js.goto((out / "index.html").as_uri())
        assert no_js.locator("#sidebar").is_visible()
        assert no_js.locator(".search-btn").is_hidden()
        engine.close()
        assert not errors, errors
        print(
            "Browser: responsive layouts, navigation, search, keyboard and theme passed"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--runtime", action="store_true")
    parser.add_argument("--browser", nargs="?", const="chromium")
    parser.add_argument(
        "--axe", type=Path, help="Local axe-core script for browser audits"
    )
    opts = parser.parse_args()
    directory = opts.site.resolve()
    audit(directory)
    if opts.axe and not opts.browser:
        parser.error("--axe requires --browser")
    if opts.runtime:
        runtime()
    if opts.browser:
        browser(directory, opts.browser, opts.axe)
