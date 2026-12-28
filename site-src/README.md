# Documentation site

Static HTML/CSS/JS built with Python 3.12 and markdown-it-py. No client-side
framework, no external fonts or CDNs.

```bash
python3 -m pip install -r site-src/requirements.txt
python3 site-src/build.py                         # -> /tmp/metalsci-site
python3 site-src/check.py /tmp/metalsci-site
python3 -m http.server -d /tmp/metalsci-site 8000  # or open index.html directly
```

The build fails on a broken internal link or anchor, on a GitHub link to a file
git does not track, and on an example without a captured output.

## Coverage rules

The builder reads public modules from the Python source tree, without importing Metal or optional integrations. Explicit export lists define the API. For modules without one, local public definitions and constants are included. Each public alias, method, property and data field has a stable search target. Returned objects are listed separately. Edit Python docstrings for usage notes. Short descriptions for otherwise undocumented members live in `reference.py`. The downloadable `api-index.json` maps qualified names to signatures, URLs and source lines.

All guides under `docs/`, the contributor guide and kernel README are rendered from Markdown. Local guide links stay on site. `captures.py` verifies output before replacing an example capture and checks it again during the build. The generator checks the schema, anchor uniqueness, script and output digests and index coverage. On a development Mac with all integrations, run `.venv/bin/python site-src/check.py /tmp/metalsci-site --runtime` to compare exported objects and execute every curated Python block, including the JAX FFI, MLX and NIST examples. Use a development build with MLX, scikit-learn 1.6 or newer and tifffile installed. The optical example downloads a checksum-verified dataset if not already cached. Fit calibration writes to a temporary directory. Browser checks use Playwright with Chromium; pass `--browser` (or `--browser chrome` for installed Chrome).

To reproduce the hosted checks, use Python 3.12 in a virtual environment with the requirements above:

```bash
python tools/quality/generate_ops.py --check
python tools/quality/api_reference.py --check --portable
python -m pip install playwright==1.58.0
python -m playwright install chromium
audit=$(mktemp -d)
npm install --prefix "$audit" axe-core@4.10.3
python site-src/check.py /tmp/metalsci-site --browser --axe "$audit/node_modules/axe-core/axe.min.js"
```

The browser gate audits every page at narrow and wide viewports and exercises search, keyboard controls and intermediate widths on representative pages. Static checks compare the benchmark table ratios with displayed measurements allowing for rounding; they do not establish new performance results. The portable check rebuilds the entire reference, including host and resident backends, from source and `schema/operators.csv` without importing Metal. Run `python tools/quality/api_reference.py --portable` to regenerate `docs/API.md` and `python tools/quality/api_reference.py --check` on a development Mac to compare it with the installed registry.

## Layout

| Path | Contents |
|---|---|
| `pages/*.html` | Page bodies with a `<!--meta {"title", "section", "description"} -->` header |
| `templates/layout.html` | Shared shell: top bar, sidebar, TOC, search dialog |
| `templates/404.html` | Self-contained 404 (served at any depth, so no relative URLs) |
| `examples/*.py` | Downloadable example scripts, copied verbatim into the site |
| `examples/examples.json` | Example titles, summaries and "how to read it" notes |
| `examples/outputs/` | Real stdout and environment for each example, from `capture.py` |
| `assets/` | `style.css`, `app.js` (theme, nav, copy, search), icons |
| `build.py` / `capture.py` | Generator and output capture |

Helpers inside pages: `{{link:install.html}}` (relative link to another page),
`{{gh:docs/README.md}}` / `{{tree:benchmarks}}` (GitHub blob/tree URL on `main`),
`{{root}}`, `{{repo}}`. A `<pre><code class="language-python|bash|text">` block
is highlighted at build time. An `<h3 class="no-toc">` stays out of the TOC.

## Examples never fake execution

Expected outputs are verbatim captures from running the scripts on Apple Silicon.
After changing an example or the library, re-capture on a Mac with the native
build:

```bash
.venv/bin/python site-src/capture.py                 # all
.venv/bin/python site-src/capture.py fit_gaussians   # one
```

A failing script keeps its previous capture and makes `capture.py` exit nonzero.

## Deployment

`.github/workflows/docs.yml` builds on pull requests and deploys to GitHub
Pages on pushes to `main`. Enable it once under Settings → Pages → Source:
GitHub Actions. The site uses only relative URLs, so it works at
`https://<user>.github.io/MetalSci/`.
