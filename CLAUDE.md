# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Python 3.11 project, code and docstrings written in French. Industrial defect detection on MVTec AD with a Gradio UI.
There is no `pyproject.toml`, test suite or linter yet. Run the app with `src/` on `PYTHONPATH`:
`python -m app.app` (port 7860), or `gradio dev.py --demo-name demo` for auto-reload. `INSPECTOR_FAKE=1` registers
fake, reproducible detectors so the UI works without a GPU or weights.

## Architecture

- `src/inspector/core/`: `Result` (standard detector output), the detector registry and the `Detector` protocol
  (`load` / `unload` / `predict`), and the fake detectors.
- `src/inspector/pipeline/graph.py`: JSON pipeline graph (schema v1) and its executor. `infer()` loads, predicts, then
  unloads a model to free VRAM; every tab goes through it.
- `app/`: Gradio UI. `bootstrap.py` registers detectors at startup, `common.py` holds the shared rendering helpers, and
  `tabs/` holds one module per tab. The Benchmark tab only reads `results/benchmark.json`.

## Documentation

Generated with Doxygen from `src/inspector/` and `app/`, with `docs/mainpage.md` as the home page (see `Doxyfile`).

- Build locally: `doxygen Doxyfile`, then open `docs/html/index.html` (`docs/html/` is gitignored). Graphviz (`dot`) is
  needed for the class diagrams.
- CI: `.github/workflows/docs.yml` builds it and deploys it to GitHub Pages on every push to `main` that touches `src/`,
  `app/`, `docs/`, `Doxyfile` or the workflow, and can also be run manually. Doxygen warnings show up in the job log as
  a `::warning::` annotation; they do not fail the build. The repo needs Settings > Pages > Source = "GitHub Actions".
- `HIDE_UNDOC_MEMBERS = YES`: a function, class or module without a docstring does not appear in the docs. Give every
  new public element a docstring, and check the workflow warnings for undocumented ones.
- Docstring style: a plain `"""..."""` docstring is shown verbatim. For formatted docs, start it with `"""!` and use
  `@param`, `@return` and `@throws`. Document attributes with a `##` comment on the line above.
- When adding a module or changing the architecture, update `docs/mainpage.md` along with this file.
