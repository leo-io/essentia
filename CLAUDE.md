# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Essentia is a C++ library (AGPLv3) for audio analysis and music information retrieval, with Python bindings, command-line extractors (`src/examples`), and an optional Vamp plugin. Full docs: http://essentia.upf.edu (sources in `doc/sphinxdoc`, e.g. `doc/sphinxdoc/installing.rst`).

## Build (waf)

The build system is waf (`./waf`, configured by `wscript` and `src/wscript`). Run from the repo root; output goes to `build/`.

```bash
python3 waf configure --with-python --with-cpptests --with-examples   # add --mode=debug for debug builds
python3 waf          # build
python3 waf install  # install lib, headers, python package
```

Useful configure options:
- `--with-tensorflow`, `--with-onnx`, `--with-gaia`, `--with-vamp`: optional backends (algorithms needing them are skipped if absent)
- `--with-example=name1,name2`: build only selected examples (no `.cpp` suffix)
- `--include-algos=A,B` / `--ignore-algos=A,B`: restrict which algorithms are compiled
- `--lightweight=<deps>`: build with only the listed dependencies (empty = none)
- `--fft=FFTW|KISS|ACCELERATE`, `--std=c++14` (default), `--build-static`, `--static-dependencies`, `--only-python`
- Cross-compilation: `--cross-compile-mingw32`, `--cross-compile-android`, `--cross-compile-ios`, `--emscripten`

`configure` prints which algorithms are being ignored because of missing dependencies — check that output when an algorithm is unexpectedly unavailable.

Python wheels are built via `setup.py`/`pyproject.toml` (which call waf) and `cibuildwheel.toml` / `cibuildwheel-tensorflow.toml` (the `essentia-tensorflow` package; project name set via `ESSENTIA_PROJECT_NAME`).

## Tests

Test audio and models are git submodules: `git submodule update --init test/audio test/models`.

```bash
python3 waf run_python_tests            # all Python unit tests (needs --with-python build)
python3 waf run_tests                   # C++ gtest suite in test/src/basetest (needs --with-cpptests)
python3 waf run_model_scripts_tests     # tests for model scripts (test/src/modelstests)
```

`run_python_tests` copies `src/python/essentia` plus the built `_essentia*.so` into `build/python/` and runs `test/src/unittests/all_tests.py`. To run specific tests without rerunning waf (after one `run_python_tests` so `build/python` exists):

```bash
PYTHONPATH=build/python python3 test/src/unittests/all_tests.py energyband      # by name (test_<name>.py)
PYTHONPATH=build/python python3 test/src/unittests/all_tests.py -energyband     # '-' prefix excludes
```

Each test suite runs twice: normally and again with compute/reset/compute semantics, so algorithms must behave identically after `reset()`. Test files live at `test/src/unittests/<category>/test_<algoname>.py`, subclass `TestCase` from `essentia_test`, and must end with `suite = allTests(TestClass)`. Test data paths come from `testdata.audio_dir` / `testdata.models_dir`.

## Architecture

- **`src/essentia/`** — core framework: `Algorithm`/`Configurable` base classes, `Parameter`, `Pool` (descriptor storage), `AlgorithmFactory`, types. Two execution paradigms:
  - `essentia::standard` — imperative: `configure()` then `compute()` on explicitly bound inputs/outputs.
  - `essentia::streaming` — dataflow network of `Source`/`Sink` connectors with buffers (`streaming/`), executed by the scheduler (`scheduler/network.cpp`). `streaming/algorithms/` holds framework-level streaming nodes (VectorInput, PoolStorage, FileOutput, …).
- **`src/algorithms/<category>/`** — all algorithms, one `.h`/`.cpp` pair each. Typical pattern (see `spectral/energyband.h`): a `standard::X : Algorithm` declaring inputs/outputs in the constructor and parameters in `declareParameters()`, with `name`, `category`, `description` static strings in the `.cpp`; plus a `streaming::X : StreamingAlgorithmWrapper` that wraps the standard one via `declareAlgorithm("X")`. Some algorithms are natively streaming or composite (`StreamingAlgorithmComposite`).
- **Registration is generated**: `src/wscript` → `buildRegFile` uses `utils/algorithms_info.py` to scan algorithm headers for `namespace standard`/`namespace streaming` classes and generate the factory registration file and `src/version.h`. A new algorithm only needs its header/source in a category directory — no manual registration — but the header must follow the namespace/class conventions so the scanner finds it.
- **`src/python/`** — C++ extension `_essentia` (`essentia.cpp`, `pyalgorithm.cpp`, `pystreamingalgorithm.cpp`, type conversions in `pytypes/`) plus the pure-Python package `src/python/essentia/`. `standard.py`/`streaming.py` dynamically create Python classes for every registered algorithm, so new C++ algorithms appear in Python automatically after rebuilding.
- **`src/examples/`** — C++ command-line extractors (e.g. music/freesound extractors, whose descriptor-set implementations live in `src/essentia/utils/extractor_*`) and Python examples.
- **`src/3rdparty/`** — vendored libraries (spline, nnls, cephes, kiss fft, etc.); some are only compiled when the algorithms needing them are enabled.
- **`packaging/`** — scripts for building static 3rd-party dependencies (Debian, win32, macOS) used by `--static-dependencies`.
- **`doc/`** — Sphinx + Doxygen docs; `python3 waf doc` builds them (requires a Python-enabled build). Algorithm reference pages are generated from the `description` strings and declared parameters, so keep those accurate.
