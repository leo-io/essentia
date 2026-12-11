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

## This fork (leo-io/essentia): loop extractor and local setup

This is a personal fork of MTG/essentia. Branch flow: `feat/*` → `dev` → `master`. All of these are pushed to `origin` (leo-io/essentia). `master` is upstream MTG `master` plus a merge of MTG's own WIP branch `timbral-models` (by ffont), which adds the `Brightness` algorithm (`src/algorithms/timbre/`), so the library code is **not** identical to upstream. On 2026-12-11, `loop-extractor` (which adds `extract_music_loops.py`) was merged into `master`. `dev` was then reset to `master`, and `feat/loop-extractor-improvements` was branched from `dev` for further loop-extractor work.

**Essentia is compiled from this repo** (2026-12-11, branch `loop-extractor`) and installed into the venv **`~/.venvs/essentia`** (system Python 3.14, uv-created; it also has numpy, pyyaml, six, setuptools and mutagen). Use `~/.venvs/essentia/bin/python` for anything that imports `essentia`. No prebuilt `essentia-tensorflow` wheel is used any more. The old `~/code/Essentia-to-Metadata` app and its venv were deleted.

- Install layout (prefix `~/.venvs/essentia`): `lib/libessentia.so`, Python package in `lib/python3.14/site-packages/essentia`, 57 C++ extractors in `bin/` (e.g. `essentia_streaming_extractor_music`), and the Vamp plugin in `lib/vamp/`. Vamp hosts don't look there by default: add it to `VAMP_PATH`. RPATHs are baked in, so no `LD_LIBRARY_PATH` is needed.
- Backends live outside apt, in `~/.local/opt`: **libtensorflow 2.18.0 CPU** (`~/.local/opt/libtensorflow`, from `storage.googleapis.com/tensorflow/versions/2.18.0/libtensorflow-cpu-linux-x86_64.tar.gz`) and **onnxruntime 1.32.0** (`~/.local/opt/onnxruntime`, GitHub release tarball). Each has a hand-written `lib/pkgconfig/*.pc` with an rpath.
- Rebuild after changing C++ (about 8.5 min at `-j4`; then `waf install`, which takes about 1 s):
  ```bash
  export PATH=$HOME/.venvs/essentia/bin:$PATH \
    PKG_CONFIG_PATH=$HOME/.local/opt/libtensorflow/lib/pkgconfig:$HOME/.local/opt/onnxruntime/lib/pkgconfig \
    LINKFLAGS="-Wl,-rpath,$HOME/.venvs/essentia/lib"
  python waf configure --prefix=$HOME/.venvs/essentia --std=c++17 --with-python --with-examples --with-vamp --with-tensorflow --with-onnx
  python waf -j4 && python waf install
  ```
  Use the venv's `python` (it needs `setuptools`, because `src/examples/wscript` imports `distutils`). `--std=c++17` is needed for the onnxruntime 1.32 headers.
- The build has 264 `standard` algorithms, including **`Brightness`, `OnnxPredict`, every TensorFlow algorithm and `Chromaprinter`**. Gaia2 is not built (`GaiaTransform`, `MusicExtractorSVM`; building it needs MTG/gaia 2.4.7 + `qtbase5-dev`). No Gaia SVM `.history` models exist, so `MusicExtractor` high-level output is empty.
- Verified on 2026-12-11 with real tracks: EffNet embeddings and heads (genre_discogs400, mood_party), MusiCNN, MAEST-10s, TempoCNN, RhythmExtractor2013, KeyExtractor, Brightness, Chromaprinter and `essentia_streaming_extractor_music` all work. `Brightness` takes the **raw mono signal** (whole clip), not a spectrum. Passing a spectrum frame throws `std::bad_alloc`.
- Test submodules are still not initialized, so the unit tests have not been run.

### `extract_music_loops.py` (repo root)

Builds seamless sample loops from full songs. The module docstring documents the pipeline. It uses no TF models. In short:
- beat_this downbeats give the bar grid. The fallback is `RhythmExtractor2013` ticks, with the downbeat phase taken from `BeatsLoudness`.
- Bars are used only if the next downbeat is exactly 4 beats later and the beats are regular (4/4 assumed).
- Bar-synchronous HPCP and timbre features give a bar self-similarity matrix and Foote novelty, which align loops to phrases.
- A 3-band onset envelope (hop 64 = 1.45 ms) gives the true loop period. It is also a quality gate (`--min-repetition`).
- MMR picks diverse, non-overlapping loops.
- Key: the **filename and the `smpl`/`acid` root note use the whole-track key**. Each loop's own key goes only to the manifest (`loop_key`). It decides `nokey`: loops whose own key strength is below `--min-key-strength` (usually drum breaks) are tagged `nokey`.

```bash
./extract_music_loops.py <songs-dir> -o <out-dir> --top-n 6 --audition-reps 2 --workers 3
```

- The shebang already points at the Essentia venv. Defaults: `--top-n 3`, `--beats 8 16 32`, 24-bit, no normalization, and `--workers` = min(4, cores/2), which is **4 here**. Pass `--workers 3` explicitly.
- The docstring's example input `apps/loop-extractor/songs` **no longer exists**. The last run (25 songs) is in `apps/loop-extractor/extract_v2/extracted loops v2/` (with `beats/` and `loops_manifest.json`). An older run is in `extract_v2/extracted loops/`. The same songs are in `~/code/audio/music/_inbox/` (190 files). `apps/loop-extractor/` is gitignored.
- beat_this runs as a **subprocess** (`~/code/beat_this/.venv/bin/beat_this`, override with `--beat-this-cmd`), never imported. That install is the **leo-io/beat_this fork**. Its `--clean` (on by default) does the strict-4/4 fix and QC gate and writes `<stem>.qc.json`. The script also passes `--gpu=-1 --qc-report …`, and `--qc-report` is fork-only, so upstream CPJKU beat_this would fail and every track would use the Essentia grid.
- Beat maps are cached as `<beats-dir>/<stem>.beats` (TSV: time, beat number; 1 = downbeat) plus `.qc.json`. `--beats-dir` defaults to `<output>/beats`. A `<song>.beats` sidecar next to the audio is copied in and reused. If beat_this can't decode a file, it is retried through an ffmpeg 22.05 kHz mono WAV. `--retrack-beats` re-runs beat_this, but a failed re-track silently keeps the old `.beats` file. `--no-beat-this` uses the Essentia grid only.
- Output files are named `<sanitized stem>__<bpm, 1 decimal>bpm_<key|nokey>_<beats>b_loop<N>.wav`, with keys like `Am` or `Cs` (`#` → `s`). With `--audition-reps N` (N ≥ 2), `previews/<name>__xN_preview.wav` files are also written. `loops_manifest.json` is always written (path set by `--manifest`).
- RAM (~7.6 GB machine): each worker holds the full track as stereo float32 at its native rate, a mono 44.1 kHz copy, and the onset envelope. beat_this runs first, on its own, before the workers start.

### Pretrained models (`~/essentia_models`)

Downloaded from https://essentia.upf.edu/models. Each model is a `.pb` file, and all but `discogs-effnet-bs64-1` have a `.json` file (`.inference.sample_rate`, `.inference.algorithm`, `.schema.inputs/outputs`). Read the JSON instead of guessing node names. The settings below were tested against the wheel on 2026-12-09.

- **Embeddings (16 kHz):**
  - `discogs-effnet-bs64-1`: `TensorflowPredictEffnetDiscogs`. `output="PartitionedCall:1"` gives 1280-d embeddings, and the default `PartitionedCall` gives 400 Discogs-style activations directly. Needs ≥~2 s of audio.
  - `msd-musicnn-1`: `TensorflowPredictMusiCNN`. `output="model/dense/BiasAdd"` gives 200-d embeddings. Needs ≥3 s.
  - Below these lengths both **return an empty list** instead of raising, which matters for short loops: an 8-beat loop above 160 BPM is shorter than 3 s.
- **Heads (`TensorflowPredict2D`).** Its default `output` is `model/Sigmoid`, which **does not exist in most heads**. Set the nodes per head:

  | Heads | `input` | `output` |
  |---|---|---|
  | mtg_jamendo_{genre,instrument,moodtheme,top50tags}, mtt | default `model/Placeholder` | default `model/Sigmoid` |
  | mood_{aggressive,happy,party,relaxed,sad,acoustic,electronic}, danceability, timbre, tonal_atonal, voice_instrumental, nsynth_{instrument,acoustic_electronic,bright_dark,reverb}, genre_electronic (ambient/dnb/house/techno/trance), gender (female/male) | default | `model/Softmax` |
  | approachability_regression, engagement_regression, deam-msd-musicnn-2 (valence, arousal) | default | `model/Identity` |
  | genre_discogs400 | `serving_default_model_Placeholder` | `PartitionedCall:0` |
  | fs_loop_ds-msd-musicnn-1 (bass/chords/fx/melody/percussion), moods_mirex-msd-musicnn-1 (5 MIREX mood clusters) | `serving_default_model_Placeholder` | `PartitionedCall` |

  `deam`, `fs_loop_ds` and `moods_mirex` take musicnn embeddings. All the others take effnet embeddings. Class order is in each JSON's `.classes`; for example, `mood_party` is `[non_party, party]` and `nsynth_reverb` is `[wet, dry]`.
- **Standalone models:**
  - `discogs-maest-30s-pw-2`: `TensorflowPredictMAEST`, predictions at `PartitionedCall/Identity_13`, shape (1,1,1,400). Under 30 s it **raises** "input signal is too short". The graph is 348 MB.
  - `discogs-maest-10s-pw-2`: same algorithm, output node and 400 classes, but it needs only ≥10 s (raises below that, e.g. at 9 s). It gives one row per ~10 s window: 30 s → shape (3,1,1,400). A 4-bar loop at 124 BPM is only 7.7 s, so tile seamless loops to ≥10 s first. The separate head `genre_discogs400-discogs-maest-10s-pw-1` is redundant and does not load with this model (it expects 560 frames, the model makes 626), so it was not kept.
  - `deeptemp-k16-3` / `deepsquare-k16-3`: `TempoCNN`, 11025 Hz. Under ~12 s it **silently returns 0 BPM**.
  - `crepe-full-1`: `PitchCREPE`, 16 kHz, slow on CPU.
  - `audioset-yamnet-1`: `TensorflowPredictVGGish`, `input="melspectrogram"`, `output="activations"`.
  - `fsd-sinet-vgg42-tlpf_aps-1`: `TensorflowPredictFSDSINet`, 22050 Hz.
