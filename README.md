Essentia
========
[![Build wheels status](https://github.com/MTG/essentia/actions/workflows/build-wheels-cibuildwheel.yml/badge.svg)](https://github.com/MTG/essentia/actions/workflows/build-wheels-cibuildwheel.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![PyPI downloads: essentia](https://img.shields.io/pypi/dm/essentia.svg?label=PyPI%20downloads:%20essentia)](https://pypi.org/project/essentia/)
[![PyPI downloads: essentia-tensorflow](https://img.shields.io/pypi/dm/essentia-tensorflow.svg?label=PyPI%20downloads:%20essentia-tensorflow)](https://pypi.org/project/essentia-tensorflow/)


Essentia is an open-source C++ library for audio analysis and audio-based music information retrieval released under the Affero GPLv3 license. It contains an extensive collection of reusable algorithms which implement audio input/output functionality, standard digital signal processing blocks, statistical characterization of data, and a large set of spectral, temporal, tonal and high-level music descriptors. The library is also wrapped in Python and includes a number of predefined executable extractors for the available music descriptors, which facilitates its use for fast prototyping and allows setting up research experiments very rapidly. Furthermore, it includes a Vamp plugin to be used with Sonic Visualiser for visualization purposes. Essentia is designed with a focus on the robustness of the provided music descriptors and is optimized in terms of the computational cost of the algorithms. The provided functionality, specifically the music descriptors included in-the-box and signal processing algorithms, is easily expandable and allows for both research experiments and development of large-scale industrial applications.

Documentation online: http://essentia.upf.edu


About this fork
---------------

This fork ([leo-io/essentia](https://github.com/leo-io/essentia)) adds music-production tooling on top of the Essentia Python API. The library code is upstream [MTG/essentia](https://github.com/MTG/essentia) `master` plus a merge of MTG's WIP `timbral-models` branch, which adds the `Brightness` algorithm (`src/algorithms/timbre/`).

### Seamless loop extractor (`extract_music_loops.py`)

Turns full songs into a library of bar-aligned, seamlessly looping WAV samples:

- **Bar grid:** downbeats from [beat_this](https://github.com/CPJKU/beat_this) (cached as `.beats` files and tracked on CPU automatically). If that fails, Essentia's `RhythmExtractor2013` is used.
- **Structure-aware candidates:** loops of 2, 4 or 8 bars that start on a downbeat. A bar self-similarity matrix and Foote novelty curve, built from tuning-corrected HPCP and MFCC/mel features, favour loops that start on phrase boundaries and don't cross section changes.
- **Loopability scoring:** harmony and timbre repetition, seam similarity, and a multi-band onset-envelope repetition (1.45 ms resolution) that also gives the exact loop period.
- **Diverse selection:** maximal marginal relevance (MMR) keeps the chosen loops from repeating each other, and a quality gate drops loops that don't repeat cleanly.
- **Per-loop key:** detected with `KeyExtractor` (profile `bgate` by default). Loops with weak tonality, such as drum breaks, are tagged `nokey`.
- **Output:** cuts snapped to onsets and zero-crossings with a wrap-around crossfade. Files are 16/24-bit or 32-bit float WAV with `smpl` and `acid` loop chunks, so samplers and DAWs loop them directly. Loops can optionally be normalized to a peak level or LUFS target, rendered as repeated preview files, and listed in a JSON manifest.

Requirements: Essentia's Python bindings built from this repo (`./waf configure --with-python [--with-tensorflow]`, then `./waf` and `./waf install`) and numpy. The loop extractor uses no TensorFlow models, so the `essentia` or `essentia-tensorflow` PyPI wheels also work, but they lack `Brightness`. Optional: a beat_this install (CLI path set with `--beat-this-cmd`), and the `ffmpeg` CLI, which converts files beat_this can't decode to WAV so it can retry them.

```bash
python extract_music_loops.py songs/ -o loops/ --top-n 6 --audition-reps 2 --workers 3
python extract_music_loops.py --help   # all options (loop lengths, normalization, key profile, beat maps, ...)
```

Output files are named `<song>__<bpm>bpm_<key>_<beats>b_loop<N>.wav`, plus a `loops_manifest.json` with the config, beat-map stats and per-loop scores.

### Pretrained models

The tooling and analysis in this fork use the [Essentia pretrained models](https://essentia.upf.edu/models.html) with Essentia built from this repo with `--with-tensorflow` (TensorFlow C library 2.18). These have been tested with it:

| Task | Models |
|---|---|
| Embeddings | `discogs-effnet-bs64-1`, `msd-musicnn-1` |
| Genre / style | `genre_discogs400`, `discogs-maest-30s-pw-2` (needs ≥30 s audio), `mtg_jamendo_genre` |
| Mood / tags | `mood_{aggressive,happy,party,relaxed,sad,acoustic,electronic}`, `mtg_jamendo_moodtheme`, `mtg_jamendo_top50tags`, `mtt`, `deam` (arousal/valence) |
| Instruments / timbre | `mtg_jamendo_instrument`, `nsynth_instrument`, `nsynth_acoustic_electronic`, `timbre`, `tonal_atonal`, `voice_instrumental` |
| Loops | `fs_loop_ds` (loop role: bass / chords / fx / melody / percussion) |
| Track-level scores | `danceability`, `approachability`, `engagement` |
| Tempo / pitch | TempoCNN `deeptemp-k16-3` and `deepsquare-k16-3` (need ≥12 s audio), CREPE `crepe-full-1` |
| Sound events | `audioset-yamnet-1`, `fsd-sinet-vgg42-tlpf_aps-1` |

Each model's `.json` metadata lists the sample rate and the input/output node names to pass to the matching `TensorflowPredict*` algorithm.


Installation
------------

The library is cross-platform and currently supports Linux, macOS, Windows, iOS and Android systems. Read installation instructions:
-  http://essentia.upf.edu/documentation/installing.html 
-  [doc/sphinxdoc/installing.rst](doc/sphinxdoc/installing.rst)

Install from master for the latest updates.

To use in Python (Linux `x86_64`, `i686`): `pip install essentia` or `pip install essentia-tensorflow`.

Docker images: https://hub.docker.com/r/mtgupf/essentia/


You can download and use prebuilt static binaries for a number of Essentia's command-line music extractors instead of installing the complete library
- [doc/sphinxdoc/extractors_out_of_box.rst](doc/sphinxdoc/extractors_out_of_box.rst)


Quick start
-----------

Quick start using Python:
- http://essentia.upf.edu/documentation/essentia_python_tutorial.html
- [Jupyter Notebook Essentia tutorial](/src/examples/python/essentia_python_tutorial.ipynb)

Command-line tools to compute common music descriptors:
- [doc/sphinxdoc/extractors_out_of_box.rst](doc/sphinxdoc/extractors_out_of_box.rst)


Asking for help
---------------

[Read frequently asked questions](FAQ.md).

[Create an issue on github](https://github.com/MTG/essentia/issues) or [open a new discussion](https://github.com/MTG/essentia/discussions) if your question was not answered before.


Versions
--------

Official releases: https://github.com/MTG/essentia/releases

Github branches:
- [master](https://github.com/MTG/essentia/tree/master): latest updates; if you got any problem, try it first.

If you use example extractors (located in src/examples), or your own code employing Essentia algorithms to compute descriptors, you should be aware of possible incompatibilities when using different versions of Essentia.

How to contribute
-----------------
We are more than happy to collaborate and receive your contributions to Essentia. The best practice of submitting your code is by creating pull requests to [our GitHub repository](https://github.com/MTG/essentia) following our contribution policy. By submitting your code you authorize that it complies with the Developer's Certificate of Origin. For more details see: http://essentia.upf.edu/documentation/contribute.html

You are also more than welcome to [suggest any improvements](https://github.com/MTG/essentia/issues/254), including proposals for new algorithms, etc.

