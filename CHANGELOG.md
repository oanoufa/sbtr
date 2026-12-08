# Changelog

## Upcoming
### Changed
- Updated Dockerfile and gh actions. Pinned versions of MAFFT, python 3.11 and uv. Previously everything was downloaded again if the Readme had changed, now only if the lock file changes.

## 0.6.19
### Changed
- Cleaned some printed texts.

## 0.6.18
### Added
- Added `--verbose` to reduce the amount of output printed in regular runs.
- Added `g` to `--wto` to print and save the global summary.

## 0.6.17
### Added
- Timing the model loading in the performance report.
- Added `--reference` to select the MAFFT alignment: `fast` (default, full alignment clustered at 0.8 identity), `full`, or a custom FASTA/FASTA.GZ alignment with matching columns. This `fast` alignment makes the alignment step much faster.

## 0.6.16
### Added
- .dockerignore file added to avoid copying unnecessary files to the container image.

## 0.6.15
### Added
- Added an automatic cleanup of the generated files when run exits with an error.
### Changed
- Changed the huggingface repo name to `oanoufa/sbtr_ntv3` instead of `oanoufa/sbtr_ntv3_650M` to reflect the new version of NTv3 used.

## 0.6.14
### Changed
- Reordered downloads in the Dockerfile to avoid downloading all the dependencies again when pulling a new version of sbtr.
- Reordered imports in cli.py and config.py to reduce startup time and avoid unnecessary imports when running sbtr with `--help`.

## 0.6.13
### Fixed
- cli.py was still using MODEL_REVISION instead of HF_REVISION in some places.

## 0.6.12
### Changed
- Container now downloads the latest tag of sbtr.

## 0.6.11
### Changed
- Now using two separate revisions for the HF repository and the GitHub repository. The HF revision is pinned to the first two digits of the version number (e.g., 1.2.3 -> 1.2) while the GitHub revision is pinned to the full version number (e.g., 1.2.3 -> 1.2.3). This allows for more flexibility in updating the code while keeping the same model weights.
- The container image now downloads the latest release of sbtr from GitHub instead of a pinned version.

## 0.6.1
### Fixed
- Fixed container image which didn't include the latest version of sbtr.

## 0.6.0
### Changed
- Package renamed `python_scripts` --> `sbtr` (src layout). Run with `sbtr ...` or `python -m sbtr ...`; `python python_scripts/sbtr.py` no longer exists.
- Alignment and mapout outputs are named from `--tag` (`<tag>_ali.fasta`, `<tag>_mapout.txt`) instead of the input file stem.
- `skipped_<tag>.csv` and `id_mapping_<tag>.csv` are always written, even when empty.
- The reference FASTA is decompressed into a per-run temporary directory; the install directory is never written to.
- Reference data is resolved relative to the package and shipped as package data.
- Dependencies trimmed to what inference imports; training and preprocessing libraries moved to the optional extras `train` and `preprocessing`.
- Updated the backbone to the latest release of Nucleotide Transformer v3 (InstaDeepAI/NTv3_pretrained).
- Updated the readme example.
### Added
- `--model`, `--revision`, `--backbone` (Hub or local model, offline use), `--version`, and `sbtr-fetch-model` to download files once for offline runs.
- Model and backbone revisions are pinned.
- New output: performance report `performance_<tag>.txt` with timing and memory usage.
- Added CITATION.cff file.
### Fixed
- Missing `AlignIO` import for PHYLIP, NEXUS and CLUSTAL inputs (#5).
- No CUDA autocast or `pin_memory` warnings when running on CPU.
- `--no_decoder` left `post_loss_masks_<tag>.npy` in the output directory.

## 0.5.0
### Changed
- `--wto a` now outputs the MAFFT alignment; attention masks moved to `m`.
- Reinstated impossibility to recombine between sub-subtypes A.
- Renamed AE to E and A5U to A5.
- Labeling E sequences with A1 and E with uncertainty around the E segments.
- Labeling A5 sequences with A5 and loss masked in the U segments.

### Added
- `--wto c` (MAFFT compact mapout) and `--no_decoder`.

## 0.4.0
### Changed
- Updated LANL alignments and sequences to their most recent version.

## 0.3.0
### Changed
- Trimming LTR before processing and adding them back at the end.
- Reference alignment of len 10240 now.
- Changed evolution model to GTR F I R10 instead of free rates.

## 0.2.0
### Changed
- Added more layers on the classification head: now composed of 2 dense layers and a dilated convolutional layer.

## 0.1.0
### Changed
- Removed Hugging face data repository (now data is compressed enough to be part of the package).
### Added
- First usable version of sbtr.