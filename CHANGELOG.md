# Changelog

Changes in each JOLT release. Details are in the pull requests linked from each release on GitHub.

## [v0.1.0] — not yet released

### Added
- `finetune --select` chooses which model `detect_2d` uses (default: the average of the last epochs).
- `jolt import --warp_settings` records the WarpTools settings file of the tomograms.
- `jolt import --xf_path` or `--xml_path` chooses the starting alignment; with `--xml_path` it is read from the Warp
  XMLs (e.g. after Warp, M or MissAlignment).
- `joint_optimize --write_xml` writes the refined alignment into copies of the Warp XMLs.
- A warning when the Warp XMLs hold local alignments, which are not fully supported yet.
- `joint_optimize --init_ba sinkhorn` starts bundle adjustment from Sinkhorn tracklets (the original JOLT
  initialization) instead of MLESAC. `--short_tilts` and `--off_axis_tilt_centers` set its tilt windows (e.g. for coarse
  tilt steps), and `--cosine_stretch` improves matching far from the tilt axis.

### Changed
- `jolt import --xml_path` now also takes the alignment from those XMLs (it used to locate them only).
- `joint_optimize --search_radius` (12 px) replaces `--mlesac_search_radius`, `--match_distance` and
  `--fom_search_radius`; the figure of merit now uses 12 px instead of 10.
- `joint_optimize` now refines against the nearest pick by default (`--ba_loss nearest`); `--ba_loss evidence` selects
  the mixture loss.
- New `finetune` defaults (12 x 1000 steps, 64 units, learning rate 2e-4, tilts within 30 degrees), and training
  is faster on densely labeled data.

### Fixed
- Warp output frame: particles were off in z by about half the tomogram when the Warp XML held a placeholder
  thickness (for example after `ts_import_alignments`). The tomogram size now comes from the Warp settings file.
- Warp output frame: tilt series leveled with `ts_autolevel` are now handled.
- `--iter` with picks made on the aligned stack applied the alignment correction twice.
- `finetune` passed Topaz a class prior that was too large.
- `finetune` stopped at its default settings with a standard Topaz 0.3.18 install ("raise --num_particles").

## [v0.0.1_beta] — 2026-10-17

### Added
- Gold-bead anchors (`--fiducials`), repeated passes (`--iter`), output frames (`warp`, `teamtomo`) and IMOD models
  of the 2D picks.
- Warp-ready `<TS>.xf` / `<TS>.tlt` output; tilts deselected in Warp are respected.

### Changed
- New default bundle-adjustment loss (`evidence`), 3-5x faster.
- `detect_2d` keeps the best 1200 picks per tilt image by default.
- Particles are written in the `warp` frame by default, and the 12 px residual filter is off by default.

## [v0.0.1_alpha] — 2026-10-07

- First release: `import`, `finetune`, `detect_2d`, `joint_optimize` and `filter`.

[v0.1.0]: https://github.com/jtcarrion/jolt/compare/v0.0.1_beta...v0.1.0
[v0.0.1_beta]: https://github.com/jtcarrion/jolt/compare/v0.0.1_alpha...v0.0.1_beta
[v0.0.1_alpha]: https://github.com/jtcarrion/jolt/releases/tag/v0.0.1_alpha
