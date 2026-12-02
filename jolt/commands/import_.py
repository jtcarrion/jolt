"""Read a WarpTools project and create the JOLT project configuration (jolt.yaml).

``jolt import`` finds every tilt series (Warp ``.xml`` plus the ``tiltstack/<TS>/`` folder holding the
raw stack ``.st``, the IMOD ``.xf`` and the ``.tlt``), checks that the files agree with each other, and
writes ``<project_dir>/jolt.yaml``, which every later JOLT command reads.
"""

import argparse

from jolt.utils import HelpFormatter


def _xyz_dims(text: str) -> tuple[int, int, int]:
    """Parse ``"X,Y,Z"`` into three positive integers (pixels)."""
    parts = text.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"expected X,Y,Z (three integers), got {text!r}")
    try:
        dims = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected X,Y,Z (three integers), got {text!r}") from exc
    if min(dims) <= 0:
        raise argparse.ArgumentTypeError(f"tomogram dimensions must be positive, got {text!r}")
    return dims


def add_args(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Add the ``jolt import`` arguments to ``parser`` (or to a new parser) and return it."""
    if parser is None:
        parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)

    core = parser.add_argument_group("Core arguments")
    core.add_argument("--warp_dir", required=True, help="WarpTools project directory")
    core.add_argument(
        "--project_dir",
        required=True,
        help="directory to create for this JOLT project; jolt.yaml and all later outputs are written here",
    )
    core.add_argument(
        "--tomo_dims_xyz",
        type=_xyz_dims,
        required=True,
        metavar="X,Y,Z",
        help="tomogram dimensions in pixels at the tilt-stack pixel size, the same dimensions used for "
        "alignment and reconstruction. X,Y must equal the aligned tilt-image size; Z (thickness) sets "
        "the 3D center",
    )

    alignment = parser.add_argument_group(
        "Alignment (default: the .xf in each tilt-series folder; give at most one of these to choose it yourself)"
    )
    alignment.add_argument(
        "--xf_path",
        default=None,
        help="path pattern of the IMOD .xf alignment files, with {ts} replaced by the tilt-series name (e.g. "
        "alignments/{ts}/{ts}.xf); relative to --warp_dir",
    )
    alignment.add_argument(
        "--xml_path",
        default=None,
        help="directory containing the Warp TS_*.xml files; the alignment is then read from these XMLs (rotation and "
        "shifts per tilt) for every tilt series. Without it, jolt reads the XMLs in <warp_dir>/warp_tiltseries, but "
        "not their alignment",
    )

    paths = parser.add_argument_group("Path overrides (defaults are derived from --warp_dir)")
    paths.add_argument(
        "--tiltstack_path",
        default=None,
        help="directory with one sub-directory per tilt series holding .st, .xf and .tlt "
        "(default: <warp_dir>/warp_tiltseries/tiltstack)",
    )
    paths.add_argument(
        "--warp_settings",
        default=None,
        help="WarpTools .settings file used for ts_reconstruct and ts_export_particles; its Tomo dimensions and "
        "pixel size set the tomogram center of the warp output frame. Read only; its path and the values used are "
        "recorded in jolt.yaml (default: the tilt-series .settings file in --warp_dir, the one that reads .tomostar "
        "files, if there is one or several that agree; frame-series settings are skipped)",
    )

    picks = parser.add_argument_group("Existing 2D picks (skip jolt detect_2d)")
    picks.add_argument(
        "--picks_2d",
        default=None,
        help="path pattern of existing 2D pick STAR files, with {ts} replaced by the tilt-series name "
        "(e.g. picks/{ts}/{ts}_picks.star)",
    )
    picks.add_argument(
        "--picks_frame",
        choices=["raw", "aligned"],
        default="raw",
        help="frame of the --picks_2d coordinates: picked on the raw (unaligned) stack or on the aligned stack",
    )

    beads = parser.add_argument_group("Gold beads (optional)")
    beads.add_argument(
        "--fiducials",
        choices=["none", "imod"],
        default="none",
        help="register gold-bead tracks for joint_optimize to use as alignment anchors. imod: read each tilt "
        "series' etomo fiducial model <ts>.fid with its coarse prealignment <ts>.prexg (from the tilt-series "
        "folder); series without them get no beads",
    )

    other = parser.add_argument_group("Other")
    other.add_argument("--ts", default=None, help="comma-separated tilt-series names to include (default: all)")
    other.add_argument("--overwrite", action="store_true", help="replace an existing jolt.yaml in --project_dir")
    return parser


def _check_picks(path, n_tilts: int) -> int:
    """Check that a 2D pick STAR file names tilt images by a stack index within range; return its pick count."""
    from jolt.io import read_star_table
    from jolt.pipeline import tilt_index_from_name

    table = read_star_table(path, required=["rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"])
    for name in table["rlnMicrographName"].astype(str).unique():
        idx = tilt_index_from_name(name)
        if not 1 <= idx <= n_tilts:
            raise ValueError(f"{path}: tilt image {name!r} has index {idx}, outside 1..{n_tilts}")
    return len(table)


def main(args: argparse.Namespace) -> None:
    """Run ``jolt import``."""
    from pathlib import Path

    from jolt.io import config, read_header_dims, warp
    from jolt.utils import parse_name_list

    project_dir = Path(args.project_dir)
    if config.config_path(project_dir).exists() and not args.overwrite:
        raise SystemExit(f"{config.config_path(project_dir)} already exists; pass --overwrite to replace it")
    warp_dir = Path(args.warp_dir).resolve()
    tomo_x, tomo_y, tomo_z = args.tomo_dims_xyz
    if args.xf_path and args.xml_path:
        raise SystemExit(
            "pass only one alignment source: --xf_path (IMOD .xf files) or --xml_path (Warp XMLs), not both"
        )
    mode = "xf" if args.xf_path else ("xml" if args.xml_path else "auto")
    try:
        series = warp.discover(
            warp_dir,
            args.xml_path,
            args.tiltstack_path,
            parse_name_list(args.ts),
            alignment=mode,
            xf_pattern=args.xf_path,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"{exc}\nnothing was written") from None
    source = {
        "auto": "the .xf in each tilt-series folder",
        "xf": f"--xf_path {args.xf_path}",
        "xml": f"the Warp XMLs in {args.xml_path} (written to {Path(args.project_dir) / 'alignments'})",
    }[mode]
    print(f"alignment: {source}")

    problems, entries, pending_beads, xml_alignments = [], {}, {}, {}
    for ts in series:
        entry = {
            "xml": str(ts.xml),
            "raw_stack": str(ts.raw_stack),
            "aligned_stack": str(ts.aligned_stack) if ts.aligned_stack else None,
            "xf": str(ts.xf) if ts.xf else None,
            "tlt": str(ts.tlt) if ts.tlt else None,
            "alignment_source": ts.alignment_source,
            "n_tilts": ts.n_tilts,
            "deselected_tilts": list(ts.deselected_tilts),
            "raw_dims_xy": list(ts.raw_dims_xy),
            "pixel_size": ts.pixel_size,
        }
        if ts.alignment_source == "xml":
            xml_alignments[ts.name] = ts
        if ts.deselected_tilts:
            listed = ", ".join(f"#{i} ({ts.tilt_angles[i - 1]:+.2f} deg)" for i in ts.deselected_tilts)
            print(
                f"{ts.name}: {len(ts.deselected_tilts)} tilt image(s) deselected in Warp ({listed}); "
                "joint_optimize ignores their picks"
            )
        if len(set(ts.tilt_angles)) != len(ts.tilt_angles):
            problems.append(f"{ts.name}: the .tlt lists the same tilt angle more than once")
        if ts.aligned_stack is not None:
            ax, ay, _ = read_header_dims(ts.aligned_stack)
            if (ax, ay) != (tomo_x, tomo_y):
                problems.append(
                    f"{ts.name}: --tomo_dims_xyz X,Y = {tomo_x},{tomo_y} but the aligned stack "
                    f"{ts.aligned_stack.name} is {ax} x {ay}; X,Y must be the aligned tilt-image size"
                )
        if args.picks_2d:
            pattern = Path(args.picks_2d.replace("{ts}", ts.name))
            picks = pattern if pattern.is_absolute() else warp_dir / pattern
            if not picks.is_file():
                problems.append(f"{ts.name}: 2D picks not found: {picks}")
            else:
                try:
                    _check_picks(picks, ts.n_tilts)
                    entry["picks_2d"] = str(picks)
                    entry["picks_frame"] = args.picks_frame
                except (ValueError, KeyError) as exc:
                    problems.append(str(exc))
        if args.fiducials == "imod":
            fid, prexg = ts.raw_stack.parent / f"{ts.name}.fid", ts.raw_stack.parent / f"{ts.name}.prexg"
            if fid.is_file() and prexg.is_file():
                try:
                    from jolt.io.imod import read_fiducial_beads

                    beads = read_fiducial_beads(fid, prexg, ts.n_tilts, ts.raw_dims_xy)
                    pending_beads[ts.name] = beads
                except (ValueError, KeyError) as exc:
                    problems.append(f"{ts.name}: {exc}")
            else:
                print(
                    f"WARNING: {ts.name}: no {fid.name} and {prexg.name} in {fid.parent}; no gold beads for this series"
                )
        for warning in ts.warnings:
            print(f"WARNING: {warning}")
        entries[ts.name] = entry
    settings, settings_warnings = None, []
    if args.warp_settings:
        try:
            settings = warp.read_settings(args.warp_settings)
            settings_how = f"{settings.path} (--warp_settings)"
        except ValueError as exc:
            problems.append(str(exc))
    else:
        settings, settings_how = warp.find_settings(warp_dir)
        if settings is None:
            settings_warnings.append(
                f"no WarpTools settings recorded ({settings_how}). joint_optimize --output_frame warp (the default) "
                "needs them: re-run jolt import with --warp_settings <file>.settings, or pass --warp_settings to "
                "joint_optimize"
            )
    if settings is not None:
        for size in sorted({float(e["pixel_size"]) for e in entries.values()}):
            mismatch = warp.settings_volume_check(settings, (tomo_x, tomo_y, tomo_z), size)
            if mismatch:
                settings_warnings.append(mismatch)
    if problems:
        raise SystemExit(f"{len(problems)} problem(s) found; nothing was written:\n  " + "\n  ".join(problems))
    if settings is not None:
        print(f"Warp settings: {settings_how}")
    for warning in settings_warnings:
        print(f"WARNING: {warning}")

    if xml_alignments:
        from jolt.io.imod import write_xf

        folder = project_dir / "alignments"
        folder.mkdir(parents=True, exist_ok=True)
        for name, ts in xml_alignments.items():
            xf_out = folder / f"{name}_jolt_input.xf"
            write_xf(xf_out, ts.xml_alignment)
            entries[name]["xf"] = str(xf_out.resolve())
            if ts.tlt is None:
                tlt_out = folder / f"{name}_jolt_input.tlt"
                tlt_out.write_text("".join(f"{float(a)}\n" for a in ts.tilt_angles))
                entries[name]["tlt"] = str(tlt_out.resolve())
        print(f"{len(xml_alignments)} alignment(s) read from the Warp XMLs and written to {folder}")

    if pending_beads:
        import pandas as pd

        from jolt.io import write_star

        (project_dir / "fiducials").mkdir(parents=True, exist_ok=True)
        for name, beads in pending_beads.items():
            n = entries[name]["n_tilts"]
            path = project_dir / "fiducials" / f"{name}_fiducials_2d.star"
            write_star(
                path,
                pd.DataFrame(
                    {
                        "rlnMicrographName": [
                            f"{name}_{int(v) + 1:0{max(2, len(str(n)))}d}" for v in beads["tilt_index"]
                        ],
                        "rlnCoordinateX": beads["x"],
                        "rlnCoordinateY": beads["y"],
                        "rlnJoltBeadId": beads["bead_id"].astype(int),
                    }
                ),
            )
            entries[name]["fiducials_2d"] = str(path.resolve())
            print(f"{name}: {beads['bead_id'].nunique()} gold beads, {len(beads)} observations -> {path}")

    xml_path, tiltstack_path = warp.default_paths(warp_dir)
    cfg = {
        "config_version": config.CONFIG_VERSION,
        "project": {
            "warp_dir": str(warp_dir),
            "xml_path": str(Path(args.xml_path).resolve()) if args.xml_path else str(xml_path),
            "tiltstack_path": str(Path(args.tiltstack_path).resolve()) if args.tiltstack_path else str(tiltstack_path),
            "tomo_dims_xyz": [int(tomo_x), int(tomo_y), int(tomo_z)],
        },
        "tilt_series": entries,
    }
    if settings is not None:
        cfg["project"]["warp_settings"] = warp.settings_record(settings)
    config.record_command(cfg, "import", {k: v for k, v in vars(args).items() if k != "func"})
    path = config.save(project_dir, cfg)
    n_picks = sum(1 for e in entries.values() if "picks_2d" in e)
    n_beads = sum(1 for e in entries.values() if "fiducials_2d" in e)
    print(
        f"{len(entries)} tilt series imported ({n_picks} with 2D picks, {n_beads} with gold beads); "
        f"configuration written to {path}"
    )


if __name__ == "__main__":
    main(add_args().parse_args())
