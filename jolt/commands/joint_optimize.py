"""Find 3D particle positions and jointly refine the tilt-series alignment (the main JOLT command).

For every tilt series in jolt.yaml that has 2D picks, ``jolt joint_optimize`` builds 3D particle hypotheses from
the picks (MLESAC), runs bundle adjustment of the particle positions and per-tilt shifts, selects the particles
and scores each one with a figure of merit. Per tilt series it writes, in ``<project_dir>/joint_optimize/<TS>/``
(or under ``--output_dir``): the 3D particle STAR file (pixels at the tilt-stack pixel size, with figure of merit,
mean 2D detector score and reprojection residual), an IMOD .mod model for 3dmod, the refined IMOD .xf alignment
and run_status.json.
"""

import argparse

from jolt.utils import HelpFormatter


def add_args(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Add the ``jolt joint_optimize`` arguments to ``parser`` (or to a new parser) and return it."""
    if parser is None:
        parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)

    parser.add_argument("project_dir", help="JOLT project directory (created by jolt import)")

    optimization = parser.add_argument_group("Optimization")
    optimization.add_argument(
        "--freeze_alignments",
        action="store_true",
        help="keep the per-tilt shifts fixed and optimize only the particle positions",
    )
    optimization.add_argument(
        "--shift_reg",
        type=float,
        default=0.001,
        help="penalty on changing the per-tilt shifts from the input alignment (lower = alignment moves more)",
    )
    optimization.add_argument(
        "--point_reg",
        type=float,
        default=0.0015,
        help="penalty on moving 3D particles from their initial positions (lower = particles move more)",
    )
    optimization.add_argument(
        "--residual_threshold",
        type=float,
        default=None,
        help="optional: drop particles whose reprojection residual after bundle adjustment exceeds this (pixels). The "
        "residual is the RMS over the tilts with a pick within --search_radius, so values >= --search_radius have "
        "no effect. Off by default: rank and filter with the figure of merit instead",
    )
    optimization.add_argument(
        "--init_ba",
        choices=["mlesac", "sinkhorn"],
        default="mlesac",
        help="how the 3D hypotheses for bundle adjustment are built from the picks: mlesac, or sinkhorn (matching "
        "of tilt pairs into tracklets, the original JOLT initialization)",
    )
    optimization.add_argument(
        "--search_radius",
        type=float,
        default=12.0,
        help="how far a pick can be from where its particle projects (pixels), used when building the 3D "
        "hypotheses, in bundle adjustment and for the figure of merit",
    )
    optimization.add_argument(
        "--short_tilts",
        type=float,
        default=None,
        help="sinkhorn only: match picks between tilts within this many degrees of 0 and of each "
        "--off_axis_tilt_centers (default: 7). Every window needs at least 4 tilts, so increase it for coarse tilt "
        "steps, e.g. 20 for 10-degree steps",
    )
    optimization.add_argument(
        "--off_axis_tilt_centers",
        type=_angle_list,
        default=None,
        help="sinkhorn only: centers of the additional tilt windows in degrees, e.g. 20,-20,40,-40, or none "
        "(default: every tilt from -30 to 30)",
    )
    optimization.add_argument(
        "--cosine_stretch",
        action="store_true",
        help="sinkhorn only: correct pick positions for the tilt difference before matching two tilts; helps with "
        "particles far from the tilt axis and wide tilt windows",
    )
    # Per-stage overrides of --search_radius (hidden; for experiments).
    for flag in ("--mlesac_search_radius", "--sinkhorn_search_radius", "--match_distance", "--fom_search_radius"):
        optimization.add_argument(flag, type=float, default=None, help=argparse.SUPPRESS)
    optimization.add_argument(
        "--ba_loss",
        choices=["evidence", "nearest"],
        default="evidence",
        help="bundle-adjustment loss: evidence = MLESAC's mixture evidence summed over the picks within "
        "--search_radius (smooth, no match switching; the default); nearest = Huber loss on the nearest pick "
        "(the behavior before the evidence loss)",
    )
    optimization.add_argument(
        "--ba_sigma",
        type=_auto_or_float,
        default="auto",
        help="evidence loss: expected distance between a correct pick and the true projected particle center "
        "(pixels), or 'auto' (default) to estimate it per tilt series from the MLESAC hypotheses (Rayleigh "
        "inlier + nearest-neighbor outlier mixture of the nearest-pick distances, bounded to 1.5-6 px, "
        "falling back to 2.5 px)",
    )
    optimization.add_argument(
        "--ba_gamma",
        type=_auto_or_float,
        default=0.7,
        help="evidence loss: probability that a particle inside the image is picked in a given tilt, or 'auto' for "
        "the per-series estimate. The estimate runs high (the hypotheses are the best-fitting points), so 0.7 "
        "(MLESAC's gamma) is the default",
    )

    optimization.add_argument(
        "--iter",
        type=int,
        default=1,
        help="number of joint-optimization passes (exactly this many). Each pass maps the picks through the current "
        "alignment, re-initializes the 3D particles (MLESAC) and runs bundle adjustment, starting from the alignment "
        "refined by the previous pass. Useful for misaligned tilt series; keep 1 for well-aligned data (extra passes "
        "drift slightly). Each pass costs about one single-pass run time",
    )
    optimization.add_argument(
        "--fiducials",
        choices=["anchor", "off"],
        default="anchor",
        help="gold beads registered with jolt import --fiducials: anchor = use them in bundle adjustment with their "
        "known tracks (fixed correspondences), refined together with the per-tilt shifts; off = ignore them",
    )
    optimization.add_argument(
        "--fiducial_weight",
        type=float,
        default=1.0,
        help="weight of the gold-bead term relative to the picks (mean loss per bead observation vs per matched pick)",
    )

    output = parser.add_argument_group("Output")
    output.add_argument(
        "--output_frame",
        choices=["warp", "teamtomo"],
        default="warp",
        help="coordinate frame of the particle STAR and .mod files. warp: the frame of WarpTools ts_reconstruct "
        "tomograms, read by ts_export_particles (use --coords_angpix <pixel size>); exact sub-voxel centers come "
        "from the WarpTools settings (tomogram size, see --warp_settings) and each tilt series' Warp XML (image "
        "size). teamtomo: the frame of TeamTomo torch-reconstruct-tomogram, which also matches IMOD reconstructions "
        "rotated with clip rotx / trimvol -rx and the CZI portal tomograms (mirrored in Z relative to warp)",
    )
    output.add_argument(
        "--warp_settings",
        default=None,
        help="WarpTools .settings file of the tomograms (the one passed to ts_reconstruct and ts_export_particles); "
        "needed by --output_frame warp. Default: the one recorded by jolt import, else the tilt-series .settings file "
        "in the Warp project folder if there is one (or several that agree). Read only; its path and the values used "
        "are recorded in jolt.yaml",
    )
    output.add_argument(
        "--write_xml",
        action="store_true",
        help="also write the refined alignment into copies of the Warp XMLs, <output_dir>/warp_xml/<TS>.xml, for "
        "WarpTools --input_processing / --output_processing. The original XMLs are never changed",
    )

    execution = parser.add_argument_group("Execution")
    execution.add_argument("--ts", default=None, help="comma-separated tilt-series names to process (default: all)")
    execution.add_argument("--gpus", default=None, help="GPU indices to use, e.g. 0,1, or 'cpu' (default: all visible)")
    execution.add_argument(
        "--n_jobs", type=int, default=None, help="tilt series processed at the same time (default: one per GPU)"
    )
    execution.add_argument(
        "--worker_threads",
        type=int,
        default=1,
        help="CPU math threads (OpenMP/MKL/OpenBLAS) per tilt-series process",
    )
    execution.add_argument(
        "--output_dir", default=None, help="where to write the results (default: <project_dir>/joint_optimize)"
    )
    execution.add_argument("--overwrite", action="store_true", help="redo tilt series that already have outputs")
    return parser


def _auto_or_float(value: str):
    """Argument type: the word ``auto`` or a number."""
    if str(value).strip().lower() == "auto":
        return "auto"
    try:
        return float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected 'auto' or a number, got {value!r}") from exc


def _angle_list(value: str) -> tuple[float, ...]:
    """Argument type: comma-separated angles, or the word ``none``."""
    if value.strip().lower() == "none":
        return ()
    try:
        return tuple(float(v) for v in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected angles like 20,-20 or 'none', got {value!r}") from exc


def sinkhorn_settings(args: argparse.Namespace, search_radius: float):
    """``SinkhornSettings`` from the command line; its options are refused with another ``--init_ba``."""
    from jolt.sinkhorn import SinkhornSettings

    options = {}
    if args.short_tilts is not None:
        options["short_tilts_deg"] = args.short_tilts
    if args.off_axis_tilt_centers is not None:
        options["off_axis_centers_deg"] = args.off_axis_tilt_centers
    if args.cosine_stretch:
        options["cosine_stretch"] = True
    if options and args.init_ba != "sinkhorn":
        raise SystemExit("--short_tilts, --off_axis_tilt_centers and --cosine_stretch need --init_ba sinkhorn")
    if args.short_tilts is not None and args.short_tilts <= 0:
        raise SystemExit("--short_tilts must be a positive number of degrees")
    return SinkhornSettings(search_radius_px=search_radius, **options)


def current_deselection(name: str, entry: dict) -> tuple[tuple[int, ...], int | None, str | None]:
    """Deselected stack positions from the Warp XML as it is now, Warp's in-use tilt count, and a warning.

    The refined ``<TS>.xf``/``<TS>.tlt`` must match the ``UseTilt`` state Warp has when they are imported, so the
    XML (read with ``warpxmlfile``) is re-read here; tilts deselected in Warp after ``jolt import`` are honored.
    The rows JOLT writes (stack images minus deselected ones) must equal the XML's in-use count: a stack written
    with only the used tilts has nothing removed a second time. Without a readable XML the deselection recorded
    by ``jolt import`` is used and the count is not checked (``None``).

    Raises
    ------
    SystemExit
        If the rows JOLT would write do not match the number of tilts the XML has in use.
    """
    from pathlib import Path

    import numpy as np

    from jolt.io import read_tlt, warp

    recorded = tuple(int(i) for i in entry.get("deselected_tilts", []))
    xml = entry.get("xml")
    if not xml or not Path(xml).is_file():
        return recorded, None, None
    import warpxmlfile

    xml_ts = warpxmlfile.read(xml)
    use_tilt = np.asarray(xml_ts.use_tilt, dtype=bool)
    stack_angles = [float(t) for t in read_tlt(entry["tlt"])]
    found, _ = warp.deselected_stack_tilts(
        name, Path(xml).name, stack_angles, np.asarray(xml_ts.angles, dtype=float), use_tilt
    )
    now = tuple(found)
    in_use = int(use_tilt.sum())
    if len(stack_angles) - len(now) != in_use:
        raise SystemExit(
            f"{name}: {len(stack_angles)} stack images minus {len(now)} deselected = {len(stack_angles) - len(now)} "
            f"rows, but {Path(xml).name} has {in_use} tilts in use; Warp could not import the refined alignment"
        )
    warning = None
    if now != recorded:
        warning = (
            f"WARNING: {name}: the Warp XML now deselects stack positions {list(now)} (jolt.yaml: {list(recorded)}); "
            "using the XML, which is what Warp will apply when the alignment is imported"
        )
    return now, in_use, warning


def local_alignments(entry: dict) -> list[str]:
    """Local alignments in the Warp XML of a ``jolt.yaml`` tilt series (:func:`jolt.io.warp.local_alignments`)."""
    from pathlib import Path

    from jolt.io import warp

    xml = entry.get("xml")
    if not xml or not Path(xml).is_file():
        return []
    import warpxmlfile

    return warp.local_alignments(warpxmlfile.read(xml))


def write_xml_copy(name: str, entry: dict, out_root, xml_out, finished: bool) -> tuple[str | None, str | None]:
    """Write the Warp XML copy of one finished tilt series; returns ``(path, None)`` or ``(None, reason)``.

    The alignment is the ``<TS>.xf`` / ``<TS>.tlt`` of this run, the files ``ts_import_alignments`` would read. A copy
    left by an earlier run is removed first, so a series that fails now has none.
    """
    import json

    from jolt.io import read_tlt, read_xf, warp

    xml_out.unlink(missing_ok=True)
    if not finished:
        return None, "the tilt series failed"
    status = json.loads((out_root / name / "run_status.json").read_text())
    if not status["ba"]["refined_xf_written"]:
        return None, "no refined alignment (bundle adjustment did not run or failed)"
    out = out_root / name
    try:
        rows = read_xf(out / f"{name}.xf", read_tlt(out / f"{name}.tlt"))
        warp.write_xml_alignment(
            entry["xml"],
            xml_out,
            rows,
            status["warp_alignment"]["stack_positions"],
            read_tlt(entry["tlt"]),
            float(entry["pixel_size"]),
        )
    except ValueError as exc:
        return None, str(exc)
    return str(xml_out.resolve()), None


def main(args: argparse.Namespace) -> None:
    """Run ``jolt joint_optimize``."""
    import json
    from pathlib import Path

    from jolt import batch, pipeline
    from jolt.bundle_adjustment import BundleAdjustmentSettings
    from jolt.io import config
    from jolt.mlesac import MlesacSettings
    from jolt.utils import FileLog, parse_name_list

    project_dir = Path(args.project_dir)
    cfg = config.load(project_dir)
    series = cfg["tilt_series"]
    names = parse_name_list(args.ts) or sorted(series)
    unknown = [n for n in names if n not in series]
    if unknown:
        raise SystemExit(f"tilt series not in {config.config_path(project_dir)}: {unknown}")
    no_picks = [n for n in names if not series[n].get("picks_2d")]
    if no_picks:
        raise SystemExit(f"no 2D picks registered for {no_picks}; run jolt detect_2d or jolt import --picks_2d")
    out_root = Path(args.output_dir) if args.output_dir else project_dir / "joint_optimize"
    done = [n for n in names if (out_root / n / "run_status.json").exists()]
    if done and not args.overwrite:
        raise SystemExit(f"{len(done)} tilt series already have outputs in {out_root} ({done[:5]}...); use --overwrite")
    xml_root = out_root / "warp_xml"
    if args.write_xml:
        for name in names:
            xml = series[name].get("xml")
            if not xml or not Path(xml).is_file():
                raise SystemExit(f"--write_xml: {name} has no Warp XML ({xml})")
            if (xml_root / f"{name}.xml").resolve() == Path(xml).resolve():
                raise SystemExit(f"--write_xml would overwrite the input XML {xml}; choose another --output_dir")

    radii = {}
    for name in (
        "search_radius",
        "mlesac_search_radius",
        "sinkhorn_search_radius",
        "match_distance",
        "fom_search_radius",
    ):
        value = getattr(args, name)
        radii[name] = args.search_radius if value is None else value
        if radii[name] <= 0:
            raise SystemExit(f"--{name} must be a positive number of pixels")
    settings = pipeline.JointOptimizeSettings(
        init=args.init_ba,
        mlesac=MlesacSettings(search_radius_px=radii["mlesac_search_radius"]),
        sinkhorn=sinkhorn_settings(args, radii["sinkhorn_search_radius"]),
        noise_sigma_px=None if args.ba_sigma == "auto" else float(args.ba_sigma),
        noise_gamma=None if args.ba_gamma == "auto" else float(args.ba_gamma),
        bundle=BundleAdjustmentSettings(
            loss=args.ba_loss,
            shift_reg=args.shift_reg,
            point_reg=args.point_reg,
            max_match_distance=radii["match_distance"],
            freeze_shifts=args.freeze_alignments,
            fiducial_weight=args.fiducial_weight,
        ),
        residual_threshold=args.residual_threshold,
        iterations=args.iter,
        fom_search_radius=radii["fom_search_radius"],
    )
    x, y, z = cfg["project"]["tomo_dims_xyz"]
    warp_settings, settings_notes = None, []
    if args.output_frame == "warp":
        from jolt.io import warp as warp_io

        try:
            warp_settings, how, new = warp_io.resolve_project_settings(cfg["project"], args.warp_settings)
        except ValueError as exc:
            raise SystemExit(f"joint_optimize: {exc}") from None
        settings_notes.append(f"Warp settings: {how}")
        for size in sorted({float(series[n]["pixel_size"]) for n in names}):
            mismatch = warp_io.settings_volume_check(warp_settings, (x, y, z), size)
            if mismatch:
                settings_notes.append(f"WARNING: {mismatch}")
        if new:
            cfg["project"]["warp_settings"] = warp_io.settings_record(warp_settings)
            settings_notes.append("Warp settings recorded in jolt.yaml")
    tasks, deselection_warnings = [], []
    for name in names:
        entry = series[name]
        deselected, in_use, warning = current_deselection(name, entry)
        if warning:
            deselection_warnings.append(warning)
        inputs = pipeline.TiltSeriesInputs(
            name=name,
            picks_2d=Path(entry["picks_2d"]),
            picks_frame=entry.get("picks_frame", "raw"),
            xf=Path(entry["xf"]),
            tlt=Path(entry["tlt"]),
            raw_dims_xy=tuple(entry["raw_dims_xy"]),
            tomo_dims_xyz=(x, y, z),
            fiducials_2d=Path(entry["fiducials_2d"])
            if args.fiducials == "anchor" and entry.get("fiducials_2d")
            else None,
            output_frame=pipeline.output_frame_for(
                args.output_frame,
                (x, y, z),
                entry["pixel_size"],
                entry["xf"],
                entry["tlt"],
                entry.get("xml"),
                warp_settings=warp_settings,
            ),
            deselected_tilts=deselected,
            warp_in_use_tilts=in_use,
        )
        tasks.append(batch.Task(name, pipeline.run_tilt_series_logged, (inputs, str(out_root / name), settings)))

    out_root.mkdir(parents=True, exist_ok=True)
    log = FileLog(out_root / "joint_optimize.log")
    gpus = batch.visible_gpus(args.gpus)
    where = "GPUs " + ", ".join(gpus) if gpus else "CPU"
    log(f"joint_optimize: {len(tasks)} tilt series on {where} ({args.n_jobs or 'auto'} jobs)")
    no_dims = [t.args[0].name for t in tasks if "image: assumed exact binning" in t.args[0].output_frame.source]
    for warning in deselection_warnings:
        log(warning)
    log(f"output frame: {args.output_frame}")
    if args.init_ba == "sinkhorn":
        s = settings.sinkhorn
        if s.off_axis_centers_deg is None:
            centers = f"every tilt from -{s.max_center_deg:g} to {s.max_center_deg:g} deg"
        else:
            centers = ",".join(f"{a:g}" for a in (0.0, *s.off_axis_centers_deg)) + " deg"
        log(
            f"initialization: sinkhorn (tilt windows +-{s.short_tilts_deg:g} deg around {centers}; "
            f"cosine stretch {'on' if s.cosine_stretch else 'off'})"
        )
    for note in settings_notes:
        log(note)
    if args.output_frame == "warp" and no_dims:
        log(
            f"WARNING: {len(no_dims)} tilt series have no ImageDimensionsAngstrom in their Warp XML ({no_dims[:5]}); "
            "their warp-frame x, y assume exact binning (no sub-voxel image scale)"
        )
    local = {n: found for n in names if (found := local_alignments(series[n]))}
    if local:
        from jolt.io.warp import LOCAL_ALIGNMENT_WARNING

        kinds = " and ".join(sorted({k for found in local.values() for k in found}))
        log(f"WARNING: the Warp XMLs of {len(local)} tilt series ({list(local)[:5]}) hold {kinds}.")
        if args.freeze_alignments:
            log("WARNING: Local alignments are not fully supported yet: jolt ignores them when it locates particles")
        else:
            log(f"WARNING: {LOCAL_ALIGNMENT_WARNING}")
            if args.write_xml:
                log("WARNING: --write_xml keeps these grids next to refined shifts that were fitted without them")
    outcomes = batch.run_tasks(tasks, gpus, args.n_jobs, args.worker_threads, log=log)

    summary = {}
    for outcome in sorted(outcomes, key=lambda o: o["name"]):
        if outcome["ok"]:
            summary[outcome["name"]] = outcome["result"]
        else:
            summary[outcome["name"]] = {"error": outcome["error"], "traceback": outcome.get("traceback")}
    if args.write_xml:
        for name, result in summary.items():
            result["warp_xml"], result["warp_xml_error"] = write_xml_copy(
                name, series[name], out_root, xml_root / f"{name}.xml", "error" not in result
            )
            if result["warp_xml_error"]:
                log(f"ATTENTION {name}: no XML written: {result['warp_xml_error']}")
    with open(out_root / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    not_ok = {
        n: s for n, s in summary.items() if "error" in s or s.get("ba_status") != "ok" or s.get("fom_status") != "ok"
    }
    for name, s in not_ok.items():
        log(
            f"ATTENTION {name}: "
            + (s["error"] if "error" in s else f"bundle adjustment {s['ba_status']}, FOM {s['fom_status']}")
        )
    with_xf = [n for n in summary if (out_root / n / f"{n}.xf").is_file()]
    if with_xf:
        sizes = sorted({float(series[n]["pixel_size"]) for n in with_xf})
        settings_hint = warp_settings.path if warp_settings else "<warp_tiltseries.settings>"
        log(
            f"refined alignments for {len(with_xf)} of {len(summary)} tilt series; to use them in Warp: "
            f"WarpTools ts_import_alignments --settings {settings_hint} "
            f"--alignments {out_root.resolve()} "
            f"--alignment_angpix {' or '.join(f'{v:g}' for v in sizes)} (then rerun ts_ctf before ts_reconstruct)"
        )
    n_xml = sum(bool(s.get("warp_xml")) for s in summary.values())
    if n_xml:
        folder = xml_root.resolve()
        log(
            f"{n_xml} Warp XML copies with the refined alignment; to use them in Warp (instead of "
            f"ts_import_alignments): WarpTools ts_ctf, then ts_reconstruct, with --input_processing {folder} "
            f"--output_processing {folder} --input_data <.tomostar files of these tilt series>"
        )
    n_particles = sum(s.get("n_particles", 0) for s in summary.values())
    log(
        f"{n_particles} particles from {len(summary) - sum('error' in s for s in summary.values())} tilt series; "
        f"{len(not_ok)} need attention; summary in {out_root / 'summary.json'}"
    )

    parameters = {k: v for k, v in vars(args).items() if k != "func"}
    config.record_command(cfg, "joint_optimize", parameters, {"directory": str(out_root.resolve())})
    config.save(project_dir, cfg)
    if any("error" in s for s in summary.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main(add_args().parse_args())
