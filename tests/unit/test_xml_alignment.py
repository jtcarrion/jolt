"""Alignment from the Warp XML (``jolt import --xml_path``), and how ``jolt import`` chooses the alignment source."""

import subprocess
import sys

import mrcfile
import numpy as np
import pytest
import warpxmlfile

from jolt.io import config, read_tlt, read_xf, warp

PIXEL = 10.0
# A descending stack (as EMPIAR-10499), with per-tilt rotations and shifts; the third tilt is deselected in Warp.
ANGLES = [60.0, 30.0, 0.0, -30.0, -60.0]
THETA = np.array([84.0, 84.5, 85.0, 85.5, 86.0])
SHIFTS = np.array([[3.2, -1.5], [-4.0, 2.25], [0.5, 0.0], [7.75, -6.5], [-2.0, 9.0]])
USE = [True, True, False, True, True]


def _xf_rows():
    """IMOD .xf rows (rotation by -THETA in IMOD's convention, as WarpTools reads it, plus SHIFTS)."""
    t = np.deg2rad(THETA)
    return np.c_[np.cos(t), np.sin(t), -np.sin(t), np.cos(t), SHIFTS]


def _warp_offsets(rows):
    """WarpTools ts_import_alignments: AxisOffset = R^T (-DX, -DY) * pixel size (TiltSeries.ImportAlignments.cs)."""
    a = rows[:, :4].reshape(-1, 2, 2)
    return np.einsum("nji,nj->ni", a, -rows[:, 4:6]) * PIXEL


def _xml(offsets, attributes=None, angles=ANGLES, use=USE, theta=THETA):
    return warpxmlfile.WarpTiltSeries(
        attributes=attributes or {},
        angles=np.asarray(angles, float),
        use_tilt=np.asarray(use, bool),
        axis_angle=np.asarray(theta, float),
        axis_offset_x=offsets[:, 0],
        axis_offset_y=offsets[:, 1],
    )


def test_xml_alignment_inverts_warp_import_exactly():
    rows = _xf_rows()
    out = warp.xml_global_alignment("TS_1", _xml(_warp_offsets(rows)), "TS_1.xml", ANGLES, PIXEL)
    got = np.array([[r[k] for k in ("A11", "A12", "A21", "A22", "DX", "DY")] for r in out])
    np.testing.assert_allclose(got, rows, atol=1e-9)  # every stack image, the deselected one included


def test_xml_alignment_follows_the_stack_order():
    """A stack holding only the used tilts: rows are matched to the XML entries by angle, in stack order."""
    rows = _xf_rows()
    used = [i for i, u in enumerate(USE) if u]
    out = warp.xml_global_alignment("TS_1", _xml(_warp_offsets(rows)), "TS_1.xml", [ANGLES[i] for i in used], PIXEL)
    got = np.array([[r["DX"], r["DY"]] for r in out])
    np.testing.assert_allclose(got, SHIFTS[used], atol=1e-9)


def test_unaligned_xml_is_refused():
    with pytest.raises(ValueError, match="holds no alignment"):
        warp.xml_global_alignment("TS_1", _xml(np.zeros((5, 2))), "TS_1.xml", ANGLES, PIXEL)


def test_defocus_hand_flag_does_not_change_the_alignment():
    """AreAnglesInverted (ts_defocus_hand) changes only Warp's defocus, never a 2D position."""
    rows = _xf_rows()
    plain = warp.xml_global_alignment("TS_1", _xml(_warp_offsets(rows)), "TS_1.xml", ANGLES, PIXEL)
    flipped = warp.xml_global_alignment(
        "TS_1", _xml(_warp_offsets(rows), {"AreAnglesInverted": "True"}), "TS_1.xml", ANGLES, PIXEL
    )
    assert flipped == plain


def test_local_alignments_are_the_grids_that_move_positions():
    """Warp's projection uses GridMovementX/Y and GridVolumeWarpX/Y/Z, not GridAngleX/Y/Z or MagnificationCorrection."""
    xml = _xml(_warp_offsets(_xf_rows()), {"MagnificationCorrection": "0.998, -0.0005, -0.0015, 1.003"})
    xml.grids = {
        "GridAngleX": warpxmlfile.Grid(values=np.full((5, 1, 1), 2.0, np.float32), margins=(0, 0, 0)),
        "GridMovementX": warpxmlfile.Grid(values=np.zeros((5, 3, 3), np.float32), margins=(0, 0, 0)),
    }
    assert warp.local_alignments(xml) == []
    xml.grids["GridMovementX"].values[1, 1, 1] = 4.0
    assert warp.local_alignments(xml) == ["GridMovementX/Y"]


def test_level_angles_do_not_change_the_alignment():
    """Leveling rotates the specimen rigidly; the output frame applies it, the 2D alignment is the same."""
    rows = _xf_rows()
    plain = warp.xml_global_alignment("TS_1", _xml(_warp_offsets(rows)), "TS_1.xml", ANGLES, PIXEL)
    leveled = warp.xml_global_alignment(
        "TS_1", _xml(_warp_offsets(rows), {"LevelAngleX": "1.5", "LevelAngleY": "-0.8"}), "TS_1.xml", ANGLES, PIXEL
    )
    assert leveled == plain


def test_level_angles_are_read_from_the_xml(tmp_path):
    xml = _xml(_warp_offsets(_xf_rows()), {"LevelAngleX": "1.5", "LevelAngleY": "-0.8"})
    warpxmlfile.write(xml, tmp_path / "TS_1.xml")
    assert warp.level_angles(tmp_path / "TS_1.xml") == (1.5, -0.8)
    warpxmlfile.write(_xml(_warp_offsets(_xf_rows())), tmp_path / "TS_2.xml")
    assert warp.level_angles(tmp_path / "TS_2.xml") == (0.0, 0.0)


def _rows(array):
    return [dict(zip(("A11", "A12", "A21", "A22", "DX", "DY"), r, strict=True)) for r in array.tolist()]


def test_written_xml_holds_the_alignment_and_nothing_else_changes(tmp_path):
    """Tilts in use get AxisAngle, AxisOffset and Angles as ts_import_alignments sets them; the rest is kept."""
    source = _xml(
        np.full((5, 2), 7.0),
        {"VolumeDimensionsAngstrom": "80, 80, 40", "LevelAngleX": "1.5"},
        angles=[a + 0.2 for a in ANGLES],
        theta=np.full(5, 12.0),
    )
    source.grids = {"GridMovementX": warpxmlfile.Grid(values=np.ones((5, 2, 2), np.float32), margins=(0, 0, 0))}
    warpxmlfile.write(source, tmp_path / "TS_1.xml")
    before = (tmp_path / "TS_1.xml").read_bytes()
    used = [i for i, u in enumerate(USE) if u]
    rows = _xf_rows()
    out = tmp_path / "copies" / "TS_1.xml"
    warp.write_xml_alignment(tmp_path / "TS_1.xml", out, _rows(rows[used]), [i + 1 for i in used], ANGLES, PIXEL)

    assert (tmp_path / "TS_1.xml").read_bytes() == before  # never in place
    copy = warpxmlfile.read(out)
    np.testing.assert_allclose(np.c_[copy.axis_offset_x, copy.axis_offset_y][used], _warp_offsets(rows)[used])
    np.testing.assert_allclose(copy.axis_angle[used], THETA[used])
    np.testing.assert_allclose(copy.angles[used], np.array(ANGLES)[used])
    assert (copy.axis_angle[2], copy.axis_offset_x[2], copy.angles[2]) == (12.0, 7.0, 0.2)  # deselected: kept
    assert copy.attributes == source.attributes and copy.use_tilt.tolist() == USE
    np.testing.assert_array_equal(copy.grids["GridMovementX"].values, source.grids["GridMovementX"].values)
    back = warp.xml_global_alignment("TS_1", copy, "TS_1.xml", ANGLES, PIXEL)
    got = np.array([[r[k] for k in ("A11", "A12", "A21", "A22", "DX", "DY")] for r in back])
    np.testing.assert_allclose(got[used], rows[used], atol=2e-6)  # a Warp XML holds about 7 digits


def test_writing_refuses_the_input_file_and_matrices_a_warp_xml_cannot_hold(tmp_path):
    path = tmp_path / "TS_1.xml"
    warpxmlfile.write(_xml(_warp_offsets(_xf_rows())), path)
    rows = _xf_rows()
    with pytest.raises(ValueError, match="refusing to overwrite"):
        warp.write_xml_alignment(path, path, _rows(rows), [1, 2, 3, 4, 5], ANGLES, PIXEL)
    rows[:, :4] *= 1.01
    with pytest.raises(ValueError, match="scale or skew"):
        warp.write_xml_alignment(path, tmp_path / "out.xml", _rows(rows), [1, 2, 3, 4, 5], ANGLES, PIXEL)
    assert not (tmp_path / "out.xml").exists()


def test_import_warns_about_local_alignments_with_an_xf_too(tmp_path):
    warp_dir = tmp_path / "warp"
    _project(warp_dir)
    path = warp_dir / "warp_tiltseries" / "TS_1.xml"
    xml = warpxmlfile.read(path)
    xml.grids = {"GridMovementX": warpxmlfile.Grid(values=np.ones((5, 3, 3), np.float32), margins=(0, 0, 0))}
    warpxmlfile.write(xml, path)
    result = _import(warp_dir, tmp_path / "p")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Local alignments are not fully supported yet" in result.stdout and "--freeze_alignments" in result.stdout


def _project(root, with_xf=True, with_tlt=True):
    folder = root / "warp_tiltseries" / "tiltstack" / "TS_1"
    folder.mkdir(parents=True)
    with mrcfile.new(folder / "TS_1.st") as mrc:
        mrc.set_data(np.zeros((len(ANGLES), 8, 8), dtype=np.int8))
        mrc.voxel_size = PIXEL
    if with_tlt:
        (folder / "TS_1.tlt").write_text("".join(f"{a:.2f}\n" for a in ANGLES))
    rows = _xf_rows()
    if with_xf:
        (folder / "TS_1.xf").write_text("".join(" ".join(f"{v:.7f}" for v in r) + "\n" for r in rows))
    warpxmlfile.write(_xml(_warp_offsets(rows)), root / "warp_tiltseries" / "TS_1.xml")
    return folder


def _import(warp_dir, project, *extra):
    cmd = [sys.executable, "-m", "jolt", "import", "--warp_dir", warp_dir, "--project_dir", project]
    cmd += ["--tomo_dims_xyz", "8,8,4", *extra]
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True)


def test_import_without_xf_asks_for_an_alignment_and_writes_nothing(tmp_path):
    _project(tmp_path / "warp", with_xf=False)
    result = _import(tmp_path / "warp", tmp_path / "p")
    assert result.returncode != 0
    assert "No .xf found" in result.stderr
    assert "--xf_path or --xml_path" in result.stderr
    assert not (tmp_path / "p" / "jolt.yaml").exists()


def test_import_refuses_both_alignment_sources(tmp_path):
    _project(tmp_path / "warp")
    result = _import(tmp_path / "warp", tmp_path / "p", "--xf_path", "x/{ts}.xf", "--xml_path", tmp_path / "warp")
    assert result.returncode != 0 and "only one alignment source" in result.stderr


def test_import_with_xml_path_writes_the_jolt_input_alignment(tmp_path):
    warp_dir = tmp_path / "warp"
    _project(warp_dir, with_xf=False, with_tlt=False)
    result = _import(warp_dir, tmp_path / "p", "--xml_path", warp_dir / "warp_tiltseries")
    assert result.returncode == 0, result.stdout + result.stderr
    entry = config.load(tmp_path / "p")["tilt_series"]["TS_1"]
    assert entry["alignment_source"] == "xml"
    assert entry["xf"].endswith("alignments/TS_1_jolt_input.xf")
    assert entry["tlt"].endswith("alignments/TS_1_jolt_input.tlt")  # no .tlt: the XML's angles
    assert read_tlt(entry["tlt"]) == ANGLES
    got = np.array([[r[k] for k in ("A11", "A12", "A21", "A22", "DX", "DY")] for r in read_xf(entry["xf"], ANGLES)])
    np.testing.assert_allclose(got, _xf_rows(), atol=1e-5)  # .xf files hold 7 decimals
    assert entry["deselected_tilts"] == [3]


def test_import_with_xf_path_uses_that_file(tmp_path):
    warp_dir = tmp_path / "warp"
    folder = _project(warp_dir)
    other = warp_dir / "mine" / "TS_1.xf"
    other.parent.mkdir()
    other.write_text((folder / "TS_1.xf").read_text())
    (folder / "TS_1.xf").unlink()  # the automatic search would fail; --xf_path must not need it
    result = _import(warp_dir, tmp_path / "p", "--xf_path", "mine/{ts}.xf")
    assert result.returncode == 0, result.stdout + result.stderr
    entry = config.load(tmp_path / "p")["tilt_series"]["TS_1"]
    assert entry["xf"] == str(other) and entry["alignment_source"] == "xf"
