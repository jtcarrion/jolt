import argparse
import subprocess
import sys

import pytest

import jolt
from jolt.__main__ import build_parser
from jolt.commands.joint_optimize import sinkhorn_settings
from jolt.sinkhorn import SinkhornSettings

COMMANDS = ["import", "finetune", "detect_2d", "joint_optimize", "filter"]


def run_jolt(*args):
    return subprocess.run([sys.executable, "-m", "jolt", *args], capture_output=True, text=True)


def test_help_lists_all_commands():
    result = run_jolt("--help")
    assert result.returncode == 0
    for command in COMMANDS:
        assert command in result.stdout


def test_parser_has_exactly_the_planned_commands():
    parser = build_parser()
    subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert sorted(subparsers.choices) == sorted(COMMANDS)


@pytest.mark.parametrize("command", COMMANDS)
def test_command_help_exits_zero(command):
    result = run_jolt(command, "-h")
    assert result.returncode == 0
    assert f"jolt {command}" in result.stdout


def test_version():
    result = run_jolt("--version")
    assert result.returncode == 0
    assert jolt.__version__ in result.stdout


def test_tomo_dims_xyz_is_parsed_and_validated():
    parser = build_parser()
    args = parser.parse_args(["import", "--warp_dir", "w", "--project_dir", "p", "--tomo_dims_xyz", "630,630,200"])
    assert args.tomo_dims_xyz == (630, 630, 200)
    with pytest.raises(SystemExit):
        parser.parse_args(["import", "--warp_dir", "w", "--project_dir", "p", "--tomo_dims_xyz", "630,630"])


@pytest.mark.parametrize("command", COMMANDS)
def test_command_help_prints_literals_as_plain_text(command):
    """Help texts use reStructuredText literals for the documentation; the terminal shows them without backticks."""
    subparsers = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert "``" in (subparsers.choices[command].description or "")  # the documentation keeps the markup
    result = run_jolt(command, "-h")
    assert result.returncode == 0
    assert "``" not in result.stdout


def test_search_radius_overrides_are_hidden_and_parsed():
    help_text = run_jolt("joint_optimize", "-h").stdout
    assert "--search_radius" in help_text
    for hidden in ("--mlesac_search_radius", "--sinkhorn_search_radius", "--match_distance", "--fom_search_radius"):
        assert hidden not in help_text
    args = build_parser().parse_args(["joint_optimize", "proj", "--search_radius", "9", "--match_distance", "7"])
    assert args.search_radius == 9.0 and args.match_distance == 7.0 and args.fom_search_radius is None


def test_sinkhorn_options_need_sinkhorn():
    parser = build_parser()
    options = ["--cosine_stretch", "--short_tilts", "20", "--off_axis_tilt_centers", "20,-20"]
    args = parser.parse_args(["joint_optimize", "proj", "--init_ba", "sinkhorn", *options])
    settings = sinkhorn_settings(args, 12.0)
    assert (
        settings.cosine_stretch and settings.short_tilts_deg == 20.0 and settings.off_axis_centers_deg == (20.0, -20.0)
    )
    assert sinkhorn_settings(parser.parse_args(["joint_optimize", "proj"]), 12.0) == SinkhornSettings()
    none = parser.parse_args(["joint_optimize", "p", "--init_ba", "sinkhorn", "--off_axis_tilt_centers", "none"])
    assert sinkhorn_settings(none, 12.0).off_axis_centers_deg == ()
    for option in (options[:1], options[1:3], options[3:]):
        with pytest.raises(SystemExit, match="--init_ba sinkhorn"):
            sinkhorn_settings(parser.parse_args(["joint_optimize", "proj", *option]), 12.0)
    for bad in (["--short_tilts", "0"], ["--off_axis_tilt_centers", "a,b"]):
        with pytest.raises(SystemExit):
            sinkhorn_settings(parser.parse_args(["joint_optimize", "p", "--init_ba", "sinkhorn", *bad]), 12.0)
