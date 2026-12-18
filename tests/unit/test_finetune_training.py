"""jolt finetune training settings: class prior, Topaz arguments, checkpoint names and best-epoch selection."""

import numpy as np
import pytest

from jolt import topaz
from jolt.commands.finetune import add_args, class_prior_settings


def _topaz_fixed_disc(radius):
    """Topaz's pixels_given_radius for 2D as it should be (and is, once fixed): a 2D lattice disc."""
    grid = np.linspace(-radius, radius, 2 * radius + 1)
    xx, yy = np.meshgrid(grid, grid)
    return int((xx**2 + yy**2 <= radius**2).sum())


@pytest.mark.parametrize("radius", [0, 1, 2, 3, 4, 6, 8])
def test_disc_pixels_is_the_2d_disc(radius):
    assert topaz.disc_pixels(radius) == _topaz_fixed_disc(radius)


def test_disc_pixels_known_values():
    # 29 at r = 3: Topaz 0.3.18's stock count is 7x larger (203), which is the bug the explicit --pi avoids
    assert topaz.disc_pixels(3) == 29
    assert topaz.disc_pixels(6) == 113


def test_class_prior_formula():
    assert topaz.class_prior(350, 3, 803 * 803) == pytest.approx(350 * 29 / (803 * 803))


@pytest.mark.parametrize("epochs", [1, 5, 9, 10, 12, 20, 99, 100, 120])
def test_checkpoint_names_match_topaz(epochs, tmp_path):
    digits = int(np.ceil(np.log10(epochs)))  # Topaz 0.3.18 training.py
    for epoch in {1, epochs // 2 or 1, epochs}:
        expected = "model" + ("_epoch{:0" + str(digits) + "}.sav").format(epoch)
        assert topaz.checkpoint_path(tmp_path, epoch, epochs).name == expected


def _write_curve(path, test_auprc):
    head = "epoch\titer\tsplit\tloss\tge_penalty\tprecision\tadjusted_precision\ttpr\tfpr\tauprc\n"
    rows = []
    for epoch, auprc in enumerate(test_auprc, start=1):
        rows.append(f"{epoch}\t{epoch * 10 - 5}\ttrain\t0.5\t1.0\t0.2\t0.3\t0.2\t0.05\t-\n")
        rows.append(f"{epoch}\t{epoch * 10}\ttest\t0.06\t-\t0.02\t0.04\t0.17\t0.05\t{auprc}\n")
    path.write_text(head + "".join(rows))


def test_auprc_by_epoch_reads_only_test_rows(tmp_path):
    _write_curve(tmp_path / "train_curve.txt", [0.031, 0.044, 0.040])
    assert topaz.auprc_by_epoch(tmp_path / "train_curve.txt") == {1: 0.031, 2: 0.044, 3: 0.040}
    assert topaz.auprc_by_epoch(tmp_path / "missing.txt") == {}


def test_best_epoch_ties_go_to_the_earlier_epoch():
    assert topaz.best_epoch({1: 0.03, 2: 0.05, 3: 0.05, 4: 0.04}) == 2
    assert topaz.best_epoch({}) is None


def test_class_prior_settings_default_and_explicit():
    s = class_prior_settings(n_images=100, n_labels=17470, mean_image_area=803 * 803, radius=3)
    assert s["labels_per_image"] == pytest.approx(174.7)
    assert s["num_particles"] == pytest.approx(1.5 * 174.7)
    assert s["pi"] == pytest.approx(1.5 * 174.7 * 29 / (803 * 803))
    assert s["pi"] > s["p_observed_estimate"]
    s = class_prior_settings(100, 17470, 803 * 803, 3, num_particles=350)
    assert s["num_particles"] == 350


def test_class_prior_settings_refuses_pn():
    # the old fixed default (350) on a dense set (~360 labels per image) is exactly the silent-PN case
    with pytest.raises(SystemExit, match="must exceed"):
        class_prior_settings(100, 36000, 652 * 630, 3, num_particles=350)
    with pytest.raises(SystemExit):
        class_prior_settings(0, 0, 803 * 803, 3)


def test_train_args_pass_pi_units_and_no_topaz_pi(tmp_path):
    args = topaz.train_args(
        tmp_path, tmp_path / "run", model="resnet16", units=64, radius=3, pi=0.0117, learning_rate=2e-4,
        minibatch_size=256, epoch_size=1000, epochs=12, device=0,
    )  # fmt: skip
    assert args[args.index("-n") + 1] == "0"  # Topaz uses --pi only when -n is not positive
    assert float(args[args.index("--pi") + 1]) == pytest.approx(0.0117)
    assert args[args.index("--units") + 1] == "64"
    assert args[args.index("--method") + 1] == "GE-binomial"
    assert args[args.index("--epoch-size") + 1] == "1000" and args[args.index("--num-epochs") + 1] == "12"


def test_cli_defaults_follow_the_benchmark():
    a = add_args().parse_args(["proj", "--labels_2d", "x.star", "--heldout_ts", "TS_1"])
    assert (a.epochs, a.epoch_size, a.learning_rate, a.units, a.minibatch_size) == (12, 1000, 2e-4, 64, 256)
    assert a.num_particles is None and a.num_particles_factor == 1.5
    assert (a.radius, a.max_abs_angle, a.model, a.select) == (3, 40.0, "resnet16", "average")


@pytest.mark.parametrize(
    ("epochs", "expected"), [(12, [10, 11, 12]), (20, [16, 17, 18, 19, 20]), (5, [4, 5]), (4, [4]), (1, [1])]
)
def test_averaged_epochs_are_the_last_quarter(epochs, expected):
    assert topaz.averaged_epochs(epochs) == expected


def _fake_checkpoints(models_dir, epochs):
    models_dir.mkdir(parents=True, exist_ok=True)
    for e in range(1, epochs + 1):
        topaz.checkpoint_path(models_dir, e, epochs).write_text(f"epoch {e}")


def test_select_best_auprc_last_and_fallbacks(tmp_path):
    models = tmp_path / "models"
    _fake_checkpoints(models, 12)
    auprc = {e: 0.04 for e in range(1, 13)} | {3: 0.05}
    path, rule, used, warnings = topaz._select_weights(None, models, 12, "best_auprc", auprc)
    assert (path.name, rule, used, warnings) == ("model_epoch03.sav", "best_auprc", [3], [])
    path, rule, used, _ = topaz._select_weights(None, models, 12, "last", auprc)
    assert (path.name, rule, used) == ("model_epoch12.sav", "last", [12])
    path, rule, _, warnings = topaz._select_weights(None, models, 12, "best_auprc", {})
    assert (path.name, rule) == ("model_epoch12.sav", "last") and warnings
    # no Topaz interpreter to average with: fall back to the final epoch, and say so
    path, rule, used, warnings = topaz._select_weights(None, models, 12, "average", auprc)
    assert (path.name, rule, used) == ("model_epoch12.sav", "last", [12]) and "cannot average" in warnings[0]


def test_select_average_writes_the_mean_model(tmp_path):
    import sys

    torch = pytest.importorskip("torch")
    models = tmp_path / "models"
    models.mkdir()
    for e in range(1, 13):  # a whole saved module per epoch, as Topaz writes; weights = epoch number
        layer = torch.nn.Linear(3, 2)
        with torch.no_grad():
            layer.weight.fill_(float(e))
            layer.bias.fill_(-float(e))
        torch.save(layer, topaz.checkpoint_path(models, e, 12))
    path, rule, used, warnings = topaz._select_weights(sys.executable, models, 12, "average", {})
    assert (path.name, rule, used, warnings) == ("model_average.sav", "average", [10, 11, 12], [])
    mean = torch.load(path, weights_only=False)
    assert torch.allclose(mean.weight, torch.full((2, 3), 11.0)) and torch.allclose(mean.bias, torch.full((2,), -11.0))


def test_train_script_never_imports_jolts_own_topaz_module():
    """Run as a script, the launcher's directory (the jolt package, with jolt/topaz.py) must not shadow Topaz."""
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, str(topaz._TRAIN_SCRIPT), "which-topaz"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out != str(topaz._TRAIN_SCRIPT.with_name("topaz.py"))
    assert not out.endswith("jolt/topaz.py")


def test_train_command_reaches_topaz_as_one_train_subcommand(tmp_path):
    """The launcher must hand Topaz exactly ``topaz train <args>``, given the arguments train() builds."""
    from jolt import _topaz_train

    args = topaz.train_args(
        tmp_path, tmp_path / "run", model="resnet16", units=64, radius=3, pi=0.01, learning_rate=2e-4,
        minibatch_size=256, epoch_size=1000, epochs=12, device=0,
    )  # fmt: skip
    install = topaz.TopazInstall("topaz", "0.3.18", "/env/bin/python")
    command = [install.python, str(topaz._TRAIN_SCRIPT), "train", "0", *args]  # as train() builds it
    argv = _topaz_train.topaz_argv(command[4:])
    assert argv[:2] == ["topaz", "train"] and argv.count("train") == 1
    assert argv[2:] == args[1:]


def test_train_script_rejects_unknown_modes():
    from jolt import _topaz_train

    with pytest.raises(SystemExit):
        _topaz_train.main(["bogus"])
    assert _topaz_train.FAST_SAMPLER_TOPAZ_VERSION == "0.3.18"


def _stock_pixels_given_radius(radius, dims=2):
    """Topaz 0.3.18 stats.pixels_given_radius, which counts a 2D disc on a 3D grid."""
    grid = np.linspace(-radius, radius, 2 * radius + 1)
    xx, yy, zz = np.meshgrid(grid, grid, grid)
    d2 = xx**2 + yy**2
    if dims == 3:
        d2 += zz**2
    return (d2 <= radius**2).astype(int).sum()


def _fake_topaz(monkeypatch, count):
    import sys
    import types

    package, stats, training = (types.ModuleType(n) for n in ("topaz", "topaz.stats", "topaz.training"))
    stats.pixels_given_radius = training.pixels_given_radius = count
    package.stats, package.training = stats, training
    for module in (package, stats, training):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return stats, training


def test_label_disc_count_is_corrected_in_stock_topaz(monkeypatch):
    from jolt import _topaz_train

    stats, training = _fake_topaz(monkeypatch, _stock_pixels_given_radius)
    assert stats.pixels_given_radius(3, 2) == 203  # the stock miscount
    assert "corrected" in _topaz_train.fix_label_disc_count()
    for module in (stats, training):
        for radius in (1, 2, 3, 6, 8):
            assert module.pixels_given_radius(radius, 2) == topaz.disc_pixels(radius)
        assert module.pixels_given_radius(3, 3) == _stock_pixels_given_radius(3, 3) == 123


def test_label_disc_count_leaves_a_correct_topaz_alone(monkeypatch):
    from jolt import _topaz_train

    def fixed(radius, dims=2):
        return _topaz_fixed_disc(radius) if dims == 2 else _stock_pixels_given_radius(radius, 3)

    stats, training = _fake_topaz(monkeypatch, fixed)
    assert "not changed" in _topaz_train.fix_label_disc_count()
    assert stats.pixels_given_radius is fixed and training.pixels_given_radius is fixed


def test_label_fraction_guard():
    assert topaz.label_fraction_problem(0.0321, 0.0321) is None
    assert "--topaz_bin" in topaz.label_fraction_problem(7 * 0.0321, 0.0321)


@pytest.mark.parametrize(("p_observed", "stops"), [(0.0321, False), (0.2247, True)])
def test_train_stops_on_a_wrong_label_fraction(tmp_path, p_observed, stops):
    """train() reads the label fraction that Topaz prints; a stand-in executable prints it here."""
    executable = tmp_path / "topaz"
    executable.write_text(f"#!/bin/sh\nprintf '0\\ttrain\\t{p_observed:.5e}\\t10\\t100\\n'\n")
    executable.chmod(0o755)
    info = topaz.train(
        topaz.TopazInstall(str(executable), "0.3.18", None), tmp_path, tmp_path / "run", model="resnet16", units=64,
        radius=3, pi=0.048, learning_rate=2e-4, minibatch_size=256, epoch_size=10, epochs=1, seed=0, device=-1,
        p_expected=0.0321, log=lambda _: None,
    )  # fmt: skip
    assert info["p_observed"]["train"] == pytest.approx(p_observed)
    assert bool(info["aborted"]) is stops
