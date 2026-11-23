"""Stop rules for long dream runs (world_model/step4.py)."""

from dreamcrafter.world_model.step4 import check_stop_rules


def ev(mae, tiles, se=0.0):
    return {"one_step_mae": mae, "tiles": tiles, "tiles_se": se}


def test_one_step_error_only_counts_from_min_step():
    assert check_stop_rules([ev(9, 0.5)], 5_000) is None
    assert "one-step error" in check_stop_rules([ev(9, 0.5)], 10_000)


def test_collapse_stops_the_run():
    # dream_v0's pattern: a big fall at two evals in a row
    assert "fell twice" in check_stop_rules([ev(4, 0.59, 0.03), ev(4, 0.48, 0.03), ev(4, 0.12, 0.03)], 30_000)


def test_noise_sized_dips_do_not_stop_the_run():
    # dream_v1 at 20k -> 30k: 0.561 -> 0.542 with ~0.03 standard error is noise
    assert check_stop_rules([ev(2.6, 0.561, 0.03), ev(2.0, 0.542, 0.03), ev(1.9, 0.520, 0.03)], 40_000) is None


def test_one_fall_is_not_enough():
    assert check_stop_rules([ev(4, 0.6, 0.01), ev(4, 0.4, 0.01), ev(4, 0.41, 0.01)], 30_000) is None


def test_without_standard_errors_falls_back_to_min_drop():
    assert check_stop_rules([{"one_step_mae": 4, "tiles": 0.9}, {"one_step_mae": 4, "tiles": 0.85},
                             {"one_step_mae": 4, "tiles": 0.80}], 30_000) is not None


def test_pick_checkpoints_takes_the_last_save_at_or_before_each_target():
    from dreamcrafter.world_model.step4 import pick_checkpoints
    fs = [f"04_dream/r/weights_{s}.pt" for s in (2100, 9800, 11900, 19700, 39500)] + ["04_dream/r/checkpoint.pt"]
    assert pick_checkpoints(fs, [10_000, 20_000, 40_000, 500]) == {
        9800: fs[1], 19700: fs[3], 39500: fs[4]}
