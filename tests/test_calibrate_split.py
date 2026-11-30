"""tools/calibrate.py holds out the end of a log: a single drive's CSV (one run id) still splits."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]

import calibrate  # noqa: E402


def drive_csv(path, n=30, run=0):
    lines = ["run,t,sensor,kind,reported_m,true_m,trust"]
    lines += [f"{run},{i * 0.1:.1f},LIDAR,DROP,{3.0 + 0.01 * i:.3f},3.000,0.9" for i in range(n)]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_one_run_id_is_cut_in_time_order_not_into_nothing(tmp_path):
    rows = calibrate.csv_rows(drive_csv(tmp_path / "truth_0.csv"))
    cal, held = calibrate.split(rows)
    assert len(cal) == 20 and len(held) == 10
    assert max(r.error_m for r in cal) < min(r.error_m for r in held)  # later rows held out


def test_rows_out_of_time_order_are_cut_by_their_time(tmp_path):
    f = tmp_path / "truth_0.csv"
    f.write_text(
        "run,t,sensor,kind,reported_m,true_m,trust\n"
        "0,3.0,LIDAR,DROP,3.3,3.0,0.9\n"
        "0,1.0,LIDAR,DROP,3.1,3.0,0.9\n"
        "0,2.0,LIDAR,DROP,3.2,3.0,0.9\n"
    )
    cal, held = calibrate.split(calibrate.csv_rows(f))
    assert [round(r.error_m, 1) for r in held] == [0.3]


def test_no_coverage_is_printed_when_the_margin_is_infinite(tmp_path, capsys):
    rows = calibrate.csv_rows(drive_csv(tmp_path / "truth_0.csv"))  # 20 rows: too few for 0.01
    calibrate.margin_report(rows)
    out = capsys.readouterr().out.splitlines()
    line = next(x for x in out if x.startswith("LIDAR"))
    assert "inf" in line and "1.0000" not in line
    assert not math.isnan(calibrate.split(rows)[1][0].error_m)  # it was held out: just no margin


def test_separate_runs_are_still_held_out_whole(tmp_path):
    rows = []
    for k in range(3):
        rows += calibrate.csv_rows(drive_csv(tmp_path / f"t{k}.csv", n=6, run=k))
    cal, held = calibrate.split(rows)
    assert {r.run for r in cal} == {0, 1} and {r.run for r in held} == {2}


def test_scripted_noise_rows_are_not_pooled_with_a_folder_of_real_logs(
    tmp_path, monkeypatch, capsys
):
    fake = [calibrate.Row(k % 6, "LIDAR", "DROP", 0.9, 0.0, True, "scripted") for k in range(60)]
    monkeypatch.setattr(calibrate, "scripted_rows", lambda runs, seed: fake)
    drive_csv(tmp_path / "truth_0.csv")
    assert calibrate.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    tables = [x for x in out.splitlines() if x.startswith("LIDAR") and "DROP" in x]
    margins = [x for x in tables if x.split()[2:4] != ["0", "0"]]
    assert len(margins) >= 2  # one table row for the scripted world, one for the folder
    assert "n cal" in out and out.count("== ") == 2  # a heading for each origin
    assert [r.origin for r in calibrate.csv_rows(tmp_path / "truth_0.csv", str(tmp_path))] == [
        str(tmp_path)
    ] * 30
