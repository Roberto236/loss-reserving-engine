from reserving.cli import main


def test_reference_check_passes(capsys):
    assert main(["--reference-check"]) == 0
    out = capsys.readouterr().out
    assert "18,680,856" in out
    assert "2,447,095" in out
    assert "MISMATCH" not in out


def test_csv_analysis(tmp_path, capsys):
    from reserving import taylor_ashe

    path = tmp_path / "ta.csv"
    taylor_ashe().to_csv(path, cumulative=False)
    assert main(["--csv", str(path), "--incremental"]) == 0
    assert "18,680,856" in capsys.readouterr().out
