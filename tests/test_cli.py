import json

import numpy as np
import pytest
from toy import synthetic_docs, write_archive

from rydkernel import cli
from rydkernel.fetch import archive_name


def write_raw(work, name="MUTAG"):
    (work / "raw").mkdir(parents=True)
    for duration in (1, 2):
        for seed, detuning in enumerate(("global", "local")):
            docs = synthetic_docs(seed=seed + 10 * duration)
            write_archive(work / "raw" / archive_name(name, duration, detuning), docs)


def evaluate(work, out):
    argv = ["evaluate", "--work", str(work), "--out", str(out), "--datasets", "MUTAG"]
    argv += ["--repeats", "1", "--folds", "3", "--only", "size", "qek_1us_global", "--no-gin"]
    return cli.main(argv)


def test_evaluate_stores_outcomes_and_the_hyperparameters_that_won(tmp_path, capsys):
    write_raw(tmp_path)
    assert evaluate(tmp_path, tmp_path / "out") == 0
    with np.load(tmp_path / "out" / "outcomes_MUTAG.npz") as archive:
        assert "correct__qek_1us_global" in archive.files
        assert "correct__size@shuffled" in archive.files
        assert archive["y"].tolist() == [i % 2 for i in range(24)]
    chosen = json.loads((tmp_path / "out" / "chosen_MUTAG.json").read_text())
    assert set(chosen) == {"size", "qek_1us_global", "qek_1us_global@shuffled", "size@shuffled"}
    assert "MUTAG size:" in capsys.readouterr().out


def test_report_writes_a_summary_and_fills_the_readme_block(tmp_path, capsys):
    write_raw(tmp_path)
    evaluate(tmp_path, tmp_path / "out")
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n")
    assert cli.main(["report", "--results", str(tmp_path / "out"), "--readme", str(readme)]) == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["datasets"]["MUTAG"]["n"] == 24
    assert summary["hypotheses"] == {}
    text = readme.read_text()
    assert text.startswith("intro\n<!-- results:start -->") and text.endswith("outro\n")
    assert "### MUTAG: 24 graphs" in text and "old" not in text
    assert "hypotheses skipped" in capsys.readouterr().out


def test_fetch_prints_each_archive(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "fetch", lambda work: [work / "raw" / "a.zip"])
    assert cli.main(["fetch", "--work", str(tmp_path)]) == 0
    assert "a.zip: ok" in capsys.readouterr().out


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        cli.main([])
