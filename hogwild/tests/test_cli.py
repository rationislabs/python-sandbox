import pytest

from hogwild import cli


def test_check_passes(capsys):
    cli.main(["check"])
    assert "ok" in capsys.readouterr().out


def test_missing_corpus_exits_cleanly(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "CORPUS", tmp_path / "nope.txt")
    with pytest.raises(SystemExit, match="no corpus at"):
        cli.main(["bench", "--steps", "50"])


def test_steps_must_be_positive():
    with pytest.raises(SystemExit) as e:
        cli.main(["bench", "--steps", "0"])
    assert e.value.code == 2


def test_corpus_is_char_models():
    assert cli.CORPUS.parts[-3:] == ("char-model", "data", "corpus.txt")
    assert cli.CORPUS.exists()
