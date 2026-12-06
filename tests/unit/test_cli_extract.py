from typer.testing import CliRunner

from src.cli import app


def test_cli_refuses_fake_with_redo():
    res = CliRunner().invoke(app, ["extract", "--fake", "--redo"])
    assert res.exit_code == 1
    assert "--fake cannot be combined with --redo" in res.output
