from typer.testing import CliRunner

from fabx.cli import app


def test_help() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "synthetic fab excursions" in result.output
