
import os
import subprocess
import sys


def test_max_revisions_default():
    from app.config import settings

    assert settings.max_revisions == 1


def test_max_revisions_valid_boundaries():
    for value in ("0", "1", "3"):
        env = os.environ.copy()
        env["MAX_REVISIONS"] = value

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from app.config import settings; print(settings.max_revisions)",
            ],
            check=False,
            env=env,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == value


def test_max_revisions_rejects_invalid_values():
    for value in ("-1", "4", "abc"):
        env = os.environ.copy()
        env["MAX_REVISIONS"] = value

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from app.config import settings",
            ],
            check=False,
            env=env,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "MAX_REVISIONS" in result.stderr
