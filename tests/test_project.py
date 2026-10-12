import subprocess
import sys

def test_app_runs():
    """Verify that the main app runs and produces the expected output."""
    result = subprocess.run(
        [sys.executable, "app.py"],
        capture_output=True,
        text=True,
        check=True
    )
    assert "Academic PDF Translator - Project Foundation Initialized" in result.stdout

