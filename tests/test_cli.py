import os
import subprocess
import sys


def run(*args):
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    env.pop("HF_TOKEN", None)
    return subprocess.run([sys.executable, "-m", "sbtr", *args],
                          capture_output=True, text=True, env=env)


def test_help_works_offline():
    r = run("--help")
    assert r.returncode == 0 and "--seq" in r.stdout


def test_version():
    r = run("--version")
    assert r.returncode == 0 and "sbtr" in r.stdout