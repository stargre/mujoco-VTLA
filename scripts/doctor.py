"""Report actual dependencies; nonzero exit for missing/pin mismatches."""
import json
import platform
import sys
import os
import subprocess
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError


def main():
    expected = {"mujoco": "2.3.7", "robosuite": "1.4.0", "numpy": "1.22.4"}
    result = {"python": platform.python_version(), "platform": platform.platform(), "dependencies": {}}
    ok = platform.python_version() == "3.8.13"
    for key, pin in expected.items():
        try:
            actual = version(key)
        except PackageNotFoundError:
            actual = None
        result["dependencies"][key] = {"actual": actual, "expected": pin}
        ok = ok and actual == pin
    source = Path(os.environ.get("LIBERO_REPO_PATH", "third_party/LIBERO"))
    try:
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    result["libero_commit"] = revision
    ok = ok and revision == "8f1084e3132a39270c3a13ebe37270a43ece2a01"
    result["status"] = "passed" if ok else "blocked"
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/doctor.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
