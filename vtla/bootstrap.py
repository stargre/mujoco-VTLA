"""Project-local LIBERO configuration, set before importing its package."""
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"


def configure(repo=None):
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    if os.environ["MUJOCO_GL"] == "egl":
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    source = Path(repo or os.environ.get("LIBERO_REPO_PATH", ROOT / "third_party/LIBERO")).resolve()
    package = source / "libero/libero"
    paths = {"benchmark_root": package, "bddl_files": package / "bddl_files",
             "init_states": package / "init_files", "assets": package / "assets",
             "datasets": ROOT / "data/libero"}
    missing = [str(v) for k, v in paths.items() if k != "datasets" and not v.is_dir()]
    if missing:
        raise FileNotFoundError("Install pinned LIBERO first: " + ", ".join(missing))
    config = ROOT / ".libero_config"
    config.mkdir(exist_ok=True)
    (config / "config.yaml").write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}), encoding="utf8")
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    return source
