from pathlib import Path
from importlib import import_module

_UPSTREAM_ROBOTS_DIR = Path(__file__).resolve().parents[4] / "lerobot" / "src" / "lerobot" / "robots"
if _UPSTREAM_ROBOTS_DIR.exists():
    upstream_path = str(_UPSTREAM_ROBOTS_DIR)
    if upstream_path not in __path__:
        __path__.append(upstream_path)

from .config import RobotConfig
from .robot import Robot
from .utils import make_robot_from_config

for _module_name in (
    "bi_so100_follower",
    "franka_fer",
    "franka_fer_xhand",
    "hope_jr",
    "koch_follower",
    "so100_follower",
    "so101_follower",
    "xhand",
):
    try:
        import_module(f"{__name__}.{_module_name}")
    except ModuleNotFoundError:
        continue
