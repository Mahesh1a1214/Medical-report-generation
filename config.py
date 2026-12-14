"""Public configuration entrypoint re-exporting app_config.

Note: TorchXRayVision modifies sys.path with a bundled `jfhealthcare/config` folder on import,
so internal modules import `app_config` directly to guarantee zero shadowing.
"""

from app_config import BASE_DIR, AppConfig, get_config

__all__ = ["BASE_DIR", "AppConfig", "get_config"]
