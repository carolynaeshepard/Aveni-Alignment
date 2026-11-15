# config router for dynamic config use across files

import os, importlib
_cfg = importlib.import_module(os.environ.get("CONFIG", "original_config"))
globals().update({k: v for k, v in vars(_cfg).items() if not k.startswith('_')})
