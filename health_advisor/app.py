"""Start file for Vercel when its Root Directory is this folder instead of the whole project.

Vercel then copies only the contents of this folder, so the package has to be registered under its own name.
"""

import importlib.util
import sys
from pathlib import Path

if "health_advisor" not in sys.modules:
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("health_advisor", here / "__init__.py", submodule_search_locations=[str(here)])
    package = importlib.util.module_from_spec(spec)
    sys.modules["health_advisor"] = package
    spec.loader.exec_module(package)

from health_advisor.server import app  # noqa: E402

__all__ = ["app"]

if __name__ == "__main__":          # the build step
    from health_advisor.hosted_model import main

    main()
