"""Where things live. Large files stay outside the project so OneDrive ignores them."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PACKAGE = PROJECT / "medbot"
HOME = Path(os.environ.get("MEDBOT_HOME", Path.home() / ".medbot"))
DATA = HOME / "data"
MODELS = HOME / "models"
REPORT_ASSETS = PROJECT / "report_assets"
