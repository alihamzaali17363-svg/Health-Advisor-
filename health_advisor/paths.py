"""Where things live. Large files stay outside the project so OneDrive ignores them."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PACKAGE = Path(__file__).resolve().parent
HOSTED = bool(os.environ.get("VERCEL"))          # running as a public website
HOME = Path(os.environ.get("HEALTH_ADVISOR_HOME", PACKAGE / "hosted" if HOSTED else Path.home() / ".health-advisor"))
DATA = HOME / "data"
MODELS = HOME / "models"
REPORT_ASSETS = PROJECT / "report_assets"
