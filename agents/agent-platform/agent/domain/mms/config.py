"""MMS domain configuration: views API settings from the environment."""
from __future__ import annotations

import os

VIEW_API_URL = os.getenv("MMS_VIEW_API_URL", "").rstrip("/")
VIEW_API_KEY = os.getenv("MMS_VIEW_API_KEY", "")
VIEW_CACHE_TTL_S = float(os.getenv("MMS_VIEW_CACHE_TTL_S", "300"))
