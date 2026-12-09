"""Healthcheck du conteneur : /health doit répondre 200 (base joignable)."""
import os
import sys
import urllib.request

try:
    with urllib.request.urlopen(f"http://127.0.0.1:{os.getenv('PORT', '8000')}/health", timeout=4) as r:
        sys.exit(0 if r.getcode() == 200 else 1)
except Exception:
    sys.exit(1)
