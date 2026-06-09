from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from api.main import app

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("API_PORT", "8000")), reload=False)
