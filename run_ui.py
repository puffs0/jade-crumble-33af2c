#!/usr/bin/env python
"""
Run UI server to display emotion visualization.

Usage:
    python run_ui.py
    python run_ui.py --port 8080 --host 0.0.0.0

Access URLs:
    - http://localhost:8080
    - http://127.0.0.1:8080
    - http://<your-local-ip>:8080
"""
import os
import sys 

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ui.server import main as server_main


if __name__ == "__main__":
    server_main()
