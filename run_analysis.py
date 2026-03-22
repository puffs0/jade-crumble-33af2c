#!/usr/bin/env python
"""
Run video emotion analysis.

Usage:
    python run_analysis.py --video path/to/video.mp4
    python run_analysis.py  # Auto-detect video
"""
import argparse
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.analyzer import main as analyzer_main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run video emotion analysis")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--skip-analysis", action="store_true", help="Skip analysis and just run server")

    args = parser.parse_args()

    # Call the analyzer main function
    sys.argv = ["run_analysis.py"]
    if args.video:
        sys.argv.extend(["--video", args.video])
    if args.config:
        sys.argv.extend(["--config", args.config])
    if args.skip_analysis:
        sys.argv.append("--skip-analysis")

    analyzer_main()
