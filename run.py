#!/usr/bin/env python3
"""Convenience launcher for Python Raymarching Engine."""

import sys
import os

# Add current directory to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import main

if __name__ == "__main__":
    main()
