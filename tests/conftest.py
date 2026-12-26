"""Make the repository root importable so the tests can import `rooms.*` and `training.*`."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
