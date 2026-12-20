"""Import the flat plugin as a package, even if the checkout was renamed.

The runtime's __init__.py is empty apart from its docstring. This package
points relative imports at the same sources without importing AstrBot's main.
"""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[2])]
