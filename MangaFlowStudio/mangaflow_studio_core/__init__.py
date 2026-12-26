"""MangaFlowStudio Headless-First Local Core Package.

Lives strictly inside `D:\\Projects\\MangaWorkflow\\MangaFlowStudio\\mangaflow_studio_core\\`
and imports `mangaflow` read-only from `D:\\Projects\\MangaWorkflow\\mangaflow`.
"""

from __future__ import annotations

import sys
from pathlib import Path

STUDIO_ROOT: Path = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT: Path = STUDIO_ROOT.parent
MANGAFLOW_ROOT: Path = WORKSPACE_ROOT / "mangaflow"
FRONTEND_DIST: Path = STUDIO_ROOT / "frontend" / "dist"

# Read-only sys.path registration for sibling `mangaflow` Python core
if MANGAFLOW_ROOT.is_dir() and str(MANGAFLOW_ROOT) not in sys.path:
    sys.path.insert(0, str(MANGAFLOW_ROOT))

__version__ = "1.0.0"

__all__ = [
    "STUDIO_ROOT",
    "WORKSPACE_ROOT",
    "MANGAFLOW_ROOT",
    "FRONTEND_DIST",
    "__version__",
]
