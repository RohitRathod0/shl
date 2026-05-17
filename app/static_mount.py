"""
app/static_mount.py — Conditionally mount built React frontend as StaticFiles.

Called from app/main.py after all API routes are registered. Mounting is
conditional so the backend starts cleanly even without a built frontend.
"""

from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)

FRONTEND_DIST = Path(__file__).parent.parent / "frontend" / "dist"


def mount_frontend(app) -> None:
    """Mount the React build at /app if frontend/dist exists."""
    if FRONTEND_DIST.exists():
        from fastapi.staticfiles import StaticFiles
        app.mount("/app", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
        logger.info("Frontend mounted", path=str(FRONTEND_DIST), url="/app")
    else:
        logger.warning(
            "Frontend not built — run 'npm run build' inside frontend/ to enable the UI",
            expected_path=str(FRONTEND_DIST),
        )
