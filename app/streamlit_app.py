"""Streamlit Cloud entry point: the UI itself lives in ``scout/ui/streamlit_app.py``.

Local use: ``scout ui`` (or ``streamlit run app/streamlit_app.py`` from the repo root).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.ui.streamlit_app import main  # noqa: E402

main()
