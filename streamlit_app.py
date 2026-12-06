"""Streamlit entrypoint for VoiceGuard (supports `streamlit run streamlit_app.py`)."""

import sys
from pathlib import Path

# Ensure `src/` is on sys.path when deployed directly to Streamlit Community Cloud
src_dir = Path(__file__).parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from voiceguard.dashboard import render_dashboard  # noqa: E402

render_dashboard()

