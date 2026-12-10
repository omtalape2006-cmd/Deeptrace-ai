"""Launch from the repository with: streamlit run app.py."""

from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

if __name__ == "__main__":
    if os.environ.get("DEEPTRACE_LEGACY_UI") == "1":
        from deeptrace.dashboard import main
    else:
        from deeptrace.studio import main
    main(PROJECT_ROOT)
