import subprocess
import sys
from pathlib import Path

main_script = Path(__file__).resolve().with_name("QS_Score_Tier_predictor.py")
if not main_script.exists():
    raise FileNotFoundError(f"Main app file not found: {main_script}")

cmd = [sys.executable, "-m", "streamlit", "run", str(main_script), "--server.headless", "true"]
raise SystemExit(subprocess.call(cmd))
