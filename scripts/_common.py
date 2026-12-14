import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"
RESULTS = ROOT / "results"
HOURLY = DATA / "process_hourly.parquet"
