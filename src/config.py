from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
for folder in (PROCESSED, MODELS, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)
