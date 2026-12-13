"""Tests run offline: src/ is importable and any attempt to call the LLM API fails the test."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

BASELINE = "dc70198"  # commit whose numbers are in the progress report
BASELINE_RAW = [ROOT / "data" / "raw" / f"{m}_{l}.jsonl" for m in ("gpt-5-mini", "gpt-5-nano") for l in ("en", "ar")]
