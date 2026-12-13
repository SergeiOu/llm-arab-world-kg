"""Print what the API key has spent and has left (OpenRouter), and append it to the experiment log.
Usage: python src/budget.py ["note for the log"]"""
import datetime, os, sys
from pathlib import Path
import requests
import config  # noqa: F401  (loads .env)

LOG = Path(__file__).parent.parent / "docs" / "budget_log.csv"


def usage():
    r = requests.get(os.environ["OPENAI_BASE_URL"].rstrip("/") + "/key",
                     headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}, timeout=30)
    r.raise_for_status()
    d = r.json()["data"]
    return round(d["usage"], 4), round(d["limit_remaining"], 4)


if __name__ == "__main__":
    used, left = usage()
    note = sys.argv[1] if len(sys.argv) > 1 else ""
    if not LOG.exists():
        LOG.write_text("time,used_usd,remaining_usd,note\n", encoding="utf-8")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f'{datetime.datetime.now():%Y-%m-%d %H:%M},{used},{left},"{note}"\n')
    print(f"used ${used}, remaining ${left}  {note}")
