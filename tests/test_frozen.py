"""The test set, the gold facts and the baseline answers and tables must never change (compared with the baseline commit)."""
import subprocess
from conftest import ROOT, BASELINE

FROZEN = ["data/seeds.jsonl", "data/gold.jsonl", "data/gold_hop1.jsonl", "data/labels.json", "data/labels_hop1.json",
          "data/hop1.jsonl", "data/rag_subset.jsonl", "results/items.csv",
          "results/summary_overall.csv", "results/summary_region.csv", "results/summary_region_bin.csv",
          "results/summary_region_type.csv", "results/summary_subregion.csv", "results/summary_field.csv"] + [
    f"data/raw/gpt-5-{m}.jsonl" for m in ("mini_ar", "mini_ar_hop1", "mini_ar_rag", "mini_en", "mini_en_hop1",
                                           "mini_en_rag", "mini_en_s5", "nano_ar", "nano_en")]


def test_frozen_files_unchanged():
    r = subprocess.run(["git", "diff", "--stat", BASELINE, "--"] + FROZEN, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "", r.stdout + r.stderr


def test_no_new_file_is_merged_into_the_gold():
    # evaluate.score() globs data/gold*.jsonl and data/labels*.json: a new file with such a name would change the baseline
    names = sorted(p.name for pat in ("gold*.jsonl", "labels*.json") for p in (ROOT / "data").glob(pat))
    assert names == ["gold.jsonl", "gold_hop1.jsonl", "labels.json", "labels_hop1.json"]
