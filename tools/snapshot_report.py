"""Summary of the snapshot log: python -m tools.snapshot_report"""
import csv
import json
import statistics
from pathlib import Path

LOG = Path("results/snapshots_log.csv")


def main():
    with open(LOG, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"{'file':32} {'rot':>5} {'dist':>5} {'light':8} {'sharp':>7} {'bright':>7} {'prep ms':>8} {'ink':>6} {'acc':>5}")
    for r in rows:
        print(f"{r['file']:32} {r['rotation_deg']:>5} {r['distance_cm']:>5} {r['light']:8} "
              f"{float(r['sharpness']):7.0f} {float(r['brightness']):7.0f} "
              f"{float(r['preprocess_ms']):8.2f} {float(r['ink_fraction']):6.3f} "
              f"{r['reading_accuracy'] or '-':>5}")
    summary = {"snapshots": len(rows),
               "preprocess_ms_median": statistics.median(float(r["preprocess_ms"]) for r in rows),
               "sharpness_min": min(float(r["sharpness"]) for r in rows),
               "with_reading_accuracy": sum(1 for r in rows if r["reading_accuracy"])}
    Path("results/snapshots_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
