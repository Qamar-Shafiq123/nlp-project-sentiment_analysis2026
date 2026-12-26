import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "models" / "metrics.json"


def load_metrics():
    if not METRICS_PATH.exists():
        raise FileNotFoundError("Metrics not found. Train the model first.")
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


if __name__ == "__main__":
    print(json.dumps(load_metrics(), indent=2))
