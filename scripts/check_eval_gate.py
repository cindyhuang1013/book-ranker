import json
import sys

from book_ranker.config import load_config, resolve
from book_ranker.eval.gate import check_gate


def main(strict: bool) -> int:
    cfg = load_config()
    results_path = resolve(cfg["eval"]["results_path"])
    baseline_path = resolve(cfg["eval"]["baseline_path"])

    if not results_path.exists():
        print("WARNING: eval/results.json not found. Run `make eval` and commit it.")
        return 1 if strict else 0

    results = json.loads(results_path.read_text())
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    errors = check_gate(results, baseline, cfg)
    for e in errors:
        print(f"FAIL: {e}")
    if not errors:
        print("Eval gate passed.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(strict="--strict" in sys.argv))
