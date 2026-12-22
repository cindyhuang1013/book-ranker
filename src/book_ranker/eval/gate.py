import hashlib
import json

from book_ranker.config import resolve

HASHED_SECTIONS = ["retrieval", "ranking", "scoring"]


def config_hash(cfg: dict) -> str:
    payload = json.dumps({s: cfg.get(s) for s in HASHED_SECTIONS}, sort_keys=True)
    h = hashlib.sha256(payload.encode())
    for key in ("queries_path", "qrels_path"):
        path = resolve(cfg["eval_set"][key])
        if path.exists():
            h.update(path.read_bytes())
    return h.hexdigest()[:12]


def check_gate(results: dict, baseline: dict | None, cfg: dict) -> list[str]:
    
    # Check whether the evaluation results are up to date.
    errors = []
    if results.get("config_hash") != config_hash(cfg):
        errors.append(
            "eval/results.json is stale: ranking config or eval set changed. Run `make eval`."
        )

    g = cfg["gate"]
    try:
        current = results["sets"]["test"]["methods"][g["method"]][g["metric"]]
    except KeyError:
        return errors + [f"results.json has no test/{g['method']}/{g['metric']}"]

    # Compare the current test score with the baseline.
    if baseline:
        base = baseline["sets"]["test"]["methods"][g["method"]][g["metric"]]
        if current < base - g["max_drop"]:
            errors.append(
                f"{g['method']} {g['metric']} regressed: {current:.4f} < baseline {base:.4f} "
                f"(allowed drop {g['max_drop']})"
            )
    return errors