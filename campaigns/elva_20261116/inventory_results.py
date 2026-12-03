"""Read-only W&B inventory for the separate results browser. Never starts a run."""
from pathlib import Path
import json
import math
import wandb

OUT = Path(__file__).resolve().parent / "run_outputs/results_browser_20261124"
CONFIG_KEYS = {"model", "architecture", "slices", "fold", "folds", "seed", "epochs", "lr", "learning_rate", "batch_size", "weight_decay", "dropout_p", "dropblock_keep_prob", "dropblock_size", "skip_drop_prob", "suppress", "suppress_ratio", "method", "variant", "validation_only", "warm_start_sha256", "frozen_bn_running_stats", "bn_affine_trainable", "source_commit", "split_hash", "n_train_patients", "n_val_patients", "n_test_patients_not_loaded", "run_type", "additional_epochs"}


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main():
    OUT.mkdir(exist_ok=True)
    api = wandb.Api(overrides={"base_url":"https://api.forge.coreweave.com"}, timeout=30)
    inventory = {"checked_date":"2026-11-24", "remote_writes":False, "projects":{}}
    for owner, entity in [("Elva", "elvayu-stanford-university"), ("Kuba", "mutiti-stanford-university")]:
        project = {"entity":entity, "runs":[], "status":"checking"}
        inventory["projects"][owner] = project
        try:
            for r in api.runs(f"{entity}/umd-fibroid", per_page=100):
                summary = r.summary._json_dict
                entry = {"id":r.id, "name":r.name, "group":r.group,
                         "state":r.state, "created_at":r.created_at,
                         "url":f"https://forge.coreweave.com/wandb/{entity}/umd-fibroid/runs/{r.id}",
                         "config":{k:v for k,v in r.config.items() if k in CONFIG_KEYS},
                         "summary":{k:v for k,v in summary.items() if not k.startswith("_")},
                         "files":[{"name":f.name, "size":f.size} for f in r.files()]}
                project["runs"].append(clean(entry))
                print(owner, r.id, r.name, r.state, "files", len(entry["files"]), flush=True)
            project["status"] = "accessible"
        except Exception as e:
            project["status"] = "unavailable"
            project["error"] = type(e).__name__ + ": " + str(e).split("\n")[0][:250]
            print(owner, project["status"], project["error"], flush=True)
        (OUT / "wandb_inventory.json").write_text(json.dumps(clean(inventory), indent=2, allow_nan=False) + "\n")
    print("INVENTORY", str(OUT / "wandb_inventory.json"), flush=True)


if __name__ == "__main__":
    main()
