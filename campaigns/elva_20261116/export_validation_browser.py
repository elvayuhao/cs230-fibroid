"""Export all validation slices for existing Stage-2 best checkpoints.

Read-only Modal volume downloads, local MPS/CPU inference only. No optimizer,
new W&B run, remote mutation, training, or test-patient pixel access.
"""
from pathlib import Path
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import modal
import numpy as np
from PIL import Image
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from fibroid.data import load_meta, split_patients
from fibroid.metrics import dice_score
from fibroid.model import UNet

ROOT = Path(__file__).resolve().parent / "run_outputs"
OUT = ROOT / "results_browser_20261124"
CACHE = OUT / "validation_cache"
ASSETS = OUT / "dist/assets/validation"
ARM_IDS = {"control":"koxi39er", "random5":"qgwznhye", "rsc5":"9iroo2eh"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def infer(model, images, device):
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(images[i:i+32].copy()).float().unsqueeze(1).to(device)))[:,0].cpu().numpy()
                           for i in range(0, len(images), 32)])


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    meta = load_meta(ROOT / "stage3_qc_v1/cache")
    train_ids, val_ids, test_ids = split_patients(meta, 0)
    assert (len(train_ids),len(val_ids),len(test_ids)) == (204,36,60)
    assert not (set(val_ids) & set(test_ids))
    audit = json.loads((ROOT / "stage2_verified/verified_comparison.json").read_text())
    volume = modal.Volume.from_name("umd-fibroid", create_if_missing=False)
    def download(pid):
        assert pid in val_ids and pid not in test_ids
        dest = CACHE / f"{pid}.npz"
        if not dest.exists():
            with dest.open("xb") as f:
                for chunk in volume.read_file(f"/cache256/{pid}.npz"):
                    f.write(chunk)
        with np.load(dest) as d:
            assert d["image"].shape == d["mask"].shape and d["image"].shape[1:] == (256,256)
            assert np.isfinite(d["image"]).all()
        print("CACHE", pid, dest.stat().st_size, flush=True)
        return {"id":pid, "sha256":sha(dest)}
    cache_records = list(ThreadPoolExecutor(max_workers=3).map(download, val_ids))
    result = {"date":"2026-11-24", "split":"validation", "test_pixels_loaded":False,
              "new_training":False, "paid_gpu_jobs":False, "threshold":.5,
              "cache":cache_records, "patients":[], "models":{}}
    for pid in val_ids:
        with np.load(CACHE / f"{pid}.npz") as d:
            images = d["image"].astype(np.float32); truth = d["mask"] == 3
        dest = ASSETS / pid; dest.mkdir(exist_ok=True)
        slices=[]
        for z in range(len(images)):
            x=images[z]; lo, hi=float(x.min()),float(x.max())
            display=np.rint(255*(x-lo)/max(hi-lo,1e-8)).clip(0,255).astype(np.uint8)
            Image.fromarray(display).save(dest / f"input_{z:03}.png")
            Image.fromarray(truth[z].astype(np.uint8)*255).save(dest / f"truth_{z:03}.png")
            slices.append({"z":z,"input":f"assets/validation/{pid}/input_{z:03}.png",
                           "truth":f"assets/validation/{pid}/truth_{z:03}.png", "gt_pixels":int(truth[z].sum())})
        result["patients"].append({"id":pid,"slices":slices,"largest_gt_slice":int(truth.sum((1,2)).argmax()),"models":{}})
    device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(4)
    for arm,rid in ARM_IDS.items():
        directory=next((ROOT / "stage2_downloads" / arm).glob("*/fold0"))
        ckpath=directory / "best.pt"
        expected_hash=audit["arms"][arm]["checkpoint_sha256"]["best"]
        assert sha(ckpath)==expected_hash
        ck=torch.load(ckpath,map_location="cpu",weights_only=False)
        model=UNet(1,variant="standard").to(device).eval()
        model.load_state_dict(ck["model"])
        original_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        saved=json.loads((directory/"validation_diagnostics.json").read_text())["best"]["patients"]
        saved={p["id"]:p for p in saved}
        assert set(saved)==set(val_ids)
        differences=[]
        for patient in result["patients"]:
            pid=patient["id"]
            with np.load(CACHE/f"{pid}.npz") as d:
                images=d["image"].astype(np.float32); truth=d["mask"]==3
            prob=infer(model,images,device)
            used_device=str(device)
            score=dice_score(prob>=.5,truth)
            if abs(score-saved[pid]["dice"])>1e-4:
                model.to("cpu")
                prob=infer(model,images,"cpu")
                score=dice_score(prob>=.5,truth); used_device="cpu (parity fallback)"
                model.to(device)
            assert np.isfinite(prob).all()
            delta=abs(score-saved[pid]["dice"])
            # These are newly rendered local predictions, not original CUDA
            # probability volumes (which were not saved). Record all differences;
            # do not relabel a cross-backend mismatch as exact reproduction.
            # Stop on material discrepancies pending investigation.
            assert delta<=.005, ("material reproduction discrepancy",arm,pid,score,saved[pid]["dice"])
            differences.append(delta)
            preds=[]
            for z in range(len(images)):
                pred=prob[z]>=.5
                file=ASSETS/pid/f"{arm}_{z:03}.png"
                Image.fromarray(pred.astype(np.uint8)*255).save(file)
                preds.append({"prediction":f"assets/validation/{pid}/{arm}_{z:03}.png",
                              "slice_dice":dice_score(pred,truth[z]),"pred_pixels":int(pred.sum())})
            patient["models"][arm]={"patient_dice":score, "saved_patient_dice":saved[pid]["dice"],
                                      "device":used_device,"dice_delta":score-saved[pid]["dice"],
                                      "within_1e4":delta<=1e-4,"slices":preds}
            print("PREDICT",arm,pid,"Dice",round(score,6),"delta",delta,flush=True)
        assert all(torch.equal(v.detach().cpu(),original_state[k]) for k,v in model.state_dict().items())
        assert sha(ckpath)==expected_hash
        result["models"][arm]={"run_id":rid,"epoch":ck["epoch"],"sha256":expected_hash,
                               "max_patient_dice_delta":max(differences),
                               "patients_outside_1e4":sum(d>1e-4 for d in differences),
                               "render_note":"Recomputed locally from unchanged checkpoint; use original saved scores for reported results, not these display-export scores.",
                               "mean_dice":float(np.mean([p["models"][arm]["patient_dice"] for p in result["patients"]]))}
        (OUT/"full_validation_export.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    result["complete"]=True
    result["n_patients"]=len(result["patients"])
    result["n_slices"]=sum(len(p["slices"]) for p in result["patients"])
    (OUT/"full_validation_export.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("COMPLETE",result["n_patients"],result["n_slices"],"slices",result["models"],flush=True)


if __name__=="__main__":
    main()
