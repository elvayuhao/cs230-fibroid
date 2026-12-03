"""Frozen UMD model on a predeclared external qualitative subset. No GT/metrics."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from fibroid.model import UNet
from fibroid.experiment import atomic_write_json,file_sha256

ROOT=Path(__file__).resolve().parent/"run_outputs/fuas"
IDS=["001","025","050","075","100","125","150","175","200","225","250","275","300","308"]
CKPT=REPO/"campaigns/elva_20261116/run_outputs/stage2_downloads/control/standard_control_s1_f0_1479f0ea9c5743e8/fold0/best.pt"

def main():
    out=ROOT/"external_frozen_v2"
    if out.exists():raise RuntimeError("Refusing overwrite/implicit rerun")
    out.mkdir()
    torch.set_num_threads(4)
    model=UNet(1)
    obj=torch.load(CKPT,map_location="cpu",weights_only=False)
    model.load_state_dict(obj["model"]);model.eval()
    inventory=json.loads((ROOT/"inventory.json").read_text())
    selected=[r for r in inventory["images"] if r["patient"] in IDS and r["modality"]=="T2WI"]
    rows=[]
    for pid in IDS:
        scans=sorted([r for r in selected if r["patient"]==pid],key=lambda r:r["index"])
        if not scans:continue
        originals=[np.array(Image.open(ROOT/r["path"]).convert("L"),np.float32) for r in scans]
        shapes={im.shape for im in originals}
        if len(shapes)!=1:raise RuntimeError(f"Variable shape inside {pid}; manual series audit needed")
        volume=np.stack(originals)
        lo,hi=np.percentile(volume,[.5,99.5]);volume=np.clip(volume,lo,hi)
        volume=(volume-volume.mean())/(volume.std()+1e-6)
        inputs=F.interpolate(torch.from_numpy(volume.astype(np.float32))[:,None],size=(256,256),mode="bilinear",antialias=True)
        with torch.inference_mode():
            probs=torch.cat([model(b).sigmoid()[:,0].cpu() for b in inputs.split(8)]).numpy()
        if not np.isfinite(probs).all():raise RuntimeError("Nonfinite external predictions")
        np.savez_compressed(out/f"{pid}.npz",probability=probs,inputs=inputs[:,0].numpy())
        for j,(scan,prob) in enumerate(zip(scans,probs)):
            # Display processed grayscale, fixed color probability scale, not confidence/GT.
            raw=np.array(Image.fromarray(originals[j]).resize((256,256),Image.Resampling.BILINEAR))
            gray=np.clip(raw,0,255).astype(np.uint8);rgb=np.repeat(gray[...,None],3,axis=-1)
            pred=prob>=.5;overlay=rgb.copy()
            overlay[pred]=(.45*overlay[pred]+.55*np.array([255,205,35])).astype(np.uint8)
            heat=np.stack([prob,np.zeros_like(prob),1-prob],axis=-1)
            heat=(.5*rgb+.5*heat*255).astype(np.uint8)
            filename=f"{pid}_{scan['index']:03d}.jpg"
            Image.fromarray(np.concatenate([rgb,overlay,heat],axis=1)).save(out/filename,quality=90)
            rows.append({"patient":pid,"slice":scan["index"],"image":filename,
                "prediction_pixels":int(pred.sum()),"max_score":float(prob.max()),
                "source_sha256":scan["sha256"],"ground_truth":None})
        print(f"EXTERNAL {pid}: {len(scans)} slices, no reference masks",flush=True)
    report={"status":"complete_qualitative_only","model":"Stage-2 control best epoch 8",
        "checkpoint_sha256":file_sha256(CKPT),"checkpoint_source":str(CKPT),"threshold":.5,
        "cohort":"FUAS public 32508117","license":"CC BY 4.0","patient_ids":IDS,
        "n_patients":len(IDS),"n_slices":len(rows),"ground_truth_available":False,
        "preprocessing":"JPEG gray; per-patient .5/99.5 clipping + z-score; bilinear 256x256. Aspect ratio is warped to match old model; not an optimized external preprocessing.",
        "limitations":["No Dice/recall/accuracy without reference masks","Series labeling uses folder names; acquisition/orientation unverified",
            "JPEG images are not raw MRI intensity/geometry","No clinical validation","Reviewed qualitative subset is now development data, not an untouched test set",
            "Only central contact-sheet frames visually checked for burn-in; all local images not uploaded automatically"],
        "panel_order":["input JPEG","predicted foreground yellow","sigmoid score blue=0/red=1 (uncalibrated)"],"rows":rows}
    atomic_write_json(out/"results.json",report)
    # Public data audit and numerical output summary only. Remote image upload
    # deliberately limited until all displayed frames receive privacy review.
    import wandb
    run=wandb.init(entity="elvayu-stanford-university",project="umd-fibroid",group="elva_20261127_external",
        name="FUAS-frozen-control-qualitative",job_type="external_qualitative",
        config={k:v for k,v in report.items() if k!='rows'},dir=str(out),settings=wandb.Settings(base_url="https://api.forge.coreweave.com"))
    table=wandb.Table(columns=["patient","slice","predicted_pixels","max_sigmoid_score","ground_truth"])
    for row in rows:table.add_data(row["patient"],row["slice"],row["prediction_pixels"],row["max_score"],"unavailable")
    run.log({"external/output_inventory":table,"external/n_patients":len(IDS),"external/n_slices":len(rows)})
    artifact=wandb.Artifact(f"fuas-external-audit-{run.id}",type="external-qualitative-audit")
    artifact.add_file(str(out/"results.json"));artifact.add_file(str(ROOT/"download_audit.json"))
    run.log_artifact(artifact)
    atomic_write_json(out/"wandb.json",{"id":run.id,"url":f"https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/{run.id}",
        "images_uploaded":False,"local_all_selected_outputs":True})
    run.finish()

if __name__=="__main__":main()
