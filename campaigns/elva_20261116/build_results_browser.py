"""Build an offline, read-only evidence browser. No cloud writes or inference."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import numpy as np
from PIL import Image
import wandb

ROOT=Path(__file__).resolve().parent / "run_outputs"
OUT=ROOT / "results_browser_20261124"
DIST=OUT / "dist"
REPO=Path(__file__).resolve().parents[2]
STAGE1={"40vxu4f2":"A_standard", "tbiqu9kt":"B_random", "32vbm2nf":"C_importance"}
STAGE2={"koxi39er":"control", "qgwznhye":"random5", "9iroo2eh":"rsc5"}
BN={"sbt7gcqj":"W0", "e15mi2i4":"A", "jwvpr5to":"B", "r6z6z5bj":"C"}


def read(p): return json.loads(p.read_text())


def main():
    (DIST/"assets/media").mkdir(parents=True,exist_ok=True)
    inv=read(OUT/"wandb_inventory.json")
    snapshot=read(ROOT/"milestone_v1/wandb_snapshot.json")
    old={r["id"]:r for r in snapshot["runs"]}
    api=wandb.Api(overrides={"base_url":"https://api.forge.coreweave.com"},timeout=30)
    local_pngs={p.name:p for p in ROOT.rglob("*.png") if OUT not in p.parents}
    data={"checked":"2026-11-24", "runs":[], "patient_tables":[],"figures":[],"overlays":[],
          "kuba_status":inv["projects"]["Kuba"]["status"], "kuba_error":inv["projects"]["Kuba"].get("error"),
          "kuba_commit":"5fa7f8f888c9cc51bee53bf05db074dfe2749a4e", "errors":[]}
    remotes={}
    def remote(r):
        if r["id"] not in remotes:
            remotes[r["id"]]=api.run(f"elvayu-stanford-university/umd-fibroid/{r['id']}")
        return remotes[r["id"]]
    def get_file(r,name):
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        if name.endswith(".png") and Path(name).name in local_pngs:
            return local_pngs[Path(name).name]
        local=OUT/"remote_files"/r["id"]/name
        if not local.exists():
            remote(r).file(name).download(root=str(OUT/"remote_files"/r["id"]),replace=False)
        return local
    def asset(r,name,mask=False):
        src=get_file(r,name)
        digest=hashlib.sha256(src.read_bytes()).hexdigest()[:24]
        relative=f"assets/media/{digest}{'_binary' if mask else ''}.png"
        dest=DIST/relative
        if not dest.exists():
            if mask:
                raw=np.asarray(Image.open(src))
                assert raw.ndim==2 and set(np.unique(raw)).issubset({0,1})
                Image.fromarray((raw>0).astype(np.uint8)*255).save(dest)
            else: shutil.copyfile(src,dest)
        return relative
    def add_patients(r,phase,split,patients,source):
        records=[]
        for p in patients:
            lesions=p.get("lesions",[])
            records.append({"id":p["id"],"dice":p["dice"],"fp":p.get("false_positives"),
                            "n_lesions":len(lesions) if "lesions" in p else None,
                            "n_detected":sum(x.get("detected",x.get("score",0)>=.5) for x in lesions) if "lesions" in p else None})
        data["patient_tables"].append({"run_id":r["id"],"owner":"Elva","name":r["name"],"phase":phase,
                                       "split":split,"source":str(source),"patients":records,
                                       "mean_dice":float(np.mean([p["dice"] for p in records]))})
    for r in inv["projects"]["Elva"]["runs"]:
        rid=r["id"]
        if rid in ["6tbca3qe","ynhi13rm"]: category="Smoke / connectivity (not scientific)"
        elif rid in STAGE1: category="Stage 1: 25% suppression"
        elif rid in STAGE2: category="Stage 2: 5% suppression + frozen BN"
        elif rid in BN or rid=="8vuwwd2u": category="BatchNorm diagnostic"
        elif rid in ["rl7crvsw","fu57cgpo"]: category="Stage 3: counterfactual diagnostics (training cases)"
        elif rid in ["njyfb6i0","j92gg8w1"]: category="Evidence / comparisons"
        else: category="Historical baseline runs"
        history=old.get(rid,{}).get("history",[])
        history=[{k:v for k,v in row.items() if isinstance(v,(int,float)) and not k.startswith("_")} for row in history]
        entry={k:r[k] for k in ["id","name","group","state","created_at","url","config"]}
        entry.update(owner="Elva",category=category,history=history,history_captured="2026-11-17",
                     summary={k:v for k,v in r["summary"].items() if isinstance(v,(int,float,str,bool)) or v is None})
        data["runs"].append(entry)
        for f in r["files"]:
            if f["name"].endswith("/test.json"):
                p=get_file(r,f["name"]); obj=read(p)
                ti=next(i for i,x in enumerate(obj["thresholds"]) if abs(x-.5)<1e-8)
                patients=[]
                for patient in obj["patients"]:
                    q=dict(patient);q["false_positives"]=q["false_positives"][ti]
                    q["lesions"]=[x for x in obj["lesions"] if x["patient"]==q["id"]]
                    patients.append(q)
                assert len(patients)==60
                assert abs(np.mean([p["dice"] for p in patients])-r["summary"]["test_dice"])<1e-8
                add_patients(r,"best checkpoint","test (historical, already evaluated)",patients,p)
        if rid in STAGE1:
            p=next((ROOT/"elva_campaign_20261116/pilot_abc"/STAGE1[rid]).glob("*/fold0/validation_diagnostics.json"))
            add_patients(r,"best post-update","validation",read(p)["patients"],p)
        if rid in STAGE2:
            p=next((ROOT/"stage2_downloads"/STAGE2[rid]).glob("*/fold0/validation_diagnostics.json"))
            for phase in ["best","final"]: add_patients(r,phase,"validation",read(p)[phase]["patients"],p)
        if rid in BN:
            p=ROOT/"elva_campaign_20261116/bn_recalibration_v1/bn_recalibration_v1"/BN[rid]/"patient_diagnostics.json"
            for phase in ["before","after"]: add_patients(r,phase,"validation",read(p)[phase+"_patients"],p)
        for key,v in r["summary"].items():
            if not isinstance(v,dict): continue
            try:
                if v.get("_type")=="images/separated":
                    for i,filename in enumerate(v["filenames"]):
                        caption=v.get("captions",[])[i] if len(v.get("captions",[]))>i else f"{key} {i+1}"
                        item={"run_id":rid,"key":key,"caption":caption,"image":asset(r,filename)}
                        if v.get("all_masks"):
                            m=v["all_masks"][i]
                            item.update(truth=asset(r,m["ground_truth"]["path"],True),prediction=asset(r,m["prediction"]["path"],True),split="validation")
                            data["overlays"].append(item)
                        else:
                            item["split"]="training diagnostic" if rid in ["rl7crvsw","fu57cgpo"] or "stage3" in key else "mixed evidence; see figure labels"
                            data["figures"].append(item)
                elif v.get("_type")=="image-file":
                    data["figures"].append({"run_id":rid,"key":key,"caption":key,"image":asset(r,v["path"]),"split":"see figure labels"})
            except Exception as e:
                data["errors"].append({"run_id":rid,"key":key,"error":str(e)[:200]})
        print("INDEXED",rid,r["name"],flush=True)
    p=OUT/"full_validation_export.json"
    if p.exists() and read(p).get("complete"):
        full=read(p)
        data["full_validation"]={k:full[k] for k in ["date","split","test_pixels_loaded","threshold","patients","models","n_patients","n_slices"]}
        # Pre-render transparent scientific overlays: file:// works without
        # browser canvas pixel access or any network / external dependencies.
        def colored_mask(path, color, suffix):
            dest=DIST/Path(path).with_name(Path(path).stem+suffix+".png")
            mask=np.asarray(Image.open(DIST/path))>0
            if not dest.exists():
                rgba=np.zeros((*mask.shape,4),dtype=np.uint8)
                rgba[mask]=[*color,155]
                Image.fromarray(rgba).save(dest)
            return str(dest.relative_to(DIST)),mask
        for patient in data["full_validation"]["patients"]:
            for index,slice_data in enumerate(patient["slices"]):
                slice_data["truth_color"],gt=colored_mask(slice_data["truth"],(56,220,235),"_cyan")
                for arm,model in patient["models"].items():
                    record=model["slices"][index]
                    record["prediction_color"],pred=colored_mask(record["prediction"],(255,211,74),"_yellow")
                    dest=DIST/Path(record["prediction"]).with_name(f"{arm}_{index:03d}_error.png")
                    if not dest.exists():
                        rgba=np.zeros((*gt.shape,4),dtype=np.uint8)
                        rgba[gt&pred]=[78,218,139,175]
                        rgba[gt&~pred]=[56,220,235,200]
                        rgba[~gt&pred]=[255,95,145,200]
                        Image.fromarray(rgba).save(dest)
                    record["error"]=str(dest.relative_to(DIST))
    else:
        data["full_validation"]=None
    for overlay in data["overlays"]:
        for key,color in [("truth",(56,220,235)),("prediction",(255,211,74))]:
            src=DIST/overlay[key]
            dest=src.with_name(src.stem+"_color_"+key+".png")
            if not dest.exists():
                mask=np.asarray(Image.open(src))>0
                rgba=np.zeros((*mask.shape,4),dtype=np.uint8);rgba[mask]=[*color,165]
                Image.fromarray(rgba).save(dest)
            overlay[key+"_color"]=str(dest.relative_to(DIST))
    data["coverage"]={"run_count":len(data["runs"]),"patient_tables":len(data["patient_tables"]),
                       "patient_records":sum(len(t["patients"]) for t in data["patient_tables"]),
                       "saved_overlay_records":len(data["overlays"]),"saved_figures":len(data["figures"])}
    (OUT/"browser_data.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    (DIST/"data.js").write_text("window.RESULTS = "+json.dumps(data,allow_nan=False).replace("<","\\u003c")+";\n")
    print("COVERAGE",data["coverage"],"ERRORS",data["errors"],"FULL_VALIDATION",bool(data["full_validation"]),flush=True)


if __name__=="__main__": main()
