"""Safe data-only RAR extraction and file inventory; execute no archive code."""
from pathlib import Path, PurePosixPath
import collections
import hashlib
import json
import re
import subprocess
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent/"run_outputs/fuas"
PATTERN=re.compile(r"/(\d{3})-(T2WI|CE)/(\d{3})_(t2wi|ce)_(\d+)\.jpeg$",re.I)

def main():
    archive=ROOT/"fuas.rar"
    listing=subprocess.check_output(["bsdtar","-tf",str(archive)],stderr=subprocess.DEVNULL).decode().splitlines()
    for name in listing:
        p=PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name:
            raise RuntimeError("Unsafe archive path")
    verbose=subprocess.check_output(["bsdtar","-tvf",str(archive)],stderr=subprocess.DEVNULL).decode().splitlines()
    if any(line and line[0] not in "-d" for line in verbose):
        raise RuntimeError("Links/special entries forbidden")
    selected=[name for name in listing if PATTERN.search('/'+name)]
    if not selected: raise RuntimeError("No expected MRI JPEGs")
    dest=ROOT/"extracted"
    if not dest.exists():
        dest.mkdir()
        paths=ROOT/"jpeg_members.txt";paths.write_text("\n".join(selected)+"\n")
        subprocess.run(["bsdtar","-xf",str(archive),"-C",str(dest),"--no-same-owner","--no-same-permissions","-T",str(paths)],check=True)
    rows=[];counts=collections.Counter();duplicates=collections.defaultdict(list)
    for name in selected:
        p=dest/name
        if not p.is_file() or p.is_symlink():raise RuntimeError("Missing/unsafe JPEG")
        m=PATTERN.search('/'+name);pid,modality=m[1],m[2].upper()
        if pid!=m[3]:raise RuntimeError("Patient naming mismatch")
        with Image.open(p) as im:
            im.load();size=list(im.size);mode=im.mode
        sha=hashlib.sha256(p.read_bytes()).hexdigest();duplicates[sha].append(name)
        rows.append({"patient":pid,"modality":modality,"index":int(m[5]),"path":str(p.relative_to(ROOT)),"size":size,"mode":mode,"sha256":sha})
        counts[modality]+=1
    rows.sort(key=lambda r:(r["modality"],r["patient"],r["index"]))
    audit={"n_images":len(rows),"n_patients":len({r['patient'] for r in rows}),"modality_counts":dict(counts),
        "dimensions":dict(collections.Counter(str(r['size']) for r in rows)),
        "duplicate_file_hash_groups":sum(len(v)>1 for v in duplicates.values()),
        "gt_pixel_masks_found":False,"code_executed":False,"privacy_status":"contact-sheet visual review pending; not all-frame OCR reviewed",
        "note":"No segmentation ground truth in selected image folders. JPEG slice ordering not verified DICOM geometry.","images":rows}
    (ROOT/"inventory.json").write_text(json.dumps(audit,indent=2))
    # Fixed IDs spread through cohort; no outcome-based cherry picking.
    chosen=[]
    for pid in ["001","025","050","075","100","125","150","175","200","225","250","275","300","308"]:
        items=[r for r in rows if r['patient']==pid and r['modality']=='T2WI']
        if items: chosen.append(items[len(items)//2])
    sheet=Image.new("RGB",(224*7,250*2),"#17212b");draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(chosen):
        im=Image.open(ROOT/row["path"]).convert("RGB").resize((224,224))
        x=(i%7)*224;y=(i//7)*250
        sheet.paste(im,(x,y));draw.text((x+5,y+227),f"T2 {row['patient']} slice {row['index']}",fill="white")
    sheet.save(ROOT/"privacy_contact_sheet.jpg")
    print(json.dumps({k:v for k,v in audit.items() if k!='images'},indent=2))

if __name__=="__main__":main()
