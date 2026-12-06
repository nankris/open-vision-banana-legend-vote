"""Pick ~20 street-scene COCO panoptic val2017 images and write semantic GT for a Cityscapes-like class set.
Run: python3 select_images.py data_dl/p0.parquet data_sel"""
import sys, io, json, numpy as np, pyarrow.parquet as pq
from PIL import Image
CLASSES = ["road","sidewalk","building","fence","traffic light","vegetation","sky",
           "person","car","bus","truck","bicycle","motorcycle"]
CAT2CLS = {149:0, 191:1, 197:2, 128:2, 185:3, 10:4, 184:5, 187:6, 1:7, 3:8, 6:9, 8:10, 2:11, 4:12}
def semantic(row):
    lab = np.array(Image.open(io.BytesIO(row["label"]["bytes"])).convert("RGB"), dtype=np.int64)
    ids = lab[...,0] + 256*lab[...,1] + 65536*lab[...,2]
    sem = np.full(ids.shape, 255, np.uint8)
    for s in row["segments_info"]:
        c = CAT2CLS.get(s["category_id"])
        if c is not None: sem[ids == s["id"]] = c
    return sem
if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    pf = pq.ParquetFile(src); cands = []
    for b in pf.iter_batches(batch_size=64, columns=["segments_info","image_id"]):
        for r in b.to_pylist():
            area = {}
            tot = sum(s["area"] for s in r["segments_info"])
            for s in r["segments_info"]:
                c = CAT2CLS.get(s["category_id"])
                if c is not None: area[c] = area.get(c,0)+s["area"]
            if not tot: continue
            fr = {c:a/tot for c,a in area.items()}
            if fr.get(0,0)>=0.10 and fr.get(6,0)>=0.03 and (fr.get(8,0)>0.005 or fr.get(7,0)>0.005) and len([c for c in fr if fr[c]>0.005])>=5:
                cands.append((r["image_id"], sum(fr.values()), len(fr)))
    print("candidates", len(cands))
    cands.sort(key=lambda x: (-x[2], -x[1], x[0]))
    pick = sorted(cands[:20], key=lambda x: x[0])
    ids = {p[0] for p in pick}; print("picked", [p for p in pick])
    import os; os.makedirs(out, exist_ok=True); meta = []
    for b in pf.iter_batches(batch_size=32):
        for r in b.to_pylist():
            if r["image_id"] not in ids: continue
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"); sem = semantic(r)
            assert sem.shape == (img.height, img.width)
            img.save(f"{out}/{r['image_id']:012d}.jpg", quality=95); Image.fromarray(sem).save(f"{out}/{r['image_id']:012d}_gt.png")
            meta.append({"image_id": r["image_id"], "w": img.width, "h": img.height,
                         "present": sorted(CLASSES[c] for c in np.unique(sem) if c != 255),
                         "labeled_frac": float((sem != 255).mean())})
    json.dump({"classes": CLASSES, "images": sorted(meta, key=lambda m: m["image_id"])}, open(f"{out}/meta.json","w"), indent=1)
