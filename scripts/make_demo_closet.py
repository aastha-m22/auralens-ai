"""
Generate a visually-varied demo closet and build an index from it, so the
interactive UI has something to play with immediately (zero-setup demo).

Creates several colour/style families across all slots, renders simple but
distinct item thumbnails, and builds the FAISS index.

    AURALENS_EMBED_BACKEND=hash PYTHONPATH=. python scripts/make_demo_closet.py
"""
import os, numpy as np, cv2
from pathlib import Path
from auralens.core import get_embedder, VectorIndex, Item

OUT_IMG = Path("static/closet")
OUT_IDX = "./data/index"

# style families with coherent palettes
FAMILIES = {
    "monochrome":  {"top":(235,235,235),"bottom":(30,30,30),"shoes":(20,20,20),"outerwear":(60,60,60)},
    "earthy":      {"top":(205,180,140),"bottom":(95,70,45),"shoes":(70,50,35),"outerwear":(120,95,60)},
    "navy_crisp":  {"top":(240,240,245),"bottom":(35,45,80),"shoes":(25,30,55),"outerwear":(45,55,95)},
    "warm_sunset": {"top":(230,150,90),"bottom":(140,60,50),"shoes":(90,40,35),"outerwear":(200,110,70)},
    "cool_mint":   {"top":(200,230,220),"bottom":(60,110,100),"shoes":(40,70,65),"outerwear":(110,160,150)},
}
SLOTS = ["top","bottom","shoes","outerwear"]

def thumb(rgb, slot, label):
    img = np.full((160,160,3), rgb[::-1], np.uint8)  # BGR
    # simple slot-distinct silhouette
    c = tuple(int(x*0.78) for x in rgb[::-1])
    if slot=="top": cv2.rectangle(img,(45,40),(115,110),c,-1)
    elif slot=="bottom": cv2.rectangle(img,(55,50),(105,130),c,-1)
    elif slot=="shoes": cv2.ellipse(img,(80,110),(45,22),0,0,360,c,-1)
    else: cv2.rectangle(img,(38,38),(122,120),c,-1); cv2.rectangle(img,(74,38),(86,120),rgb[::-1],-1)
    cv2.putText(img,label,(8,150),cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,255,255),1,cv2.LINE_AA)
    return img

def main():
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    emb = get_embedder()
    idx = VectorIndex(dim=emb.dim)
    items, imgs = [], []
    for fam, palette in FAMILIES.items():
        for slot in SLOTS:
            rgb = palette[slot]
            label = f"{fam[:4]}-{slot[:3]}"
            img = thumb(rgb, slot, label)
            iid = f"{slot}-{fam}"
            fname = OUT_IMG / f"{iid}.png"
            cv2.imwrite(str(fname), img)
            items.append(Item(id=iid, category=slot, title=f"{fam.replace('_',' ')} {slot}",
                              image_path=f"/static/closet/{iid}.png", source="catalog",
                              extra={"family": fam}))
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    idx.add(emb.embed_images(imgs), items)
    idx.save(OUT_IDX)
    print(f"demo closet: {len(items)} items across {len(FAMILIES)} families -> {OUT_IDX}")
    print(f"thumbnails -> {OUT_IMG}")

if __name__ == "__main__":
    main()
