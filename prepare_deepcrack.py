#!/usr/bin/env python
# DeepCrack -> YOLO: converte máscaras de fissura em caixas (regra documentada)
# Regra R1 (fixa): binarizar máscara com limiar >127; remover componentes conexos
# com área < 40 px (ruído); cada componente restante => 1 caixa boundingRect.
# Componentes desconexos (ramificações/manchas separadas) viram caixas distintas;
# NÃO se faz merge nem caixa da imagem inteira.
import os, json, hashlib, sys
import cv2
import numpy as np

import argparse
parser = argparse.ArgumentParser(description="Converte as máscaras oficiais do DeepCrack em caixas YOLO.")
parser.add_argument("--source", required=True, help="Diretório com train_img, train_lab, test_img e test_lab")
parser.add_argument("--out", required=True)
args = parser.parse_args()
ROOT, OUT = args.source, args.out
MIN_AREA = 40
CLS = 0

manifest = []
for split in ["train", "test"]:
    img_dir, lab_dir = os.path.join(ROOT, f"{split}_img"), os.path.join(ROOT, f"{split}_lab" )
    out_img, out_lab = os.path.join(OUT, split, "images"), os.path.join(OUT, split, "labels")
    os.makedirs(out_img, exist_ok=True); os.makedirs(out_lab, exist_ok=True)
    for fn in sorted(os.listdir(img_dir)):
        base = os.path.splitext(fn)[0]
        mask_path = os.path.join(lab_dir, base + ".png")
        if not os.path.exists(mask_path):
            raise FileNotFoundError(mask_path)
        img = cv2.imread(os.path.join(img_dir, fn))
        mask = cv2.imread(mask_path, 0)
        h, w = mask.shape[:2]
        binary = (mask > 127).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < MIN_AREA:
                continue
            x2, y2 = min(x+bw, w), min(y+bh, h)
            x, y = max(x, 0), max(y, 0)
            bw, bh = x2-x, y2-y
            if bw < 2 or bh < 2:
                continue
            cx, cy = (x + bw/2)/w, (y + bh/2)/h
            boxes.append((cx, cy, bw/w, bh/h, int(x), int(y), int(bw), int(bh), int(area)))
        # copia imagem
        dst_img = os.path.join(out_img, fn)
        if not os.path.exists(dst_img):
            import shutil; shutil.copy2(os.path.join(img_dir, fn), dst_img)
        with open(os.path.join(out_lab, base + ".txt"), "w", encoding="utf-8") as f:
            for (cx, cy, nw, nh, *_) in boxes:
                f.write(f"{CLS} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
        with open(mask_path, "rb") as f:
            mh = hashlib.sha256(f.read()).hexdigest()
        manifest.append({
            "id": base, "split": split, "file": fn,
            "width": int(w), "height": int(h), "n_boxes": len(boxes),
            "mask_sha256": mh, "source": "DeepCrack (Liu et al., 2019)",
            "annotation_type": "binary_mask_to_boxes_rule_R1"
        })
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=1, ensure_ascii=False)

import collections
for split in ["train", "test"]:
    ms = [m for m in manifest if m["split"] == split]
    nb = sum(m["n_boxes"] for m in ms)
    zero = sum(1 for m in ms if m["n_boxes"] == 0)
    print(split, "imagens:", len(ms), "caixas:", nb, "sem_caixa:", zero, "media_boxes/img:", round(nb/len(ms), 2))
