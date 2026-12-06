#!/usr/bin/env python
# Passo 1: inferência no teste DeepCrack e dump de predições (conf>=0.05, max_det=50, NMS IoU 0.6)
import os, json, time, pickle, sys
import cv2
import numpy as np

import argparse
parser = argparse.ArgumentParser(description="Executa a inferência do v4 no teste oficial DeepCrack.")
parser.add_argument("--weights", required=True)
parser.add_argument("--data", required=True, help="Saída da conversão de máscaras")
parser.add_argument("--out", required=True)
args = parser.parse_args()
PT, DATA, OUT = args.weights, args.data, args.out
os.makedirs(OUT, exist_ok=True)
SAT_REJECT = 70

from ultralytics import YOLO
model = YOLO(PT)
img_dir = os.path.join(DATA, "test", "images")
lab_dir = os.path.join(DATA, "test", "labels")
files = sorted(os.listdir(img_dir))

def load_gt(label_path, w, h):
    boxes = []
    if os.path.exists(label_path):
        for line in open(label_path):
            p = line.split()
            if len(p) != 5: continue
            _, cx, cy, bw, bh = map(float, p)
            boxes.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
    return boxes

records = []
t_infer, t_filter = [], []
start_idx = 0
dump_path = os.path.join(OUT, "preds_dump.pkl")
if os.path.exists(dump_path):
    raise FileExistsError("Escolha uma pasta de saída nova para a inferência")
files = files[start_idx:]
import faulthandler, traceback
faulthandler.enable()
for idx_off, fn in enumerate(files):
    idx = start_idx + idx_off
    print(f">> {idx+1}/{len(files)} {fn}", flush=True)
    ipath = os.path.join(img_dir, fn)
    img = cv2.imdecode(np.fromfile(ipath, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Falha ao ler {ipath}")
    h, w = img.shape[:2]
    t0 = time.perf_counter()
    res = model.predict(source=img, device="cpu", conf=0.05, iou=0.6, imgsz=640, verbose=False, max_det=50)[0]
    t_infer.append(time.perf_counter()-t0)
    pboxes = res.boxes.xyxy.cpu().numpy().tolist() if res.boxes is not None and len(res.boxes) else []
    scores = res.boxes.conf.cpu().numpy().tolist() if res.boxes is not None and len(res.boxes) else []
    t1 = time.perf_counter()
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if pboxes else None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if pboxes else None
    preds = []
    for b, s in zip(pboxes, scores):
        x1, y1, x2, y2 = b
        xi1, yi1, xi2, yi2 = max(0,int(x1)), max(0,int(y1)), min(w,int(x2)), min(h,int(y2))
        sat = float(np.median(img_hsv[yi1:yi2, xi1:xi2, 1])) if xi2>xi1 and yi2>yi1 else 255.0
        has_line = False
        if xi2>xi1 and yi2>yi1:
            edges = cv2.Canny(gray[yi1:yi2, xi1:xi2], 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=20, maxLineGap=15)
            has_line = lines is not None and len(lines) > 0
        preds.append({"box": [float(v) for v in b], "score": float(s), "sat": sat, "has_line": bool(has_line)})
    t_filter.append(time.perf_counter()-t1)
    records.append({"file": fn, "w": int(w), "h": int(h),
                    "gts": load_gt(os.path.join(lab_dir, os.path.splitext(fn)[0]+".txt"), w, h),
                    "preds": preds})
    if (idx+1) % 5 == 0:
        with open(os.path.join(OUT, "preds_dump.pkl"), "wb") as f:
            pickle.dump({"records": records, "t_infer": t_infer, "t_filter": t_filter}, f)
        print(f"{idx+1}/{len(files)}", flush=True)

with open(os.path.join(OUT, "preds_dump.pkl"), "wb") as f:
    pickle.dump({"records": records, "t_infer": t_infer, "t_filter": t_filter}, f)
np.save(os.path.join(OUT, "t_infer.npy"), np.array(t_infer))
np.save(os.path.join(OUT, "t_filter.npy"), np.array(t_filter))
print("INFERÊNCIA CONCLUÍDA:", len(records), "imagens", flush=True)
