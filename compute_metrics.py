#!/usr/bin/env python
# Passo 2: métricas de ablação A/B/C/D a partir de preds_dump.pkl (sem rede, rápido)
import json, os, pickle
import numpy as np

import argparse
parser = argparse.ArgumentParser(description="Recalcula as métricas do ensaio A–D.")
parser.add_argument("--dir", required=True, help="Pasta de saída do infer_dump.py")
args = parser.parse_args()
OUTDIR = args.dir
IOUS = [round(0.5 + 0.05*i, 2) for i in range(10)]

with open(os.path.join(OUTDIR, "preds_dump.pkl"), "rb") as f:
    blob = pickle.load(f)
records = blob["records"]
t_infer, t_filter = blob["t_infer"], blob["t_filter"]

def box_iou(a, b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    if x2<=x1 or y2<=y1: return 0.0
    inter=(x2-x1)*(y2-y1); aa=(a[2]-a[0])*(a[3]-a[1]); bb=(b[2]-b[0])*(b[3]-b[1])
    return inter/(aa+bb-inter+1e-9)

def match(preds, gts, iou_thr):
    cand=[]
    for pi,(pb,_) in enumerate(preds):
        for gi,gb in enumerate(gts):
            i=box_iou(pb,gb)
            if i>=iou_thr: cand.append((i,pi,gi))
    cand.sort(key=lambda x:-x[0])
    up,ug=set(),set(); tp=0
    for i,pi,gi in cand:
        if pi in up or gi in ug: continue
        up.add(pi); ug.add(gi); tp+=1
    return tp, len(preds)-tp, len(gts)-tp

def filter_preds(preds, cond):
    out=[]
    for p in preds:
        ok=True
        if cond in ("B","D") and p["sat"] >= 70: ok=False
        if cond in ("C","D") and not p["has_line"]: ok=False
        if ok: out.append(p)
    return out

def ap_voc(rec, prec):
    mrec=[0.0]+list(rec)+[1.0]; mpre=[0.0]+list(prec)+[0.0]
    for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
    ap=0.0
    for i in range(1,len(mrec)): ap+=(mrec[i]-mrec[i-1])*mpre[i]
    return ap

def eval_condition(cond):
    ap_per_iou={}
    npos_total=sum(len(r["gts"]) for r in records)
    for iou_thr in IOUS:
        all_preds=[]
        for ri,rec in enumerate(records):
            for p in filter_preds(rec["preds"], cond):
                all_preds.append((p["score"], ri, p["box"]))
        all_preds.sort(key=lambda x:-x[0])
        tp_c=np.zeros(len(all_preds)); fp_c=np.zeros(len(all_preds))
        matched=[set() for _ in records]
        for i,(s,ri,box) in enumerate(all_preds):
            best_iou,best_gi=0.0,-1
            for gi,gbox in enumerate(records[ri]["gts"]):
                if gi in matched[ri]: continue
                iou=box_iou(box,gbox)
                if iou>best_iou: best_iou,best_gi=iou,gi
            if best_iou>=iou_thr and best_gi>=0:
                matched[ri].add(best_gi); tp_c[i]=1
            else: fp_c[i]=1
        tps=np.cumsum(tp_c); fps=np.cumsum(fp_c)
        rec_c=tps/max(npos_total,1); prec_c=tps/np.maximum(tps+fps,1e-9)
        ap_per_iou[str(iou_thr)]=ap_voc(rec_c,prec_c)
    ops={}
    for conf_op in [0.25,0.60]:
        tp=fp=fn=0
        for rec in records:
            preds=[(p["box"],p["score"]) for p in filter_preds(rec["preds"],cond) if p["score"]>=conf_op]
            t,f,n=match(preds,rec["gts"],0.5); tp+=t; fp+=f; fn+=n
        prec=tp/(tp+fp) if tp+fp else None
        rec_=tp/(tp+fn) if tp+fn else None
        f1=2*prec*rec_/(prec+rec_) if prec and rec_ and prec+rec_ else None
        ops[str(conf_op)]={"TP":tp,"FP":fp,"FN":fn,"precision":prec,"recall":rec_,"F1":f1}
    return {"AP@0.5":ap_per_iou["0.5"], "AP@0.5:0.95":float(np.mean(list(ap_per_iou.values()))),
            "AP_per_iou":ap_per_iou, "operating_points":ops,
            "n_preds":{str(c):sum(1 for r in records for p in filter_preds(r["preds"],cond) if p["score"]>=c) for c in [0.25,0.6]}}

results={}
for cond in ["A","B","C","D"]:
    results[cond]=eval_condition(cond)
    print(cond, json.dumps({"AP@0.5":round(results[cond]["AP@0.5"],4),
                            "AP@0.5:0.95":round(results[cond]["AP@0.5:0.95"],4),
                            "op":results[cond]["operating_points"]}, ensure_ascii=False), flush=True)

def stats(x): return {"median":float(np.median(x))*1000, "p95":float(np.percentile(x,95))*1000}
summary={
 "dataset":{"name":"DeepCrack test (split oficial)","images":len(records),
            "gt_boxes":sum(len(r["gts"]) for r in records),
            "source":"Liu et al., 2019, Neurocomputing 338:139-153; uso educacional/nao-comercial",
            "gts_rule":"mascaras >127 -> componentes conexos >=40px -> 1 caixa/componente (regra R1)"},
 "model":{"pt":"tcc_inspecao_v4_best_auto.pt","imgsz":640,"nms_iou":0.6,
          "conf_min":0.05,"max_det":50},
 "filters":{"B_HSV":"rejeitar se mediana S >= 70 (0-255)","C_Hough":"rejeitar se sem linha HoughLinesP (Canny 50/150, thr=30, minLen=20, maxGap=15)","D":"B seguido de C"},
 "timing_ms_per_image":{"inference":stats(t_infer),"filters":stats(t_filter),
                         "hardware":"CPU"},
 "conditions":results,
}
with open(os.path.join(OUTDIR,"metrics.json"),"w",encoding="utf-8") as f:
    json.dump(summary,f,indent=1,ensure_ascii=False)
print("metrics.json salvo em", OUTDIR)
