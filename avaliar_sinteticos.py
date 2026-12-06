"""Ensaio exploratório de presença de fissura com rótulo provisório por pasta."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

POSITIVAS = {
    "laje_fissurada", "parede_fissura_mapa", "pilar_fissurado",
    "viga_fissurada", "fissura_infiltracao", "fissura_longitudinal", "fissura_mapa",
}
NEGATIVAS = {"laje_integra", "parede_integra", "pilar_integro", "viga_integra", "concreto_integro"}
EXTENSOES = {".jpg", ".jpeg", ".png", ".webp"}
LIMIARES = (0.25, 0.60)


def amostra(raizes, n, seed):
    rng = random.Random(seed)
    vistos = set()
    amostras, inventario = [], []
    for raiz in raizes:
        raiz = raiz.resolve(strict=True)
        for pasta in sorted(raiz.iterdir()):
            if not pasta.is_dir() or pasta.name not in POSITIVAS | NEGATIVAS:
                continue
            files = sorted(p for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES)
            inventario.append(dict(acervo=raiz.name, categoria=pasta.name, n_arquivos=len(files)))
            rng.shuffle(files)
            grupo = []
            for arquivo in files:
                sha = hashlib.sha256(arquivo.read_bytes()).hexdigest()
                if sha in vistos:
                    continue
                vistos.add(sha)
                grupo.append((arquivo, sha))
                if len(grupo) == 2 * n:
                    break
            if len(grupo) < 2 * n:
                raise ValueError(f"Amostra insuficiente em {pasta}")
            for i, (arquivo, sha) in enumerate(grupo):
                amostras.append(dict(acervo=raiz.name, categoria=pasta.name,
                    caminho=arquivo.relative_to(raiz).as_posix(), sha256=sha,
                    coorte="exploracao" if i < n else "checagem",
                    rotulo_pasta=int(pasta.name in POSITIVAS), arquivo=arquivo))
    return amostras, inventario


def resumir(linhas):
    tabela = []
    for acervo in ["todos", *sorted({r["acervo"] for r in linhas})]:
        for coorte in ("exploracao", "checagem"):
            grupo = [r for r in linhas if r["coorte"] == coorte and (acervo == "todos" or r["acervo"] == acervo)]
            for limiar in LIMIARES:
                tp = fp = fn = tn = 0
                for r in grupo:
                    alarme = r["score_max"] is not None and r["score_max"] >= limiar
                    if r["rotulo_pasta"]:
                        tp += alarme
                        fn += not alarme
                    else:
                        fp += alarme
                        tn += not alarme
                tabela.append(dict(acervo=acervo, coorte=coorte, limiar=limiar,
                    n=len(grupo), TP=tp, FP=fp, FN=fn, TN=tn))
    return tabela


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--roots", nargs="+", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--por-coorte", default=2, type=int)
    p.add_argument("--seed", default=6041, type=int)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.por_coorte < 1:
        p.error("--por-coorte deve ser positivo")
    from importlib.metadata import version
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(min(4, torch.get_num_threads()))
    amostras, inventario = amostra(args.roots, args.por_coorte, args.seed)
    if not amostras:
        p.error("Nenhuma categoria compatível")
    args.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    if dict(model.names) != {0: "Fissura_Concreto"}:
        raise ValueError(f"Esperado o checkpoint de classe única, recebido {model.names}")
    for inicio in range(0, len(amostras), 4):
        lote = amostras[inicio:inicio + 4]
        imagens = [cv2.imdecode(np.fromfile(r["arquivo"], dtype=np.uint8), cv2.IMREAD_COLOR) for r in lote]
        if any(img is None for img in imagens):
            raise ValueError("Falha na leitura de uma imagem da amostra")
        resultados = model.predict(imagens, conf=0.25, iou=0.6,
                                   imgsz=640, max_det=50, device=args.device, verbose=False,
                                   batch=4, rect=False)
        if len(resultados) != len(lote):
            raise RuntimeError("Quantidade inesperada de resultados")
        for r, res in zip(lote, resultados):
            caixas = res.boxes.xyxy.cpu().tolist()
            scores = res.boxes.conf.cpu().tolist()
            r["score_max"] = max(scores, default=None)
            r["n_025"] = sum(s >= 0.25 for s in scores)
            r["n_060"] = sum(s >= 0.60 for s in scores)
            r["caixas"] = [{"xyxy_px": b, "conf": s} for b, s in zip(caixas, scores)]
            del r["arquivo"]
        print(f"{inicio + len(lote)}/{len(amostras)}", flush=True)
    resumo = resumir(amostras)
    for nome, rows in (("amostra", amostras), ("matriz_imagem_provisoria", resumo), ("inventario", inventario)):
        with (args.out / f"{nome}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            fields = [k for k in rows[0] if k != "caixas"]
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    metadados = {k: version(k) for k in ("torch", "ultralytics", "numpy", "opencv-python")}
    (args.out / "resultados.json").write_text(json.dumps(dict(
        pesos_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        versoes=metadados, seed=args.seed, por_categoria_coorte=args.por_coorte,
        imgsz=640, nms_iou=0.6, max_det=50, device=args.device,
        resumo=resumo, inventario=inventario, amostra=amostras,
    ), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
