"""Reconstrução do treino YOLOv8s a partir dos argumentos preservados na v4."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="YAML de detecção com uma classe e caixas")
    parser.add_argument("--device", required=True, help="cpu ou índice da GPU, por exemplo 0")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--initial-weights", default="yolov8s.pt")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    import yaml
    from ultralytics import YOLO

    data = args.data.resolve(strict=True)
    classes = yaml.safe_load(data.read_text(encoding="utf-8-sig"))["names"]
    if isinstance(classes, dict):
        classes = list(classes.values())
    if classes != ["Fissura_Concreto"]:
        parser.error("O YAML deve definir uma única classe chamada Fissura_Concreto")
    config = json.loads((Path(__file__).parent / "v4_train_args.json").read_text(encoding="utf-8"))
    if "nc" in yaml.safe_load(data.read_text(encoding="utf-8-sig")):
        assert yaml.safe_load(data.read_text(encoding="utf-8-sig"))["nc"] == 1
    config.update(data=str(data), device=args.device, project=str(args.project.resolve()),
                  workers=args.workers, name="tcc_inspecao_v4_reconstruido", exist_ok=False)
    YOLO(args.initial_weights).train(**config)


if __name__ == "__main__":
    main()
