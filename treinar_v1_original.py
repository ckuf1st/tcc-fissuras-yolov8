from ultralytics import YOLO
import torch

def iniciar_treinamento():
    # 1. Carrega o modelo nano (melhor para drones/celulares devido à leveza)
    model = YOLO('yolov8n.pt')

    # 2. Executa o treinamento
    # Recomendo começar com 50 épocas para testar o tempo de processamento
    results = model.train(
        data='patologias.yaml',     # O arquivo de configuração que criamos
        epochs=50,                  # Ciclos de treinamento
        imgsz=640,                  # Tamanho da imagem (padrão YOLO)
        batch=16,                   # Quantidade de imagens processadas por vez
        name='tcc_inspecao_v1',     # Nome do projeto
        device='cpu'                # Mude para 0 se tiver placa de vídeo NVIDIA
    )

    print("Treinamento finalizado! Os pesos estão na pasta 'runs/detect/tcc_inspecao_v1/weights/best.pt'")

if __name__ == "__main__":
    iniciar_treinamento()
