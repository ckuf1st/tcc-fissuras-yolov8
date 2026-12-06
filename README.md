# Detecção de fissuras em concreto com YOLOv8

Código associado ao TCC de Ricardo Carvalho da Silva. A versão v1 tem script original e logs em evidencia/. Para a v4, os pesos correspondem ao SHA-256 719fd0a6c38039af8df3a9fbb739aaacfb17e72a9923ce8246da22c410d3f588. O script v4 é uma reconstrução dos parâmetros gravados no checkpoint. A reprodução exata exige as mesmas imagens, caixas, divisões, pesos de inicialização e ambiente do treino. O YAML original do Colab e as partições completas da v4 precisam ser recuperados. A v1 tinha quatro classes. A v4 tem uma classe.

## Ambiente

Para o piloto sintético foi usado Python 3.10, PyTorch 2.11.0 e Ultralytics 8.4.46. O checkpoint v4 registra Ultralytics 8.4.75. Em PowerShell, a partir desta pasta:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para reconstruir o treino v4, use um ambiente separado com Ultralytics 8.4.75 e o PyTorch compatível com seu dispositivo. Registre a GPU, a versão CUDA, o manifesto e os hashes. Exemplo com um YAML real de uma classe:

```powershell
.\.venv\Scripts\python.exe treinar_v4_reconstruido.py --data "D:\dados\patologias_v4.yaml" --device 0 --project runs
```

## Ensaio DeepCrack

Obtenha a base no [repositório dos autores](https://github.com/yhlleo/DeepCrack). Extraia o pacote em uma pasta com train_img, train_lab, test_img e test_lab. Use o checkpoint do autor identificado acima.

```powershell
.\.venv\Scripts\python.exe prepare_deepcrack.py --source "D:\DeepCrack\dataset" --out dados_deepcrack
.\.venv\Scripts\python.exe infer_dump.py --weights "D:\pesos\tcc_inspecao_v4_best_auto.pt" --data dados_deepcrack --out execucao_deepcrack
.\.venv\Scripts\python.exe compute_metrics.py --dir execucao_deepcrack
```

O arquivo de predições em pickle deve ser gerado localmente. Use apenas pesos confiáveis. O registro original de métricas está em evidencia/. A associação a IoU 0,50 é gulosa por IoU nos pontos operacionais e por confiança para AP. Saturação e Hough atuam depois do YOLO. Nenhuma dessas condições treina pesos novos.

## Piloto sintético

```powershell
.\.venv\Scripts\python.exe avaliar_sinteticos.py --weights "D:\pesos\tcc_inspecao_v4_best_auto.pt" --roots "D:\data_asset_estruturas" "D:\data_asset_concreto" --out piloto
```

A seleção usa duas imagens por categoria e por coorte, semente 6041 e controle por SHA-256. Os rótulos por pasta são provisórios. A matriz mede presença por imagem. A sobreposição com o treino v4 é desconhecida. O plano 70/15/15 é uma proposta para uma base anotada e agrupada antes de treinar novamente. O piloto não equivale a esse plano.

Consulte as condições de uso das bases originais. Este repositório distribui código, configuração e métricas agregadas.
