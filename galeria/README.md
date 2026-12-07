# Galeria de detecções de fissuras

Apêndice A do TCC de Ricardo Carvalho da Silva. Casos AC01 a AC26 dos dois acervos de imagens sintéticas do autor.

Abra o identificador na tabela para ver a imagem com as detecções em sua resolução original. Os retângulos mostram predições do YOLOv8s v4 com confiança mínima de 0,60. Quando não há caixas visíveis, nenhuma predição atingiu esse limiar. A categoria representa o rótulo nominal da pasta. A galeria ilustra o comportamento do detector, sem verificação individual da presença ou localização da fissura.

A coluna de confiança máxima considera as predições a partir de 0,25. As dimensões estão em pixels.

| Caso | Categoria de origem | Dimensões | Caixas a 0,25 | Caixas a 0,60 | Confiança máxima |
| --- | --- | ---: | ---: | ---: | ---: |
| [AC01](imagens/AC01.jpg) | concreto_integro | 768 × 768 | 7 | 0 | 54,9% |
| [AC02](imagens/AC02.jpg) | concreto_integro | 768 × 768 | 6 | 1 | 66,2% |
| [AC03](imagens/AC03.jpg) | concreto_integro | 768 × 768 | 15 | 2 | 72,1% |
| [AC04](imagens/AC04.jpg) | fissura_infiltracao | 768 × 768 | 7 | 1 | 83,8% |
| [AC05](imagens/AC05.jpg) | fissura_infiltracao | 768 × 768 | 3 | 1 | 69,0% |
| [AC06](imagens/AC06.jpg) | fissura_longitudinal | 768 × 768 | 3 | 0 | 42,7% |
| [AC07](imagens/AC07.jpg) | fissura_longitudinal | 768 × 768 | 4 | 0 | 48,3% |
| [AC08](imagens/AC08.jpg) | fissura_longitudinal | 768 × 768 | 6 | 1 | 76,9% |
| [AC09](imagens/AC09.jpg) | fissura_mapa | 768 × 768 | 24 | 0 | 52,0% |
| [AC10](imagens/AC10.jpg) | fissura_mapa | 768 × 768 | 50 | 50 | 87,6% |
| [AC11](imagens/AC11.jpg) | laje_fissurada | 768 × 768 | 3 | 1 | 84,5% |
| [AC12](imagens/AC12.jpg) | laje_fissurada | 768 × 768 | 4 | 2 | 89,0% |
| [AC13](imagens/AC13.jpg) | laje_integra | 768 × 768 | 4 | 1 | 68,1% |
| [AC14](imagens/AC14.jpg) | laje_integra | 768 × 768 | 2 | 1 | 80,4% |
| [AC15](imagens/AC15.jpg) | parede_fissura_mapa | 768 × 768 | 3 | 0 | 28,7% |
| [AC16](imagens/AC16.jpg) | parede_fissura_mapa | 768 × 768 | 4 | 1 | 66,8% |
| [AC17](imagens/AC17.jpg) | parede_integra | 768 × 768 | 8 | 2 | 88,9% |
| [AC18](imagens/AC18.jpg) | parede_integra | 768 × 768 | 11 | 3 | 87,7% |
| [AC19](imagens/AC19.jpg) | pilar_fissurado | 768 × 768 | 7 | 1 | 72,8% |
| [AC20](imagens/AC20.jpg) | pilar_fissurado | 768 × 768 | 2 | 1 | 62,4% |
| [AC21](imagens/AC21.jpg) | pilar_integro | 768 × 768 | 2 | 0 | 52,1% |
| [AC22](imagens/AC22.jpg) | pilar_integro | 768 × 768 | 8 | 1 | 83,4% |
| [AC23](imagens/AC23.jpg) | viga_fissurada | 768 × 768 | 10 | 2 | 76,0% |
| [AC24](imagens/AC24.jpg) | viga_fissurada | 768 × 768 | 3 | 2 | 80,3% |
| [AC25](imagens/AC25.jpg) | viga_integra | 768 × 768 | 3 | 0 | 57,6% |
| [AC26](imagens/AC26.jpg) | viga_integra | 768 × 768 | 47 | 6 | 90,2% |
