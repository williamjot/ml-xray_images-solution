# Detectores YOLO de quadrantes e dentes (numeração FDI)

Origem: github.com/abdubakr77/dental-xray-ai (código MIT), pastas Runs/Stage 1, Stage 2 e
Stage 2 Continued (best.pt), baixados em 2026-12-14. Treinados no DENTEX 2023
(CC BY-NC-SA: uso não comercial). Rodam com o pacote ultralytics (AGPL-3.0).

- quadrantes.pt: 4 quadrantes ("Upper Right" = FDI 1 ... "Lower Right" = FDI 4)
- dentes_stage2_cont.pt: dentes 0-7 em cada recorte de quadrante (usado por padrão)
- dentes_stage2.pt: versão anterior, sem o ajuste fino

Antes de carregar, os pickles foram inspecionados: só referenciam ultralytics, torch e collections.
Uso: scripts/numerar_dentes.py

## Segmentador de dentes (treinado aqui)

- segm_dente.pt: U-Net com codificador ResNet18 (pré-treinado no ImageNet). Recebe o recorte da caixa de um
  dente (ampliada 12% na largura e 8% na altura, 96 × 192 px após CLAHE na panorâmica inteira) e devolve a
  máscara só daquele dente.
- Treino: 10.241 dentes de 360 panorâmicas do DENTEX (polígonos de `train_quadrant_enumeration.json`);
  validação: 1.427 dentes de outras 50 (semente 42). 1.500 passos em CPU, lotes de 12, BCE + Dice.
- Dice por dente na validação: **0,910** (histórico e imagens de validação em segm_dente.json).
- Por derivar do DENTEX, segue a CC BY-NC-SA 4.0. Uso: scripts/treino_segm_dente.py e scripts/zoom_lesoes.py
