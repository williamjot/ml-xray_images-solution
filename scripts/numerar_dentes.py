"""Numeração dos dentes (FDI) nas panorâmicas e número do dente de cada lesão.

Adaptado do pipeline de github.com/abdubakr77/dental-xray-ai (MIT; modelos YOLO treinados
no DENTEX 2023, que só permite uso não comercial). Do repositório vêm os dois detectores e
as regras de limpeza de `export_teeth_in_quad_using_enum_model`
(src/model_utils.py) e de `run_pipeline` (src/inference_pipeline.py):

  1. YOLO de quadrantes na panorâmica inteira (conf 0,3; um por quadrante, o mais confiante);
  2. YOLO de dentes em cada recorte de quadrante (conf 0,3). Classe 0-7 = incisivo central
     até terceiro molar, contada a partir da linha média;
  3. limpeza: mesma classe repetida → fica a mais confiante (preferindo a metade do recorte
     do lado oclusal certo); caixas de classes diferentes no mesmo lugar (IoU >= 0,5) → fica a
     mais confiante; área fora de [0,15; 5] x mediana → descartada (fundo); caixa pequena
     (< 0,3 x mediana) encostada na borda que faz divisa com outro quadrante → descartada.

O que mudou para nós:
  - o quadrante FDI (1-4) vem da posição do recorte na imagem (o lado direito do paciente
    fica à esquerda da panorâmica), conferido com o nome que o modelo deu;
  - nada é gravado em pastas temporárias: tudo roda em memória;
  - cada lesão (marcada pelo dentista ou segmentada pela U-Net) recebe o dente cuja caixa
    ela mais cobre; se não toca nenhuma caixa, o dente mais próximo.

Requer o pacote ultralytics (AGPL-3.0). Rodar com o ambiente que o tem:
    python numerar_dentes.py [--dentes cont|stage2] [--chave UNET_V2] [--sem-watershed]
Saída: Resultados/numeracao_dentes/{NN.jpg, mosaico.jpg, lesoes_por_dente.csv, resumo.md}
"""
import argparse
import csv
import unicodedata
import os
from itertools import combinations

os.environ.setdefault("YOLO_OFFLINE", "1")  # não deixar o ultralytics acessar a rede

import cv2
import numpy as np
from ultralytics import YOLO

import comum as c
from gerar_figuras_professor import rotular

PESOS = c.MODELOS / "dentes_yolo"
NOMES_QUAD = ["Upper Right", "Upper Left", "Lower Left", "Lower Right"]
COR_QUAD = {1: (230, 160, 40), 2: (60, 200, 240), 3: (90, 200, 90), 4: (200, 110, 230)}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def lado_confere(q, caixa, largura):
    """Quadrantes 1 e 4 (direita do paciente) ficam à esquerda da panorâmica; 2 e 3, à direita."""
    cx = (caixa[0] + caixa[2]) / 2
    return (cx < largura / 2) == (q in (1, 4))


def detectar_quadrantes(modelo, bgr, conf):
    r = modelo.predict(bgr, conf=conf, verbose=False)[0]
    melhor = {}
    for b in r.boxes:
        nome = modelo.names[int(b.cls[0])]
        cf = float(b.conf[0])
        if nome not in melhor or cf > melhor[nome][0]:
            melhor[nome] = (cf, [float(v) for v in b.xyxy[0].tolist()])
    return melhor


def detectar_dentes(modelo, recorte, nome_quad, conf, iou_dup=0.5, borda=0.06,
                    vazamento=0.3, fundo=(0.15, 5.0)):
    """Regras de export_teeth_in_quad_using_enum_model, sem gabarito (inferência)."""
    h, w = recorte.shape[:2]
    r = modelo.predict(recorte, conf=conf, verbose=False)[0]
    por_classe = {}
    for b in r.boxes:
        por_classe.setdefault(int(b.cls[0]), []).append((float(b.conf[0]), [float(v) for v in b.xyxy[0].tolist()]))

    aceitas = []
    for cls, cands in por_classe.items():
        ordem = sorted(range(len(cands)), key=lambda i: -cands[i][0])
        if len(cands) > 1 and max(iou(a[1], b[1]) for a, b in combinations(cands, 2)) < iou_dup:
            def lado_certo(cx):
                cy = (cx[1] + cx[3]) / 2
                return cy <= h / 2 if "Upper" in nome_quad else cy >= h / 2
            certos = [i for i in ordem if lado_certo(cands[i][1])]
            ordem = certos + [i for i in ordem if i not in certos]
        cf, cx = cands[ordem[0]]
        aceitas.append((cls, cf, cx))

    mantidas = []
    for cls, cf, cx in sorted(aceitas, key=lambda t: -t[1]):
        if not any(iou(cx, m[2]) >= iou_dup for m in mantidas):
            mantidas.append((cls, cf, cx))

    areas = [(cx[2] - cx[0]) * (cx[3] - cx[1]) for _, _, cx in mantidas]
    med = float(np.median(areas)) if areas else 0.0
    finais = []
    for (cls, cf, cx), area in zip(mantidas, areas):
        x1, y1, x2, y2 = cx
        na_borda = (("Upper" in nome_quad and y2 >= h - borda * h) or ("Lower" in nome_quad and y1 <= borda * h)
                    or ("Right" in nome_quad and x2 >= w - borda * w) or ("Left" in nome_quad and x1 <= borda * w))
        if med > 0 and na_borda and area <= vazamento * med:
            continue
        if med > 0 and not (fundo[0] * med <= area <= fundo[1] * med):
            continue
        finais.append((cls, cf, cx))
    return finais


def numerar(modelo_q, modelo_d, bgr, conf=0.3):
    """[{fdi, conf, caixa (x1,y1,x2,y2) na imagem}], [avisos]"""
    H, W = bgr.shape[:2]
    quads = detectar_quadrantes(modelo_q, bgr, conf)
    dentes, avisos, usados = [], [], set()
    for nome, (cfq, (x1, y1, x2, y2)) in sorted(quads.items(), key=lambda kv: -kv[1][0]):
        # o nome do modelo segue o FDI ("Upper Right" = 1, direita do paciente);
        # a altura não serve de conferência (a arcada nem sempre fica no meio da imagem)
        q = NOMES_QUAD.index(nome) + 1
        if not lado_confere(q, (x1, y1, x2, y2), W):
            avisos.append(f"quadrante {q} do lado oposto ao esperado")
        usados.add(q)
        if cfq < 0.6:
            avisos.append(f"quadrante {q} com confiança baixa ({cfq:.2f})")
        xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
        recorte = bgr[yi1:yi2, xi1:xi2]
        if recorte.size == 0:
            continue
        # o modelo foi treinado com o rótulo do quadrante, não com a posição
        for cls, cf, (a1, b1, a2, b2) in detectar_dentes(modelo_d, recorte, nome, conf):
            dentes.append(dict(fdi=q * 10 + cls + 1, conf=cf, caixa=(a1 + xi1, b1 + yi1, a2 + xi1, b2 + yi1)))
    falta = sorted({1, 2, 3, 4} - usados)
    if falta:
        avisos.append("quadrante(s) não encontrado(s): " + ", ".join(map(str, falta)))
    return dentes, avisos


def dente_da_lesao(mascara, dentes):
    """(fdi, alternativa, fração coberta, confiável) de uma lesão (máscara na escala da imagem).

    Fica com o dente cuja caixa a lesão mais cobre, entre os dentes cuja posição é compatível
    com lesão periapical: lesão acima do meio da caixa para dente superior, abaixo para
    inferior. Sem dente compatível, cai no mais próximo e a resposta não é confiável.
    """
    ys, xs = np.nonzero(mascara)
    if not len(xs) or not dentes:
        return None, None, 0.0, False
    area, cy, cx = len(xs), ys.mean(), xs.mean()

    def compativel(d):
        meio = (d["caixa"][1] + d["caixa"][3]) / 2
        return cy <= meio if d["fdi"] // 10 in (1, 2) else cy >= meio

    def cobertura(d):
        x1, y1, x2, y2 = (int(round(v)) for v in d["caixa"])
        return int(mascara[max(y1, 0):y2, max(x1, 0):x2].sum()) / area

    cands = sorted(((cobertura(d), d) for d in dentes if compativel(d)), key=lambda t: -t[0])
    if cands and cands[0][0] > 0:
        alt = cands[1][1]["fdi"] if len(cands) > 1 and cands[1][0] >= 0.25 else None
        return cands[0][1]["fdi"], alt, cands[0][0], True

    def dist(d):
        x1, y1, x2, y2 = d["caixa"]
        return np.hypot(max(x1 - cx, 0, cx - x2), max(y1 - cy, 0, cy - y2))
    return min(dentes, key=dist)["fdi"], None, 0.0, False


def componentes(m):
    n, rot = cv2.connectedComponents(m.astype(np.uint8))
    return [rot == k for k in range(1, n)]


def desenhar(bgr, dentes, lesoes_gt, lesoes_pred, nm, avisos):
    out = bgr.copy()
    for d in dentes:
        x1, y1, x2, y2 = (int(v) for v in d["caixa"])
        cor = COR_QUAD[d["fdi"] // 10]
        cv2.rectangle(out, (x1, y1), (x2, y2), cor, 2, cv2.LINE_AA)
        txt = str(d["fdi"])
        ty = y1 - 6 if d["fdi"] // 10 in (3, 4) else y2 + 26
        cv2.putText(out, txt, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, txt, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.85, cor, 2, cv2.LINE_AA)
    camada = out.copy()
    for m, _ in lesoes_pred:
        camada[m] = (80, 200, 60)
    out = cv2.addWeighted(camada, 0.45, out, 0.55, 0)
    for lista, cor, esp in ((lesoes_pred, (80, 200, 60), 3), (lesoes_gt, (0, 230, 255), 3)):
        for m, fdi in lista:
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, cor, esp, cv2.LINE_AA)
    for m, fdi in lesoes_gt:
        ys, xs = np.nonzero(m)
        if len(xs) and fdi:
            p = (int(xs.max()) + 8, int(ys.mean()) + 10)
            cv2.putText(out, f"lesao {fdi}", p, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(out, f"lesao {fdi}", p, cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 230, 255) if not fdi.endswith("?") else (60, 60, 235), 2, cv2.LINE_AA)
    H, W = out.shape[:2]
    out = out[int(.06 * H):int(.92 * H), int(.04 * W):int(.96 * W)]
    larg = 1800
    out = cv2.resize(out, (larg, round(out.shape[0] * larg / out.shape[1])), interpolation=cv2.INTER_AREA)
    faixa = np.full((44, larg, 3), (30, 24, 18), np.uint8)
    txt = f"Paciente {nm}: {len(dentes)} dentes numerados" + (" | " + "; ".join(avisos) if avisos else "")
    txt = unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode()  # OpenCV não desenha acentos
    cv2.putText(faixa, txt[:130], (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)
    return np.vstack([faixa, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dentes", choices=["cont", "stage2"], default="cont",
                    help="detector de dentes: Stage 2 Continued (ajustado) ou Stage 2")
    ap.add_argument("--chave", default="UNET_V2")
    ap.add_argument("--sem-watershed", action="store_true")
    ap.add_argument("--limiar", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.3)
    args = ap.parse_args()

    mq = YOLO(str(PESOS / "quadrantes.pt"))
    md = YOLO(str(PESOS / ("dentes_stage2_cont.pt" if args.dentes == "cont" else "dentes_stage2.pt")))
    P = np.load(c.RESULTADOS / "validacao" / f"probs_{args.chave}.npz")
    saida = c.RESULTADOS / "numeracao_dentes"
    saida.mkdir(parents=True, exist_ok=True)

    linhas, mini, resumo = [], [], []
    for nm, img14, gt14 in c.nossas_imagens():
        cinza = c.ler_cinza(c.NOSSAS / "imagens" / f"{nm}.png")
        bgr = cv2.cvtColor(cinza, cv2.COLOR_GRAY2BGR)
        H, W = cinza.shape
        dentes, avisos = numerar(mq, md, bgr, args.conf)

        def escala(m):
            return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0

        rot = rotular(P[nm].astype(np.float32), args.limiar, not args.sem_watershed)
        gts = [escala(m) for m in componentes(gt14)]
        preds = [escala(rot == k) for k in range(1, int(rot.max()) + 1) if (rot == k).any()]
        lesoes_gt, lesoes_pred = [], []
        for origem, lista, dest in (("dentista", gts, lesoes_gt), ("U-Net v2", preds, lesoes_pred)):
            for k, m in enumerate(lista, 1):
                fdi, alt, frac, ok = dente_da_lesao(m, dentes)
                dest.append((m, f"{fdi}" if ok else f"{fdi}?"))
                ys, xs = np.nonzero(m)
                linhas.append(dict(paciente=nm, origem=origem, lesao=k, dente=fdi or "",
                                   alternativa=alt or "", cobertura=round(frac, 2), conferir="" if ok else "sim",
                                   x=int(xs.mean()), y=int(ys.mean())))
        fig = desenhar(bgr, dentes, lesoes_gt, lesoes_pred, nm, avisos)
        c.salvar_imagem(saida / f"{nm}.jpg", fig)
        mini.append(cv2.resize(fig, (900, round(fig.shape[0] * 900 / fig.shape[1])), interpolation=cv2.INTER_AREA))
        quads = sorted({d["fdi"] // 10 for d in dentes})
        resumo.append((nm, len(dentes), quads, [f for _, f in lesoes_gt], avisos))
        print(f"{nm}: {len(dentes)} dentes, quadrantes {quads}, lesões do dentista nos dentes "
              f"{[f for _, f in lesoes_gt]}" + (f" | {'; '.join(avisos)}" if avisos else ""), flush=True)

    alt = max(m.shape[0] for m in mini)
    mini = [np.vstack([m, np.zeros((alt - m.shape[0], 900, 3), np.uint8)]) for m in mini]
    c.salvar_imagem(saida / "mosaico.jpg", np.vstack([np.hstack(mini[i:i + 4]) for i in range(0, 20, 4)]))
    with open(saida / "lesoes_por_dente.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]), delimiter=";")
        w.writeheader()
        w.writerows(linhas)
    md_txt = ["# Numeração dos dentes (FDI) nas 20 panorâmicas", "",
              f"Detector de dentes: {args.dentes}; confiança mínima {args.conf}.", "",
              "| Paciente | Dentes numerados | Quadrantes | Dentes das lesões marcadas | Avisos |", "|---|---|---|---|---|"]
    md_txt += [f"| {nm} | {n} | {', '.join(map(str, q))} | {', '.join(str(x) for x in les)} | {'; '.join(av)} |"
               for nm, n, q, les, av in resumo]
    (saida / "resumo.md").write_text("\n".join(md_txt) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
