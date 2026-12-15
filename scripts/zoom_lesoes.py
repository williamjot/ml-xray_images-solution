"""Zoom em cada lesão encontrada, com o dente correspondente numerado e segmentado.

Para cada panorâmica: a U-Net v2 (+ watershed, limiar 0,50) segmenta as lesões; os detectores
YOLO numeram os dentes (numerar_dentes.py); cada lesão recebe o seu dente; o segmentador de
dente (treino_segm_dente.py) contorna esse dente dentro da caixa do YOLO; e a região dente +
lesão é recortada e ampliada.

Cores: verde preenchido = lesão segmentada pelo modelo que coincide com a marcação; vermelho =
sem marcação correspondente; ciano = contorno do dente; amarelo tracejado = marcação do dentista.

Requer ultralytics (rodar com o ambiente que o tem).
Uso: python zoom_lesoes.py [--figura-pipeline 14]
Saída: Resultados/zoom_lesoes/{NN_lesaoK_denteFDI.jpg, galeria.jpg, index.html, zooms.csv}
       Resultados/manuscrito/fig_pipeline.jpg
"""
import argparse
import csv
import html
import os

os.environ.setdefault("YOLO_OFFLINE", "1")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import comum as c
from gerar_apresentacao_treinamento import parear_componentes
from gerar_figuras_professor import rotular, tracejado
from numerar_dentes import PESOS, COR_QUAD, dente_da_lesao, numerar
from treino_segm_dente import ALT, LARG, UNetResNet18, clahe, janela, recortar

VERDE, VERMELHO, CIANO, AMARELO = (80, 200, 60), (60, 60, 235), (255, 220, 0), (0, 230, 255)


def carregar_segm():
    ck = torch.load(PESOS / "segm_dente.pt", map_location="cpu", weights_only=False)
    m = UNetResNet18()
    m.load_state_dict(ck["modelo"])
    return m.eval(), ck["meta"]


@torch.no_grad()
def segmentar_dente(modelo, cinza_clahe, caixa):
    """Máscara (bool, forma da imagem) do dente dentro da caixa do detector."""
    H, W = cinza_clahe.shape
    jan = janela(caixa, cinza_clahe.shape)
    x = torch.from_numpy(recortar(cinza_clahe, jan)).float()[None, None] / 255
    p = torch.sigmoid(modelo(x))
    p = (p + torch.sigmoid(modelo(x.flip(-1))).flip(-1)) / 2
    p = p[0, 0].numpy()
    x1, y1, x2, y2 = jan
    p = cv2.resize(p, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR) > 0.5
    n, rot, st, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8))
    if n > 2:  # só o maior pedaço
        p = rot == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    out = np.zeros((H, W), bool)
    ax1, ay1, ax2, ay2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    out[ay1:ay2, ax1:ax2] = p[ay1 - y1:ay2 - y1, ax1 - x1:ax2 - x1]
    return out


def contorno(img, m, cor, esp):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, cor, esp, cv2.LINE_AA)


def zoom(cinza, dente_m, caixa, lesao, cor, gts, titulo, alt_saida=520):
    ys, xs = np.nonzero(lesao | dente_m)
    x1 = min(xs.min(), caixa[0]); x2 = max(xs.max(), caixa[2])
    y1 = min(ys.min(), caixa[1]); y2 = max(ys.max(), caixa[3])
    w, h = x2 - x1, y2 - y1
    H, W = cinza.shape
    x1, x2 = int(max(0, x1 - .35 * w)), int(min(W, x2 + .35 * w))
    y1, y2 = int(max(0, y1 - .12 * h)), int(min(H, y2 + .12 * h))
    falta = int(0.75 * (y2 - y1)) - (x2 - x1)  # largura mínima para o título caber
    if falta > 0:
        x1, x2 = max(0, x1 - falta // 2), min(W, x2 + falta - falta // 2)
    s = alt_saida / (y2 - y1)
    tam = (max(1, round((x2 - x1) * s)), alt_saida)
    base = cv2.cvtColor(cv2.resize(cinza[y1:y2, x1:x2], tam, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)

    def esc(m):
        return cv2.resize(m[y1:y2, x1:x2].astype(np.uint8), tam, interpolation=cv2.INTER_NEAREST) > 0
    les = esc(lesao)
    camada = base.copy()
    camada[les] = cor
    out = cv2.addWeighted(camada, 0.38, base, 0.62, 0)
    contorno(out, esc(dente_m), CIANO, 2)
    contorno(out, les, cor, 2)
    for g in gts:
        gm = esc(g)
        if gm.any():
            cnts, _ = cv2.findContours(gm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            tracejado(out, cnts, AMARELO, 2, passo=10)
    faixa = np.full((34, out.shape[1], 3), (30, 24, 18), np.uint8)
    cv2.putText(faixa, titulo, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, cv2.LINE_AA)
    return np.vstack([faixa, out])


def figura_pipeline(nm, cinza, prob, dentes, lesoes, gts, segm_cache, saida):
    """Painéis a-e do fluxo para um paciente (radiografia, probabilidade, lesões, dentes, zoom)."""
    H, W = cinza.shape
    y0, y1, x0, x1 = int(.08 * H), int(.90 * H), int(.05 * W), int(.95 * W)
    larg = 1200

    def prep(img):
        img = img[y0:y1, x0:x1]
        return cv2.resize(img, (larg, round(img.shape[0] * larg / img.shape[1])), interpolation=cv2.INTER_AREA)

    def rot(img, letra, txt):
        faixa = np.full((40, img.shape[1], 3), 255, np.uint8)
        cv2.putText(faixa, letra, (6, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(faixa, txt, (42, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 40, 40), 2, cv2.LINE_AA)
        return np.vstack([faixa, img])

    bgr = cv2.cvtColor(cinza, cv2.COLOR_GRAY2BGR)
    a = prep(bgr)
    p = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
    mapa = cv2.applyColorMap((np.clip(p, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alfa = np.clip(p * 1.6, 0, 0.85)[..., None]
    b = prep((bgr * (1 - alfa) + mapa * alfa).astype(np.uint8))
    cimg = bgr.copy()
    camada = cimg.copy()
    for m, eh_tp in lesoes:
        camada[m] = VERDE if eh_tp else VERMELHO
    cimg = cv2.addWeighted(camada, 0.4, cimg, 0.6, 0)
    for m, eh_tp in lesoes:
        contorno(cimg, m, VERDE if eh_tp else VERMELHO, 4)
    for g in gts:
        cnts, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        tracejado(cimg, cnts, AMARELO, 4)
    cc = prep(cimg)
    dimg = bgr.copy()
    for d in dentes:
        q = d["fdi"] // 10
        if d["fdi"] in segm_cache:
            contorno(dimg, segm_cache[d["fdi"]], COR_QUAD[q], 4)
        else:
            x1b, y1b, x2b, y2b = (int(v) for v in d["caixa"])
            cv2.rectangle(dimg, (x1b, y1b), (x2b, y2b), COR_QUAD[q], 3)
        cx, cy = int((d["caixa"][0] + d["caixa"][2]) / 2), int(d["caixa"][1] if q in (1, 2) else d["caixa"][3])
        ty = cy - 10 if q in (1, 2) else cy + 42
        cv2.putText(dimg, str(d["fdi"]), (cx - 22, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(dimg, str(d["fdi"]), (cx - 22, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.3, COR_QUAD[q], 3, cv2.LINE_AA)
    d = prep(dimg)
    top = np.hstack([rot(a, "a", "Radiografia"), np.full((a.shape[0] + 40, 16, 3), 255, np.uint8),
                     rot(b, "b", "Probabilidade de lesao (U-Net)")])
    mid = np.hstack([rot(cc, "c", "Lesoes segmentadas"), np.full((cc.shape[0] + 40, 16, 3), 255, np.uint8),
                     rot(d, "d", "Dentes numerados (FDI) e segmentados")])
    painel = np.vstack([top, np.full((16, top.shape[1], 3), 255, np.uint8), mid])
    c.salvar_imagem(saida, painel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figura-pipeline", default="14")
    args = ap.parse_args()
    mq = YOLO(str(PESOS / "quadrantes.pt"))
    md = YOLO(str(PESOS / "dentes_stage2_cont.pt"))
    segm, meta = carregar_segm()
    P = np.load(c.RESULTADOS / "validacao" / "probs_UNET_V2.npz")
    saida = c.RESULTADOS / "zoom_lesoes"
    saida.mkdir(parents=True, exist_ok=True)
    (c.RESULTADOS / "manuscrito").mkdir(parents=True, exist_ok=True)
    linhas, tiles = [], []
    for nm, img14, gt14 in c.nossas_imagens():
        cinza = c.ler_cinza(c.NOSSAS / "imagens" / f"{nm}.png")
        H, W = cinza.shape
        cl = clahe(cinza)
        bgr = cv2.cvtColor(cinza, cv2.COLOR_GRAY2BGR)
        dentes, avisos = numerar(mq, md, bgr)
        prob = P[nm].astype(np.float32)
        rot = rotular(prob, 0.5, True)
        info = parear_componentes(rot, gt14, limiar_iou=0.20)

        def esc(m):
            return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        gts = [esc(info["rv"] == g) for g in range(1, info["n_gt"] + 1)]
        segm_cache = {}
        lesoes = []
        for pid in range(1, info["n_pr"] + 1):
            if not (rot == pid).any():
                continue
            m = esc(rot == pid)
            eh_tp = pid in info["tp_preds"]
            lesoes.append((m, eh_tp))
            fdi, alt, frac, ok = dente_da_lesao(m, dentes)
            if fdi is None:
                continue
            dente = max((d for d in dentes if d["fdi"] == fdi), key=lambda d: d["conf"])
            if fdi not in segm_cache:
                segm_cache[fdi] = segmentar_dente(segm, cl, dente["caixa"])
            dm = segm_cache[fdi]
            k = len([l for l in linhas if l["paciente"] == nm]) + 1
            rotulo = f"dente {fdi}" + ("" if ok else " (conferir)")
            titulo = f"Pac. {nm} - lesao {k} - {rotulo}" + ("" if eh_tp else " - sem marcacao")
            z = zoom(cinza, dm, dente["caixa"], m, VERDE if eh_tp else VERMELHO, gts, titulo)
            nome = f"{nm}_lesao{k}_dente{fdi}.jpg"
            c.salvar_imagem(saida / nome, z)
            ys, xs = np.nonzero(m)
            area_mm = None
            linhas.append(dict(paciente=nm, lesao=k, dente=fdi, conferir="" if ok else "sim",
                               confere_marcacao="sim" if eh_tp else "nao", arquivo=nome,
                               area_px=int(m.sum()), diametro_px=round(float(np.sqrt(4 * m.sum() / np.pi)), 1)))
            tiles.append((nm, k, fdi, ok, eh_tp, z))
        # dentes não ligados a lesões também são segmentados para a figura do fluxo
        if nm == args.figura_pipeline:
            for d in dentes:
                if d["fdi"] not in segm_cache:
                    segm_cache[d["fdi"]] = segmentar_dente(segm, cl, d["caixa"])
            figura_pipeline(nm, cinza, prob, dentes, lesoes, gts, segm_cache,
                            c.RESULTADOS / "manuscrito" / "fig_pipeline.jpg")
        print(f"{nm}: {len(lesoes)} lesões, dentes {[l['dente'] for l in linhas if l['paciente'] == nm]}", flush=True)

    with open(saida / "zooms.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]), delimiter=";")
        w.writeheader()
        w.writerows(linhas)
    # galeria: lesões que conferem com a marcação e com número compatível, uma por paciente primeiro
    escolha, vistos = [], set()
    for t in tiles:
        if t[4] and t[3] and t[0] not in vistos:
            escolha.append(t); vistos.add(t[0])
    alt = 554
    ims = [t[5] for t in escolha[:12]]
    ims = [cv2.resize(i, (round(i.shape[1] * alt / i.shape[0]), alt)) for i in ims]
    linhas_g, atual, larg_alvo = [], [], 2400
    for im in ims:
        if atual and sum(x.shape[1] for x in atual) + im.shape[1] + 12 * len(atual) > larg_alvo:
            linhas_g.append(atual); atual = []
        atual.append(im)
    if atual:
        linhas_g.append(atual)
    faixas = []
    for lg in linhas_g:
        partes = []
        for im in lg:
            partes += [im, np.full((alt, 12, 3), 255, np.uint8)]
        f = np.hstack(partes[:-1])
        f = np.hstack([f, np.full((alt, larg_alvo - f.shape[1], 3), 255, np.uint8)]) if f.shape[1] < larg_alvo else f
        faixas += [f[:, :larg_alvo], np.full((12, larg_alvo, 3), 255, np.uint8)]
    c.salvar_imagem(saida / "galeria.jpg", np.vstack(faixas[:-1]))
    c.salvar_imagem(c.RESULTADOS / "manuscrito" / "fig_zoom.jpg", np.vstack(faixas[:-1]))
    cards = "\n".join(
        f'<figure><img src="{html.escape(l["arquivo"])}"><figcaption>Paciente {l["paciente"]}, lesão {l["lesao"]}: '
        f'dente {l["dente"]}{" (conferir)" if l["conferir"] else ""}'
        f'{"" if l["confere_marcacao"] == "sim" else " — sem marcação do dentista"}</figcaption></figure>'
        for l in linhas)
    (saida / "index.html").write_text(f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<title>Lesões encontradas — zoom por dente</title><style>
body{{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:24px}}
.g{{display:flex;flex-wrap:wrap;gap:14px}} figure{{margin:0;background:#1b1b1b;padding:8px;border-radius:6px}}
img{{height:420px;display:block}} figcaption{{font-size:14px;margin-top:6px;color:#ccc}}
.leg span{{margin-right:18px}}</style></head><body><h1>Lesões encontradas pela U-Net — zoom no dente</h1>
<p class="leg"><span style="color:#3cc850">■ lesão segmentada (confere com o dentista)</span>
<span style="color:#eb3c3c">■ sem marcação</span><span style="color:#00dcff">— contorno do dente</span>
<span style="color:#ffe600">- - marcação do dentista</span></p><div class="g">{cards}</div></body></html>""",
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
