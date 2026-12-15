"""Figuras para apresentar: as 20 panorâmicas marcadas com as lesões que o modelo encontrou e segmentou.

Cada imagem mostra a arcada (recorte) com:
  - amarelo tracejado: contorno marcado pelo dentista (gabarito);
  - verde preenchido: lesão segmentada pelo modelo que coincide com uma marcada (acerto);
  - vermelho preenchido: região apontada pelo modelo sem lesão marcada (falso positivo);
  - laranja: lesão marcada que o modelo não encontrou.

Usa só probabilidades sem vazamento (modelos que nunca viram estas 20 imagens) e limiar
fixo, escolhido antes de olhar estas imagens (0,50). Pareamento 1-para-1, IoU >= 0,20.

Uso: python gerar_figuras_professor.py [--chave UNET_V3] [--watershed] [--limiar 0.5]
Saída: Resultados/apresentacao_professor/{NN.jpg, mosaico.jpg, index.html, resumo.md}
"""
import argparse
import html

import cv2
import numpy as np

import comum as c
import deteccao as dt
import experimentos_unet as eu
from gerar_apresentacao_treinamento import parear_componentes

NOMES = {
    "UNET_V3": "U-Net v3",
    "UNET_V2": "U-Net v2",
    "UNET_V2_FT": "U-Net v2 + ajuste fino",
}
VERDE, VERMELHO, LARANJA, AMARELO = (80, 200, 60), (60, 60, 235), (0, 150, 255), (0, 230, 255)


def rotular(prob, limiar, watershed):
    if watershed:
        ps, itens = eu.preparar_watershed_imagem(prob, sigma=4)
        return eu.rotulos_watershed_de_cache(ps, itens, limiar)
    mk = dt.mascara(dt.detectar(prob, dt.RAIO_REGIAO_UNET), limiar, prob.shape)
    return cv2.connectedComponents(mk.astype(np.uint8))[1]


def tracejado(img, cnts, cor, esp, passo=14):
    for cnt in cnts:
        pts = cnt[:, 0, :]
        for i in range(0, len(pts), passo):
            seg = pts[i:i + passo // 2 + 1]
            if len(seg) > 1:
                cv2.polylines(img, [seg], False, cor, esp, cv2.LINE_AA)


def desenhar(orig, rot, info):
    H, W = orig.shape
    base = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
    camada = base.copy()
    linhas = []
    for pid in range(1, info["n_pr"] + 1):
        m = cv2.resize((rot == pid).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        if not m.any():
            continue
        cor = VERDE if pid in info["tp_preds"] else VERMELHO
        camada[m > 0] = cor
        linhas.append((m, cor))
    out = cv2.addWeighted(camada, 0.40, base, 0.60, 0)
    for m, cor in linhas:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, cor, 3, cv2.LINE_AA)
    rv = info["rv"]
    for gid in range(1, info["n_gt"] + 1):
        g = cv2.resize((rv == gid).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if gid in info["fn_gts"]:
            cv2.drawContours(out, cnts, -1, LARANJA, 4, cv2.LINE_AA)
        else:
            tracejado(out, cnts, AMARELO, 3)
    return out


def cabecalho(img, texto, larg):
    h = round(img.shape[0] * larg / img.shape[1])
    out = cv2.resize(img, (larg, h), interpolation=cv2.INTER_AREA)
    faixa = np.full((44, larg, 3), (30, 24, 18), np.uint8)
    cv2.putText(faixa, texto, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
    return np.vstack([faixa, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chave", default="UNET_V3")
    ap.add_argument("--watershed", action="store_true")
    ap.add_argument("--limiar", type=float, default=0.5)
    args = ap.parse_args()

    P = np.load(c.RESULTADOS / "validacao" / f"probs_{args.chave}.npz")
    nome = NOMES.get(args.chave, args.chave) + (" + watershed" if args.watershed else "")
    saida = c.RESULTADOS / "apresentacao_professor"
    saida.mkdir(parents=True, exist_ok=True)

    regs, tot = [], dict(tp=0, fp=0, gt=0, pr=0, inter=0, soma=0)
    miniaturas = []
    for nm, img14, gt14 in c.nossas_imagens():
        orig = c.ler_cinza(c.NOSSAS / "imagens" / f"{nm}.png")
        rot = rotular(P[nm].astype(np.float32), args.limiar, args.watershed)
        info = parear_componentes(rot, gt14, limiar_iou=0.20)
        for k, v in (("tp", info["tp"]), ("fp", info["fp"]), ("gt", info["n_gt"]), ("pr", info["n_pr"]),
                     ("inter", info["inter"]), ("soma", info["soma"])):
            tot[k] += v
        fig = desenhar(orig, rot, info)
        h, w = orig.shape
        fig = fig[int(.10 * h):int(.88 * h), int(.06 * w):int(.94 * w)]  # arcada
        txt = f"Paciente {nm}: {info['tp']} de {info['n_gt']} lesoes encontradas"
        if info["fp"]:
            txt += f", {info['fp']} falso(s) positivo(s)"
        c.salvar_imagem(saida / f"{nm}.jpg", cabecalho(fig, txt, 1800))
        miniaturas.append(cabecalho(fig, txt, 900))
        regs.append(dict(nm=nm, gt=info["n_gt"], tp=info["tp"], fp=info["fp"], dice=info["dice"]))

    # mosaico 4 x 5
    alt = max(m.shape[0] for m in miniaturas)
    mini = [np.vstack([m, np.zeros((alt - m.shape[0], m.shape[1], 3), np.uint8)]) for m in miniaturas]
    linhas = [np.hstack(mini[i:i + 4]) for i in range(0, 20, 4)]
    c.salvar_imagem(saida / "mosaico.jpg", np.vstack(linhas))

    sens = tot["tp"] / tot["gt"]
    prec = tot["tp"] / max(tot["pr"], 1)
    f1 = 2 * sens * prec / max(sens + prec, 1e-9)
    dice = 2 * tot["inter"] / max(tot["soma"], 1)
    resumo = (f"{nome}, limiar {args.limiar:.2f}: {tot['tp']}/{tot['gt']} lesões encontradas "
              f"({sens:.0%}), {tot['fp']} falsos positivos em 20 imagens ({tot['fp'] / 20:.2f}/imagem), "
              f"precisão {prec:.0%}, F1 {f1:.2f}, Dice {dice:.2f}")
    print(resumo)

    md = ["# 20 panorâmicas marcadas — lesões encontradas e segmentadas", "", resumo, "",
          "| Paciente | Marcadas | Encontradas | Falsos positivos | Dice |", "|---|---|---|---|---|"]
    md += [f"| {r['nm']} | {r['gt']} | {r['tp']} | {r['fp']} | {r['dice']:.2f} |" for r in regs]
    (saida / "resumo.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def card(r):
        fp = " · %d falso(s) positivo(s)" % r["fp"] if r["fp"] else ""
        return (f'<section><h2>Paciente {r["nm"]} <small>{r["tp"]} de {r["gt"]} encontradas{fp}</small></h2>'
                f'<img src="{r["nm"]}.jpg" alt="Paciente {r["nm"]}"></section>')
    cards = "\n".join(card(r) for r in regs)
    (saida / "index.html").write_text(f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<title>Lesões periapicais — 20 panorâmicas</title><style>
body{{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:24px;max-width:1800px}}
h1{{margin:0 0 6px}} .res{{color:#bbb;margin-bottom:14px}} small{{color:#aaa;font-weight:400;margin-left:8px}}
.leg span{{margin-right:18px}} .leg i{{display:inline-block;width:14px;height:14px;margin-right:6px;vertical-align:-2px}}
section{{margin:26px 0}} img{{width:100%;border-radius:6px}}</style></head><body>
<h1>Lesões periapicais — 20 panorâmicas marcadas</h1>
<div class="res">{html.escape(resumo)}. O modelo nunca viu estas imagens no treino.</div>
<div class="leg"><span><i style="background:#3cc850"></i>segmentada pelo modelo, confere com a marcação</span>
<span><i style="background:#eb3c3c"></i>apontada pelo modelo sem marcação</span>
<span><i style="background:#ff9600"></i>marcada e não encontrada</span>
<span><i style="border:2px dashed #ffe600;width:10px;height:10px"></i>contorno do dentista</span></div>
{cards}</body></html>""", encoding="utf-8")


if __name__ == "__main__":
    main()
