"""Figuras extras da apresentação (Apresentacao/figuras/).

- curva_limiar.png: sensibilidade, precisão e falsos positivos por imagem conforme o limiar
  (U-Net v2 + watershed, 20 panorâmicas marcadas);
- etapas_mapa.png: recorte de um paciente mostrando imagem -> probabilidade -> limiar -> watershed;
- tamanho_lesoes.png: diâmetro de cada lesão marcada, encontrada ou não.

Uso: python figuras_apresentacao.py
"""
import csv

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import comum as c
import experimentos_unet as eu
from gerar_apresentacao_treinamento import parear_componentes

SAIDA = c.RAIZ / "Apresentacao" / "figuras"
AZUL, AZUL_C, LARANJA, CINZA = "#14538c", "#2399b4", "#da772d", "#8a8f96"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})


def curva_limiar(dados):
    limiares = np.round(np.arange(0.10, 0.951, 0.05), 2)
    sens, prec, fpi = [], [], []
    for lim in limiares:
        tp = n_gt = n_pr = fp = 0
        for nm, gt, ps, itens in dados:
            info = parear_componentes(eu.rotulos_watershed_de_cache(ps, itens, lim), gt, limiar_iou=0.20)
            tp += info["tp"]; n_gt += info["n_gt"]; n_pr += info["n_pr"]; fp += info["fp"]
        sens.append(tp / n_gt); prec.append(tp / max(n_pr, 1)); fpi.append(fp / len(dados))
        print(f"limiar {lim:.2f}: {tp}/{n_gt} achadas, {fp} FP")
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.plot(limiares, np.array(sens) * 100, "-o", color=AZUL, ms=4, label="Sensibilidade (lesões achadas)")
    ax.plot(limiares, np.array(prec) * 100, "-s", color=AZUL_C, ms=4, label="Precisão (alertas corretos)")
    ax.set_ylim(0, 105); ax.set_ylabel("%"); ax.set_xlabel("Limiar de confiança")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.bar(limiares, fpi, width=0.03, color=LARANJA, alpha=0.45, label="Falsos positivos por imagem")
    ax2.set_ylim(0, max(1.0, max(fpi) * 1.3)); ax2.set_ylabel("Falsos positivos por imagem", color=LARANJA)
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.text(0.51, 8, "limiar usado\n(0,50)", fontsize=9)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9, frameon=False)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    fig.tight_layout(); fig.savefig(SAIDA / "curva_limiar.png", dpi=220); plt.close(fig)


def etapas_mapa(dados, imgs, probs):
    # escolhe o recorte em que o watershed mais separa lesões que o limiar simples fundiria
    melhor = None
    for (nm, gt, ps, itens) in dados:
        rot = eu.rotulos_watershed_de_cache(ps, itens, 0.5)
        simples = cv2.connectedComponents((rot > 0).astype(np.uint8))[1]
        for k in range(1, simples.max() + 1):
            dentro = np.unique(rot[simples == k]); dentro = dentro[dentro > 0]
            if len(dentro) >= 2 and (melhor is None or len(dentro) > melhor[0]):
                melhor = (len(dentro), nm, k, rot, simples)
    _, nm, k, rot, simples = melhor
    print("etapas_mapa: paciente", nm)
    ys, xs = np.nonzero(simples == k)
    cy, cx = int(ys.mean()), int(xs.mean())
    r = 95
    img, prob, gt = imgs[nm], probs[nm], [d for d in dados if d[0] == nm][0][1]
    H, W = img.shape
    y0, y1, x0, x1 = max(0, cy - r), min(H, cy + r), max(0, cx - int(1.4 * r)), min(W, cx + int(1.4 * r))
    sl = (slice(y0, y1), slice(x0, x1))
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
    axs[0].imshow(img[sl], cmap="gray"); axs[0].set_title("1. Radiografia")
    axs[1].imshow(img[sl], cmap="gray"); im = axs[1].imshow(prob[sl], cmap="inferno", vmin=0, vmax=1, alpha=0.75)
    axs[1].set_title("2. Probabilidade (U-Net)")
    axs[2].imshow(img[sl], cmap="gray"); axs[2].imshow(np.ma.masked_where(~(simples[sl] > 0), simples[sl] > 0), cmap="autumn", alpha=0.55)
    axs[2].set_title("3. Limiar 0,50: uma mancha só")
    cores = plt.get_cmap("tab10")
    vis = np.zeros(rot[sl].shape + (4,))
    for i, lab in enumerate([l for l in np.unique(rot[sl]) if l > 0]):
        vis[rot[sl] == lab] = (*cores(i % 10)[:3], 0.6)
    axs[3].imshow(img[sl], cmap="gray"); axs[3].imshow(vis)
    cnts, _ = cv2.findContours(gt[sl].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cn in cnts:
        axs[3].plot(cn[:, 0, 0], cn[:, 0, 1], "--", color="yellow", lw=1.4)
    axs[3].set_title("4. Watershed: lesões separadas")
    for a in axs:
        a.axis("off")
    fig.colorbar(im, ax=axs[1], fraction=0.04, pad=0.02)
    fig.tight_layout(); fig.savefig(SAIDA / "etapas_mapa.png", dpi=200); plt.close(fig)


def tamanho_lesoes():
    with open(c.RESULTADOS / "manuscrito" / "lesoes.csv", encoding="utf-8-sig") as f:
        les = list(csv.DictReader(f, delimiter=";"))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    rng = np.random.default_rng(1)
    for i, (nome, mx) in enumerate([("Maxila", "True"), ("Mandíbula", "False")]):
        for l in les:
            if l["maxila"] != mx:
                continue
            ach = l["achada"] == "True"
            ax.scatter(float(l["diametro"]), i + rng.uniform(-0.18, 0.18), s=55,
                       color=AZUL if ach else "white", edgecolor=AZUL if ach else LARANJA, lw=1.6, zorder=3)
    ax.axvspan(0, 25, color=LARANJA, alpha=0.08)
    ax.text(12.5, 1.42, "< 25 px:\n8 de 17 achadas", ha="center", fontsize=9, color=LARANJA)
    ax.text(48, 1.42, "≥ 40 px: 17 de 18 achadas", ha="center", fontsize=9, color=AZUL)
    ax.set_yticks([0, 1], ["Maxila", "Mandíbula"]); ax.set_ylim(-0.5, 1.7)
    ax.set_xlabel("Diâmetro equivalente da lesão marcada (px, imagem com 1.400 px de largura)")
    ax.scatter([], [], color=AZUL, label="encontrada"); ax.scatter([], [], color="white", edgecolor=LARANJA, label="não encontrada")
    ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=1); ax.set_xlim(0, 88)
    fig.tight_layout(); fig.savefig(SAIDA / "tamanho_lesoes.png", dpi=220); plt.close(fig)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    P = np.load(c.RESULTADOS / "validacao" / "probs_UNET_V2.npz")
    dados, imgs, probs = [], {}, {}
    for nm, img14, gt14 in c.nossas_imagens():
        prob = P[nm].astype(np.float32)
        ps, itens = eu.preparar_watershed_imagem(prob, sigma=4)
        dados.append((nm, gt14, ps, itens)); imgs[nm] = img14; probs[nm] = prob
    tamanho_lesoes()
    etapas_mapa(dados, imgs, probs)
    curva_limiar(dados)


if __name__ == "__main__":
    main()
