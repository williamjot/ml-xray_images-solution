"""Figuras do manuscrito do modelo final (U-Net v2 + watershed, limiar 0,50).

  fig_validacao_20.png: as 20 panorâmicas com as lesões segmentadas e as marcações;
  fig_sensibilidade.png: lesões encontradas por tamanho e por arcada.
As figuras com zoom e o fluxo vêm de zoom_lesoes.py (Resultados/manuscrito/).

Uso: python figuras_manuscrito.py      Saída: Artigo/figuras/
"""
import json
import shutil

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import comum as c  # noqa: E402
from gerar_apresentacao_treinamento import parear_componentes  # noqa: E402
from gerar_figuras_professor import rotular  # noqa: E402

FIG = c.RAIZ / "Artigo" / "figuras"
MM = 1 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.5})
VERDE, VERMELHO, LARANJA, AMARELO = "#3cc850", "#eb3c3c", "#ff9600", "#ffe600"


def fig_validacao():
    P = np.load(c.RESULTADOS / "validacao" / "probs_UNET_V2.npz")
    fig, axs = plt.subplots(5, 4, figsize=(183 * MM, 128 * MM), gridspec_kw=dict(wspace=0.03, hspace=0.20))
    for ax, (nm, img, gt) in zip(axs.flat, c.nossas_imagens()):
        rot = rotular(P[nm].astype(np.float32), 0.5, True)
        info = parear_componentes(rot, gt, 0.20)
        h, w = img.shape
        y0, y1, x0, x1 = int(.12 * h), int(.86 * h), int(.07 * w), int(.93 * w)
        rgb = np.dstack([img] * 3).astype(float) / 255
        cam = rgb.copy()
        for pid in range(1, info["n_pr"] + 1):
            m = rot == pid
            cam[m] = matplotlib.colors.to_rgb(VERDE if pid in info["tp_preds"] else VERMELHO)
        rgb = 0.6 * rgb + 0.4 * cam
        ax.imshow(rgb[y0:y1, x0:x1], interpolation="lanczos")
        for g in range(1, info["n_gt"] + 1):
            m = (info["rv"] == g)[y0:y1, x0:x1].astype(float)
            ax.contour(m, levels=[0.5], colors=[LARANJA if g in info["fn_gts"] else AMARELO],
                       linewidths=0.6 if g not in info["fn_gts"] else 0.8,
                       linestyles="--" if g not in info["fn_gts"] else "-")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
        fp = f", {info['fp']} FP" if info["fp"] else ""
        ax.set_title(f"{nm}: {info['tp']}/{info['n_gt']} encontradas{fp}", fontsize=6.5, pad=2)
    fig.savefig(FIG / "fig_validacao_20.png", dpi=450, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_sensibilidade():
    e = json.load(open(c.RESULTADOS / "manuscrito" / "estatisticas.json", encoding="utf-8"))
    grupos = [("< 25 px", e["por_tamanho"]["<25 px"]), ("25–40 px", e["por_tamanho"]["25-40 px"]),
              ("≥ 40 px", e["por_tamanho"][">=40 px"]), ("Maxila", e["maxila"]), ("Mandíbula", e["mandibula"]),
              ("Todas", dict(total=e["lesoes"], achadas=e["achadas"]))]
    from avaliacao_rigorosa import wilson_ic95
    fig, ax = plt.subplots(figsize=(88 * MM, 52 * MM))
    xs = np.arange(len(grupos))
    for x, (nome, g) in zip(xs, grupos):
        s = g["achadas"] / g["total"]
        lo, hi = wilson_ic95(g["achadas"], g["total"])
        cor = "#0065A3" if x < 3 else ("#7a9cc6" if x < 5 else "#333333")
        ax.bar(x, s * 100, color=cor, width=0.62)
        ax.errorbar(x, s * 100, yerr=[[100 * (s - lo)], [100 * (hi - s)]], color="#555", capsize=2, lw=0.7)
        ax.text(x, 3, f"{g['achadas']}/{g['total']}", ha="center", va="bottom", color="white", fontsize=6.5)
    ax.set_xticks(xs, [g[0] for g in grupos])
    ax.set_ylabel("Lesões encontradas (%)")
    ax.set_ylim(0, 105)
    ax.axvline(2.5, color="#bbb", lw=0.5, ls=":")
    ax.axvline(4.5, color="#bbb", lw=0.5, ls=":")
    ax.text(1, 101, "diâmetro equivalente", ha="center", fontsize=6.5, color="#555")
    ax.text(3.5, 101, "arcada", ha="center", fontsize=6.5, color="#555")
    ax.tick_params(direction="in", length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIG / "fig_sensibilidade.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_rotulos():
    """a: traço do dentista e máscara; b: caixa de Hanói → elipse; c: dentes contornados do DENTEX."""
    import apices as ap
    import figuras_radiografias as fr
    nossas = c.nossas_imagens()
    nm, img, m = next(t for t in nossas if t[0] == "16")
    tr = c.redimensionar_mascara(c.ler_cinza(c.NOSSAS / "contornos" / "16.png"), img.shape)
    ih, mh, inc = c.imagem_hanoi(c.nomes_hanoi()[5])
    ys, xs = np.nonzero(mh)
    fig, axs = plt.subplots(1, 5, figsize=(183 * MM, 34 * MM), gridspec_kw=dict(wspace=0.05))
    a, _ = fr.recorte(img, 205, 290, 230, 330)
    mt, _ = fr.recorte(tr, 205, 290, 230, 330); mm, _ = fr.recorte(m, 205, 290, 230, 330)
    fr.painel(axs[0], a, "Traço do dentista (PDF)", "a"); fr.contorno(axs[0], mt, fr.AZUL, 1.0)
    fr.painel(axs[1], a, "Máscara derivada")
    axs[1].imshow(np.ma.masked_where(~mm, mm), cmap="Blues", alpha=.6, vmin=0, vmax=1.2)
    fr.contorno(axs[1], mm, fr.AZUL, 0.8)
    b, _ = fr.recorte(ih, int(ys.mean()), int(xs.mean()), 230, 330)
    bm, _ = fr.recorte(mh, int(ys.mean()), int(xs.mean()), 230, 330)
    bi, _ = fr.recorte(inc, int(ys.mean()), int(xs.mean()), 230, 330)
    fr.painel(axs[2], b, "Hanói: radiografia", "b")
    fr.painel(axs[3], b, "Elipse e anel excluído")
    axs[3].imshow(np.ma.masked_where(~bi, bi), cmap="Greys", alpha=.55, vmin=0, vmax=1)
    axs[3].imshow(np.ma.masked_where(~bm, bm), cmap="Blues", alpha=.7, vmin=0, vmax=1.2)
    imagens, dentes = ap.anotacoes()
    iid = sorted(dentes, key=int)[0]
    dimg, esc = c.normalizar(c.ler_cinza(ap.caminho_imagem(iid)))
    h, w = dimg.shape
    d, (y0, x0) = fr.recorte(dimg, int(.40 * h), int(.36 * w), 230, 330)
    fr.painel(axs[4], d, "DENTEX: dentes", "c")
    for t in dentes[iid]:
        pol = t["poligono"] * esc - [x0, y0]
        axs[4].plot(*np.vstack([pol, pol[:1]]).T, color=fr.VERDE, lw=.6)
    axs[4].set_xlim(0, 330); axs[4].set_ylim(230, 0)
    fig.savefig(FIG / "fig_rotulos.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_rotulos()
    fig_validacao()
    fig_sensibilidade()
    for nome in ("fig_pipeline.jpg", "fig_zoom.jpg"):
        src = c.RESULTADOS / "manuscrito" / nome
        if src.exists():
            shutil.copy(src, FIG / nome)


if __name__ == "__main__":
    main()
