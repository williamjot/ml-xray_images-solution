"""Aplica U-Net v2 (baseline, +Watershed Fiji) e U-Net v2 FT em uma amostra estratificada
de radiografias que NUNCA entraram no treino (Dados/Aplicacao) para inspeção visual.

Gera overlays anonimizados (V01..V12) lado a lado e uma galeria HTML em:
    Resultados/verificacao_nao_vistas/

Uso:
    python scripts/verificar_nao_vistas.py [--n 12] [--semente 42]
"""
import argparse
import csv
import html
import json
import time
from pathlib import Path

import cv2
import numpy as np

import comum as c
import deteccao as dt
import experimentos_unet as eu
import unet

EXTENSOES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def selecionar_amostra_estratificada(pasta_app, n_total=12, semente=42):
    """Seleciona amostra estratificada (0 lesões, 1-2 lesões, 3+ lesões) usando o resumo prévio, se existir."""
    arquivos = {p.name: p for p in sorted(pasta_app.iterdir()) if p.is_file() and p.suffix.lower() in EXTENSOES}
    resumo_csv = c.RESULTADOS / "aplicacao_unet_v2" / "resumo_por_imagem.csv"
    rng = np.random.default_rng(semente)

    if resumo_csv.exists():
        g0, g12, g3p = [], [], []
        with open(resumo_csv, encoding="utf-8-sig") as f:
            r = csv.DictReader(f, delimiter=";")
            col_arq = r.fieldnames[0]
            col_qtd = next((col for col in r.fieldnames if "les" in col.lower() or "qtd" in col.lower()), r.fieldnames[1])
            for row in r:
                nm = row[col_arq]
                if nm not in arquivos:
                    continue
                q = int(row[col_qtd])
                if q == 0:
                    g0.append((arquivos[nm], "0_lesoes_previas"))
                elif q <= 2:
                    g12.append((arquivos[nm], "1_2_lesoes_previas"))
                else:
                    g3p.append((arquivos[nm], "3mais_lesoes_previas"))
        pegar = lambda lst, k: [lst[i] for i in sorted(rng.choice(len(lst), min(k, len(lst)), replace=False))] if lst else []
        n0 = max(1, n_total // 4)
        n3 = max(1, n_total // 3)
        n12 = max(1, n_total - n0 - n3)
        amostra = pegar(g0, n0) + pegar(g12, n12) + pegar(g3p, n3)
        return amostra[:n_total]

    lista = sorted(arquivos.values())
    idx = sorted(rng.choice(len(lista), min(n_total, len(lista)), replace=False))
    return [(lista[i], "aleatoria") for i in idx]


def desenhar_rotulos(base_bgr, rotulos, prob, cor_bgr, titulo_cor_hex):
    """Desenha contornos numerados com confiança de cada componente rotulada."""
    H, W = base_bgr.shape[:2]
    ov = base_bgr.copy()
    n_comp = int(rotulos.max())
    infos = []
    for k in range(1, n_comp + 1):
        m = (rotulos == k)
        if not m.any():
            continue
        conf = float(prob[m].max())
        area14 = int(m.sum())
        m_orig = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m_orig, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, cor_bgr, 3)
        ys, xs = np.nonzero(m_orig)
        x_txt = int(xs.max()) + 6
        y_txt = max(28, int(ys.min()))
        cv2.putText(ov, f"#{k} ({conf:.2f})", (min(x_txt, W - 150), y_txt),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(ov, f"#{k} ({conf:.2f})", (min(x_txt, W - 150), y_txt),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, cor_bgr, 2, cv2.LINE_AA)
        infos.append(dict(id=k, conf=round(conf, 3), area_px_1400=area14))
    return ov, infos


def fazer_painel_comparativo(orig_gray, ov_v2_ws, ov_v2_ft, prob_v2, codigo, n_ws, n_ft):
    """Monta painel 2x2 compacto (largura 1600 px): Original, U-Net v2+WS, U-Net v2 FT, Mapa de Prob."""
    larg = 800
    esc = larg / orig_gray.shape[1]
    alt = round(orig_gray.shape[0] * esc)

    red = lambda im: cv2.resize(im, (larg, alt), interpolation=cv2.INTER_AREA)
    p_orig = red(cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR))
    p_ws = red(ov_v2_ws)
    p_ft = red(ov_v2_ft)

    heat = cv2.applyColorMap(np.clip(prob_v2 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat_r = red(heat)
    p_heat = cv2.addWeighted(p_orig, 0.55, heat_r, 0.45, 0)

    def carimbar(im, texto):
        out = im.copy()
        cv2.rectangle(out, (0, 0), (larg, 34), (20, 24, 32), -1)
        cv2.putText(out, texto, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
        return out

    top = np.hstack([
        carimbar(p_orig, f"{codigo} | Radiografia original (fora do treino)"),
        carimbar(p_ws, f"U-Net v2 + Watershed Fiji (thr=0.50): {n_ws} det."),
    ])
    bot = np.hstack([
        carimbar(p_ft, f"U-Net v2 FT local (thr=0.98): {n_ft} det."),
        carimbar(p_heat, "Mapa de probabilidade bruto (U-Net v2)"),
    ])
    return np.vstack([top, bot])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--semente", type=int, default=42)
    args = ap.parse_args()

    pasta_app = c.RAIZ / "Dados" / "Aplicacao"
    saida = c.RESULTADOS / "verificacao_nao_vistas"
    (saida / "paineis").mkdir(parents=True, exist_ok=True)

    amostra = selecionar_amostra_estratificada(pasta_app, n_total=args.n, semente=args.semente)
    print(f"Amostra selecionada: {len(amostra)} radiografias fora do treino (Dados/Aplicacao)", flush=True)

    m_v2, meta_v2 = unet.carregar(c.MODELOS / "unet_lesoes_v2.pt")
    m_ft, meta_ft = unet.carregar(c.MODELOS / "unet_lesoes_v2_ft.pt")
    larg_v2 = meta_v2.get("largura", 2000)
    larg_ft = meta_ft.get("largura", 2000)

    registros = []
    t0 = time.time()
    for idx, (arq, estrato) in enumerate(amostra, 1):
        cod = f"V{idx:02d}"
        orig = c.ler_cinza(arq)
        img14, _ = c.normalizar(orig, c.LARGURA)
        forma14 = img14.shape

        # Inferência U-Net v2 (só Hanói)
        img20, _ = c.normalizar(orig, larg_v2)
        p_v2 = unet.prever(m_v2, img20, espelhar=True)
        p_v2 = cv2.resize(p_v2, (forma14[1], forma14[0]), interpolation=cv2.INTER_AREA)

        # Inferência U-Net v2 FT (ajustada nas 20 locais)
        img_ft = img20 if larg_ft == larg_v2 else c.normalizar(orig, larg_ft)[0]
        p_ft = unet.prever(m_ft, img_ft, espelhar=True)
        p_ft = cv2.resize(p_ft, (forma14[1], forma14[0]), interpolation=cv2.INTER_AREA)

        # 1) Baseline atual (sem Watershed, limiar 0.50)
        dets_base = dt.detectar(p_v2, dt.RAIO_REGIAO_UNET)
        mk_base = dt.mascara(dets_base, 0.50, forma14)
        n_base = cv2.connectedComponents(mk_base.astype(np.uint8))[0] - 1

        # 2) U-Net v2 + Watershed Fiji (sigma=4, limiar 0.50)
        ps_v2, itens_v2 = eu.preparar_watershed_imagem(p_v2, sigma=4)
        rot_ws = eu.rotulos_watershed_de_cache(ps_v2, itens_v2, 0.50)

        # 3) U-Net v2 FT (sigma=4, limiar 0.980 — ótimo LOPO)
        dets_ft = dt.detectar(p_ft, dt.RAIO_REGIAO_UNET)
        mk_ft = dt.mascara(dets_ft, 0.980, forma14)
        _, rot_ft = cv2.connectedComponents(mk_ft.astype(np.uint8))

        # Concordância espacial (Dice entre as máscaras v2+WS e v2 FT)
        m_ws_b = rot_ws > 0
        m_ft_b = rot_ft > 0
        inter = int((m_ws_b & m_ft_b).sum())
        soma = int(m_ws_b.sum() + m_ft_b.sum())
        dice_conc = (2.0 * inter / soma) if soma > 0 else 1.0

        base_bgr = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
        ov_ws, infos_ws = desenhar_rotulos(base_bgr, rot_ws, p_v2, (0, 180, 255), "#ffb400")
        ov_ft, infos_ft = desenhar_rotulos(base_bgr, rot_ft, p_ft, (80, 230, 120), "#78e650")

        painel = fazer_painel_comparativo(orig, ov_ws, ov_ft, p_v2, cod, len(infos_ws), len(infos_ft))
        c.salvar_imagem(saida / "paineis" / f"{cod}.jpg", painel)

        reg = dict(
            codigo=cod,
            estrato=estrato,
            dimensoes=f"{orig.shape[1]}x{orig.shape[0]}",
            n_v2_base=int(n_base),
            n_v2_watershed=len(infos_ws),
            n_v2_ft_098=len(infos_ft),
            dice_v2_vs_ft=round(dice_conc, 3),
            deteccoes_v2_ws=infos_ws,
            deteccoes_v2_ft=infos_ft,
        )
        registros.append(reg)
        print(
            f"  [{idx:02d}/{len(amostra)}] {cod} ({estrato}): "
            f"v2_base={n_base}, v2+WS={len(infos_ws)}, v2_FT@0.98={len(infos_ft)}, "
            f"Dice(v2,FT)={dice_conc:.2f} ({(time.time() - t0) / idx:.1f}s/img)",
            flush=True,
        )

    # Salvar JSON anonimizado
    (saida / "resumo_nao_vistas.json").write_text(
        json.dumps(registros, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Salvar tabela Markdown anonimizada
    md = [
        "# Verificação em Radiografias Fora do Treino (`Dados/Aplicacao`)",
        "",
        f"Amostra estratificada e anonimizada de **{len(registros)} panorâmicas** que nunca entraram no treino nem no ajuste fino.",
        "",
        "| Código | Estrato prévio | Dimensões | U-Net v2 base (0,50) | U-Net v2 + Watershed (0,50) | U-Net v2 FT (0,98) | Concordância Dice (v2 × FT) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in registros:
        md.append(
            f"| {r['codigo']} | {r['estrato']} | {r['dimensoes']} | {r['n_v2_base']} | "
            f"**{r['n_v2_watershed']}** | **{r['n_v2_ft_098']}** | {r['dice_v2_vs_ft']:.2f} |"
        )
    tot_base = sum(r["n_v2_base"] for r in registros)
    tot_ws = sum(r["n_v2_watershed"] for r in registros)
    tot_ft = sum(r["n_v2_ft_098"] for r in registros)
    md += [
        f"| **Total** | — | — | **{tot_base}** | **{tot_ws}** | **{tot_ft}** | "
        f"**{np.mean([r['dice_v2_vs_ft'] for r in registros]):.2f}** (média) |",
        "",
    ]
    (saida / "resumo_nao_vistas.md").write_text("\n".join(md), encoding="utf-8")

    # Gerar galeria HTML offline para abrir na reunião
    cards = []
    for r in registros:
        cards.append(f"""
        <section class="card">
          <div class="head">
            <h2>{html.escape(r['codigo'])} <span class="tag">{html.escape(r['estrato'])}</span></h2>
            <div class="metrics">
              <span>U-Net v2 base: <b>{r['n_v2_base']}</b></span>
              <span class="ws">U-Net v2 + Watershed (0,50): <b>{r['n_v2_watershed']}</b></span>
              <span class="ft">U-Net v2 FT (0,98): <b>{r['n_v2_ft_098']}</b></span>
              <span>Dice (v2 × FT): <b>{r['dice_v2_vs_ft']:.2f}</b></span>
            </div>
          </div>
          <img src="paineis/{r['codigo']}.jpg" loading="lazy" alt="{r['codigo']}">
        </section>""")

    pagina = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>ML ODONTO — Verificação em Radiografias Fora do Treino</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141c; color: #e6edf3; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 8px; font-size: 24px; }}
  .sub {{ color: #9fb0c3; margin-bottom: 24px; }}
  .card {{ background: #161d27; border: 1px solid #263244; border-radius: 10px; padding: 16px; margin-bottom: 24px; }}
  .head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }}
  h2 {{ margin: 0; font-size: 18px; }}
  .tag {{ background: #223044; color: #8ec5ff; font-size: 12px; padding: 3px 8px; border-radius: 999px; margin-left: 8px; font-weight: 500; }}
  .metrics {{ display: flex; gap: 14px; font-size: 14px; color: #c5d1de; }}
  .ws b {{ color: #ffb400; }}
  .ft b {{ color: #78e650; }}
  img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
</style>
</head>
<body>
  <h1>Verificação em Radiografias Fora do Treino ({len(registros)} panorâmicas anonimizadas)</h1>
  <div class="sub">Comparação lado a lado: Original · U-Net v2 + Watershed Fiji (0,50) · U-Net v2 FT local (0,98) · Mapa de probabilidade bruto.</div>
  {''.join(cards)}
</body>
</html>"""
    (saida / "galeria.html").write_text(pagina, encoding="utf-8")
    print(f"\nGaleria salva em: {saida / 'galeria.html'}", flush=True)


if __name__ == "__main__":
    main()
