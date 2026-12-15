"""Gera painéis visuais (Gabarito × U-Net v2 + Watershed × U-Net v2 FT) e galeria HTML
pronta para apresentação das 20 panorâmicas de `Treinamento/extraido/` (45 lesões).

Usa exclusivamente probabilidades sem vazamento:
  - U-Net v2 (probs_UNET_V2.npz): zero-shot, nunca viu nenhuma das 20 imagens.
  - U-Net v2 FT (probs_UNET_V2_FT.npz): validação cruzada 5-fold por paciente.

Saída:
    Resultados/apresentacao_treinamento/apresentacao.html
    Resultados/apresentacao_treinamento/paineis/01.jpg .. 20.jpg
    Resultados/apresentacao_treinamento/resumo_20_pacientes.md
"""
import html
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import avaliacao_rigorosa as ar
import comum as c
import deteccao as dt
import experimentos_unet as eu


def parear_componentes(rot_pred, gt_mask, limiar_iou=0.20):
    """Retorna detalhes 1:1 (TP, FP, FN, IoU por acerto) entre rótulos previstos e máscara GT."""
    nv, rv = cv2.connectedComponents(gt_mask.astype(np.uint8))
    n_gt = nv - 1
    n_pr = int(rot_pred.max())
    gt_areas = np.bincount(rv.ravel(), minlength=nv)
    pr_areas = np.bincount(rot_pred.ravel(), minlength=n_pr + 1)

    scores = np.zeros((n_pr, n_gt), dtype=np.float64)
    if n_pr > 0 and n_gt > 0:
        ambos = (rot_pred > 0) & (rv > 0)
        if ambos.any():
            chaves = rot_pred[ambos].astype(np.int64) * nv + rv[ambos].astype(np.int64)
            unicas, contagens = np.unique(chaves, return_counts=True)
            for chave, inter in zip(unicas, contagens):
                pid = int(chave // nv)
                gid = int(chave % nv)
                iou = int(inter) / max(int(pr_areas[pid]) + int(gt_areas[gid]) - int(inter), 1)
                if iou >= limiar_iou:
                    scores[pid - 1, gid - 1] = iou

    linhas, colunas = linear_sum_assignment(-scores) if (n_pr > 0 and n_gt > 0) else ([], [])
    tp_preds = {}
    tp_gts = set()
    for r, col in zip(linhas, colunas):
        if scores[r, col] > 0:
            tp_preds[int(r) + 1] = float(scores[r, col])
            tp_gts.add(int(col) + 1)

    fp_preds = [pid for pid in range(1, n_pr + 1) if pid not in tp_preds]
    fn_gts = [gid for gid in range(1, n_gt + 1) if gid not in tp_gts]

    pred_b = rot_pred > 0
    inter_tot = int((pred_b & gt_mask).sum())
    soma_tot = int(pred_b.sum() + gt_mask.sum())
    dice = 2.0 * inter_tot / max(soma_tot, 1)

    return dict(
        n_gt=n_gt, n_pr=n_pr, tp=len(tp_gts), fp=len(fp_preds), fn=len(fn_gts),
        tp_preds=tp_preds, tp_gts=tp_gts, fp_preds=fp_preds, fn_gts=fn_gts,
        rv=rv, dice=dice, inter=inter_tot, soma=soma_tot,
    )


def desenhar_modelo(base_bgr, rot_pred, prob, info, titulo):
    """Desenha contornos: Verde = TP, Vermelho = FP, Laranja = GT perdida (FN), Amarelo fino = GT achada."""
    H, W = base_bgr.shape[:2]
    ov = base_bgr.copy()
    rv = info["rv"]

    # 1) Contornos GT: achadas (ciano fino) e perdidas (laranja forte)
    for gid in range(1, info["n_gt"] + 1):
        gm = cv2.resize((rv == gid).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(gm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if gid in info["fn_gts"]:
            cv2.drawContours(ov, cnts, -1, (0, 140, 255), 3)  # Laranja = FN (perdida)
            ys, xs = np.nonzero(gm)
            if len(xs):
                cv2.putText(ov, "FN", (int(xs.min()), max(26, int(ys.min()) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(ov, "FN", (int(xs.min()), max(26, int(ys.min()) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2, cv2.LINE_AA)
        else:
            cv2.drawContours(ov, cnts, -1, (255, 210, 80), 2)  # Azul-claro fino = contorno GT de referência

    # 2) Contornos previstos: TP (verde) e FP (vermelho)
    for pid in range(1, info["n_pr"] + 1):
        pm_14 = (rot_pred == pid)
        if not pm_14.any():
            continue
        conf = float(prob[pm_14].max())
        pm = cv2.resize(pm_14.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        eh_tp = pid in info["tp_preds"]
        cor = (70, 230, 90) if eh_tp else (60, 70, 255)
        rotulo = f"TP {conf:.2f}" if eh_tp else f"FP {conf:.2f}"
        cv2.drawContours(ov, cnts, -1, cor, 3)
        ys, xs = np.nonzero(pm)
        if len(xs):
            tx = min(int(xs.max()) + 5, W - 140)
            ty = max(26, int(ys.min()))
            cv2.putText(ov, rotulo, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(ov, rotulo, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2, cv2.LINE_AA)

    # Redimensionar para largura padrão 900 px e carimbar cabeçalho
    larg = 900
    alt = round(H * larg / W)
    out = cv2.resize(ov, (larg, alt), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (larg, 36), (18, 22, 30), -1)
    cv2.putText(out, titulo, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
    return out


def main():
    nossas = c.nossas_imagens()
    P_v2 = np.load(c.RESULTADOS / "validacao" / "probs_UNET_V2.npz")
    P_ft = np.load(c.RESULTADOS / "validacao" / "probs_UNET_V2_FT.npz")

    saida = c.RESULTADOS / "apresentacao_treinamento"
    (saida / "paineis").mkdir(parents=True, exist_ok=True)

    registros = []
    tot_ws = dict(tp=0, fp=0, fn=0, gt=0, pr=0, inter=0, soma=0)
    tot_ft = dict(tp=0, fp=0, fn=0, gt=0, pr=0, inter=0, soma=0)

    for nm, img14, gt14 in nossas:
        orig = c.ler_cinza(c.NOSSAS / "imagens" / f"{nm}.png")
        base_bgr = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
        p_v2 = P_v2[nm].astype(np.float32)
        p_ft = P_ft[nm].astype(np.float32)

        # U-Net v2 + Watershed Fiji (limiar 0,50, zero-shot)
        ps_v2, itens_v2 = eu.preparar_watershed_imagem(p_v2, sigma=4)
        rot_ws = eu.rotulos_watershed_de_cache(ps_v2, itens_v2, 0.50)
        info_ws = parear_componentes(rot_ws, gt14, limiar_iou=0.20)

        # U-Net v2 FT (CV 5-fold por paciente, limiar 0,98)
        dets_ft = dt.detectar(p_ft, dt.RAIO_REGIAO_UNET)
        mk_ft = dt.mascara(dets_ft, 0.980, gt14.shape)
        _, rot_ft = cv2.connectedComponents(mk_ft.astype(np.uint8))
        info_ft = parear_componentes(rot_ft, gt14, limiar_iou=0.20)

        for tot, inf in ((tot_ws, info_ws), (tot_ft, info_ft)):
            tot["tp"] += inf["tp"]
            tot["fp"] += inf["fp"]
            tot["fn"] += inf["fn"]
            tot["gt"] += inf["n_gt"]
            tot["pr"] += inf["n_pr"]
            tot["inter"] += inf["inter"]
            tot["soma"] += inf["soma"]

        # Painel lado a lado (2 colunas x 900 px = 1800 px)
        p_esq = desenhar_modelo(
            base_bgr, rot_ws, p_v2, info_ws,
            f"Pac {nm} | U-Net v2 + Watershed (0,50, zero-shot): {info_ws['tp']}/{info_ws['n_gt']} TP, {info_ws['fp']} FP, Dice {info_ws['dice']:.2f}",
        )
        p_dir = desenhar_modelo(
            base_bgr, rot_ft, p_ft, info_ft,
            f"Pac {nm} | U-Net v2 FT (0,98, CV por paciente): {info_ft['tp']}/{info_ft['n_gt']} TP, {info_ft['fp']} FP, Dice {info_ft['dice']:.2f}",
        )
        painel = np.hstack([p_esq, p_dir])
        c.salvar_imagem(saida / "paineis" / f"{nm}.jpg", painel)

        registros.append(dict(
            paciente=nm,
            lesoes=info_ws["n_gt"],
            ws_tp=info_ws["tp"], ws_fp=info_ws["fp"], ws_fn=info_ws["fn"], ws_dice=round(info_ws["dice"], 3),
            ft_tp=info_ft["tp"], ft_fp=info_ft["fp"], ft_fn=info_ft["fn"], ft_dice=round(info_ft["dice"], 3),
        ))

    def resumo_tot(t):
        sens = t["tp"] / max(t["gt"], 1)
        prec = t["tp"] / max(t["pr"], 1)
        f1 = 2 * sens * prec / max(sens + prec, 1e-9)
        dice = 2 * t["inter"] / max(t["soma"], 1)
        return dict(tp=t["tp"], gt=t["gt"], fp=t["fp"], fn=t["fn"],
                    sens=sens, prec=prec, f1=f1, fpi=t["fp"] / len(nossas), dice=dice)

    r_ws = resumo_tot(tot_ws)
    r_ft = resumo_tot(tot_ft)

    # Markdown resumo
    md = [
        "# Performance nas 20 Panorâmicas de `Treinamento/` (45 Lesões)",
        "",
        "Avaliação estrita **1-para-1 (Húngaro, `IoU ≥ 0,20`)** sem vazamento de treino:",
        "",
        "| Modelo | Acertos (TP) | Falsos Positivos (FP) | Sensibilidade | Precisão | F1 | FP/img | Dice global |",
        "|---|---|---|---|---|---|---|---|",
        f"| **U-Net v2 + Watershed Fiji (0,50, zero-shot)** | **{r_ws['tp']}/{r_ws['gt']}** | {r_ws['fp']} | **{r_ws['sens']:.1%}** | {r_ws['prec']:.1%} | **{r_ws['f1']:.3f}** | {r_ws['fpi']:.2f} | {r_ws['dice']:.2f} |",
        f"| **U-Net v2 FT (0,98, CV por paciente)** | **{r_ft['tp']}/{r_ft['gt']}** | **{r_ft['fp']}** | {r_ft['sens']:.1%} | **{r_ft['prec']:.1%}** | **{r_ft['f1']:.3f}** | **{r_ft['fpi']:.2f}** | **{r_ft['dice']:.2f}** |",
        "",
        "## Detalhamento paciente a paciente (`01` a `20`)",
        "",
        "| Paciente | Lesões (GT) | U-Net v2 + Watershed (TP / FP / Dice) | U-Net v2 FT CV (TP / FP / Dice) |",
        "|---|---|---|---|",
    ]
    for r in registros:
        md.append(
            f"| {r['paciente']} | {r['lesoes']} | {r['ws_tp']}/{r['lesoes']} · {r['ws_fp']} FP · Dice {r['ws_dice']:.2f} | "
            f"{r['ft_tp']}/{r['lesoes']} · {r['ft_fp']} FP · Dice {r['ft_dice']:.2f} |"
        )
    (saida / "resumo_20_pacientes.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # HTML interativo para apresentação
    cards = []
    for r in registros:
        status_cls = []
        if r["ws_fn"] == 0:
            status_cls.append("perfeito")
        if r["ws_fn"] > 0 or r["ft_fn"] > 0:
            status_cls.append("perdida")
        if r["ws_fp"] > 0 or r["ft_fp"] > 0:
            status_cls.append("fp")
        cards.append(f"""
        <section class="card {' '.join(status_cls)}" id="pac-{r['paciente']}">
          <div class="head">
            <h2>Paciente {r['paciente']} <span class="badge">{r['lesoes']} lesão(ões) GT</span></h2>
            <div class="pills">
              <span class="pill ws">U-Net v2 + Watershed: <b>{r['ws_tp']}/{r['lesoes']} TP</b> · {r['ws_fp']} FP · Dice {r['ws_dice']:.2f}</span>
              <span class="pill ft">U-Net v2 FT (CV): <b>{r['ft_tp']}/{r['lesoes']} TP</b> · {r['ft_fp']} FP · Dice {r['ft_dice']:.2f}</span>
            </div>
          </div>
          <img src="paineis/{r['paciente']}.jpg" loading="lazy" alt="Paciente {r['paciente']}">
        </section>""")

    pagina = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>ML ODONTO — Performance nas 20 Panorâmicas de Treinamento</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d121a; color: #e6edf3; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .sub {{ color: #9fb0c3; margin-bottom: 18px; font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-bottom: 18px; }}
  .kpi {{ background: #151c27; border: 1px solid #263345; border-radius: 10px; padding: 14px 16px; }}
  .kpi h3 {{ margin: 0 0 8px; font-size: 14px; color: #8ec5ff; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .big {{ font-size: 26px; font-weight: 700; margin-bottom: 4px; }}
  .kpi .meta {{ font-size: 13px; color: #b5c4d4; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 16px; background: #151c27; border: 1px solid #263345; border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; }}
  .dot {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }}
  .filters button {{ background: #1b2534; color: #d8e3ee; border: 1px solid #304259; border-radius: 6px; padding: 7px 12px; cursor: pointer; font-size: 13px; }}
  .filters button.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }}
  .card {{ background: #151c27; border: 1px solid #263345; border-radius: 10px; padding: 14px; margin-bottom: 20px; }}
  .card.hidden {{ display: none; }}
  .head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
  h2 {{ margin: 0; font-size: 17px; }}
  .badge {{ background: #223044; color: #93c5fd; font-size: 12px; padding: 3px 8px; border-radius: 999px; margin-left: 8px; font-weight: 500; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 13px; }}
  .pill {{ background: #1c2635; padding: 4px 10px; border-radius: 6px; }}
  .pill.ws b {{ color: #4ade80; }}
  .pill.ft b {{ color: #60a5fa; }}
  img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
</style>
</head>
<body>
  <h1>ML ODONTO — Performance nas 20 Panorâmicas Marcadas (45 Lesões)</h1>
  <div class="sub">Avaliação rigorosa 1-para-1 (algoritmo Húngaro, IoU ≥ 0,20) sem vazamento de dados · Esquerda: U-Net v2 + Watershed Fiji (zero-shot) · Direita: U-Net v2 FT (validação cruzada por paciente).</div>

  <div class="kpis">
    <div class="kpi">
      <h3>U-Net v2 + Watershed Fiji (0,50 · Zero-Shot)</h3>
      <div class="big">F1 {r_ws['f1']:.3f} · {r_ws['tp']}/{r_ws['gt']} ({r_ws['sens']:.1%})</div>
      <div class="meta">Precisão {r_ws['prec']:.1%} · {r_ws['fp']} FP ({r_ws['fpi']:.2f}/img) · Dice {r_ws['dice']:.2f}</div>
    </div>
    <div class="kpi">
      <h3>U-Net v2 FT Local (0,98 · CV 5-Fold)</h3>
      <div class="big">F1 {r_ft['f1']:.3f} · {r_ft['tp']}/{r_ft['gt']} ({r_ft['sens']:.1%})</div>
      <div class="meta">Precisão {r_ft['prec']:.1%} · {r_ft['fp']} FP ({r_ft['fpi']:.2f}/img) · Dice {r_ft['dice']:.2f} · 2× melhor IoU≥0,50</div>
    </div>
    <div class="kpi">
      <h3>Próximo Passo Proposto: Revisão Clínica</h3>
      <div class="big">60 aleatórias + controles negativos</div>
      <div class="meta">Dupla leitura cega no ML ODONTO.exe (Kappa) + auditoria das lesões perdidas para medir especificidade real nas 422 imagens.</div>
    </div>
  </div>

  <div class="legend">
    <span><i class="dot" style="background:#46e65a"></i><b>Verde (TP):</b> Lesão acertada (1:1 IoU ≥ 0,20)</span>
    <span><i class="dot" style="background:#ff463c"></i><b>Vermelho (FP):</b> Falso positivo do modelo</span>
    <span><i class="dot" style="background:#ff8c00"></i><b>Laranja (FN):</b> Lesão marcada pelo especialista que o modelo perdeu</span>
    <span><i class="dot" style="background:#50d2ff"></i><b>Azul-claro fino:</b> Contorno de referência do especialista (GT)</span>
  </div>

  <div class="filters">
    <button class="active" onclick="filtrar('todos', this)">Todos (20)</button>
    <button onclick="filtrar('perfeito', this)">100% acerto na v2+WS</button>
    <button onclick="filtrar('perdida', this)">Com lesão perdida (FN)</button>
    <button onclick="filtrar('fp', this)">Com falso positivo (FP)</button>
  </div>

  {''.join(cards)}

<script>
function filtrar(tipo, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    if (tipo === 'todos' || c.classList.contains(tipo)) c.classList.remove('hidden');
    else c.classList.add('hidden');
  }});
}}
</script>
</body>
</html>"""
    (saida / "apresentacao.html").write_text(pagina, encoding="utf-8")
    print(f"Concluído! U-Net v2+WS: {r_ws['tp']}/{r_ws['gt']} (FP={r_ws['fp']}, F1={r_ws['f1']:.3f}) | "
          f"U-Net v2 FT: {r_ft['tp']}/{r_ft['gt']} (FP={r_ft['fp']}, F1={r_ft['f1']:.3f})")
    print(f"Apresentação salva em: {saida / 'apresentacao.html'}")


if __name__ == "__main__":
    main()
