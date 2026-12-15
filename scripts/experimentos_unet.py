"""Experimentos comparativos com U-Net nas 20 panorâmicas marcadas (45 lesões).

Avalia de forma rigorosa (pareamento 1:1 Húngaro IoU>=0.20 e IoU>=0.50, LOPO sem vazamento
na grade estendida 0.05..0.995, bootstrap clusterizado por paciente B=10000):
  1. Variantes de TTA na U-Net v2 (média de prob, média de logits, sem TTA, max)
  2. Pós-processamento estilo Fiji: Marker-Controlled Watershed + suavização (sigma=2 vs 4)
  3. Comparação justa de todas as U-Nets (v1, v1 FT, v2, v2 FT) e ensembles out-of-fold
  4. Detalhamento por paciente (01..20) para apresentação

Uso:
    python scripts/experimentos_unet.py

Saída:
    Resultados/relatorio_reuniao_unet.md
    Resultados/validacao/experimentos_unet.json
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.segmentation import watershed

import avaliacao_rigorosa as ar
import comum as c
import deteccao as dt
import unet


def prever_logits_duplo(modelo, img):
    """Devolve (logits_orig, logits_flip_alinhado) na forma (H, W) da imagem normalizada."""
    h, w = img.shape
    H, W = -(-h // 32) * 32, -(-w // 32) * 32
    x = np.pad(img, ((0, H - h), (0, W - w)), mode="reflect").astype(np.float32) / 255.0
    disp = next(modelo.parameters()).device
    t = torch.from_numpy(x)[None, None].to(disp)
    with torch.no_grad():
        z1 = modelo(t)[0, 0, :h, :w].float().cpu().numpy()
        z2 = modelo(t.flip(-1)).flip(-1)[0, 0, :h, :w].float().cpu().numpy()
    return z1, z2


def sigmoid(z):
    return (1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))).astype(np.float32)


def preparar_watershed_imagem(prob, sigma=dt.SUAVIZACAO, raio_pico=dt.RAIO_PICO, raio_regiao=dt.RAIO_REGIAO_UNET):
    """Pré-calcula mapa suavizado, platôs de máximos locais (NMS) e regiões de meia-altura uma única vez."""
    h, w = prob.shape
    ps = cv2.GaussianBlur(prob, (0, 0), sigma) if sigma > 0 else prob.astype(np.float32)
    picos = (ps == ndi.maximum_filter(ps, size=2 * raio_pico + 1)) & (ps >= dt.PICO_MIN)
    if not picos.any():
        return ps, []

    n_pl, lab_pl, _, cent_pl = cv2.connectedComponentsWithStats(picos.astype(np.uint8))
    max_pl = ndi.maximum(ps, labels=lab_pl, index=np.arange(1, n_pl))
    candidatos = []
    for k, pk in enumerate(np.atleast_1d(max_pl), start=1):
        cx = int(np.clip(round(float(cent_pl[k][0])), 0, w - 1))
        cy = int(np.clip(round(float(cent_pl[k][1])), 0, h - 1))
        candidatos.append((float(pk), cy, cx, k))
    candidatos.sort(reverse=True)

    aceitos = []
    for pk, cy, cx, k in candidatos:
        if all((cy - ay) ** 2 + (cx - ax) ** 2 > raio_pico ** 2 for _, ay, ax, _ in aceitos):
            aceitos.append((pk, cy, cx, k))

    itens = []
    for pk, y, x, k_pl in aceitos:
        y0, y1 = max(0, y - raio_regiao), min(h, y + raio_regiao + 1)
        x0, x1 = max(0, x - raio_regiao), min(w, x + raio_regiao + 1)
        _, rot = cv2.connectedComponents((ps[y0:y1, x0:x1] >= 0.5 * pk).astype(np.uint8))
        if rot[y - y0, x - x0] == 0:
            pys, pxs = np.nonzero(lab_pl == k_pl)
            y, x = int(pys[0]), int(pxs[0])
            y0, y1 = max(0, y - raio_regiao), min(h, y + raio_regiao + 1)
            x0, x1 = max(0, x - raio_regiao), min(w, x + raio_regiao + 1)
            _, rot = cv2.connectedComponents((ps[y0:y1, x0:x1] >= 0.5 * pk).astype(np.uint8))
        reg = rot == rot[y - y0, x - x0]
        itens.append((pk, y, x, y0, x0, reg))
    return ps, itens


def rotulos_watershed_de_cache(ps, itens, limiar):
    """Aplica watershed apenas sobre os marcadores >= limiar, recortando na bounding box da máscara."""
    h, w = ps.shape
    ativos = [it for it in itens if it[0] >= limiar]
    if not ativos:
        return np.zeros((h, w), dtype=np.int32)
    mascara_unida = np.zeros((h, w), dtype=bool)
    marcadores = np.zeros((h, w), dtype=np.int32)
    for idx_m, (_, y, x, y0, x0, reg) in enumerate(ativos, start=1):
        mascara_unida[y0:y0 + reg.shape[0], x0:x0 + reg.shape[1]] |= reg
        marcadores[y, x] = idx_m
    if len(ativos) == 1:
        return mascara_unida.astype(np.int32)
    # Roda watershed apenas na bounding box ativa (10x mais rápido)
    ys, xs = np.nonzero(mascara_unida)
    r0, r1 = int(ys.min()), int(ys.max()) + 1
    c0, c1 = int(xs.min()), int(xs.max()) + 1
    out = np.zeros((h, w), dtype=np.int32)
    out[r0:r1, c0:c1] = watershed(-ps[r0:r1, c0:c1], markers=marcadores[r0:r1, c0:c1], mask=mascara_unida[r0:r1, c0:c1])
    return out


def avaliar_rotulos_1para1(rotulos_pred, verdade, criterio="iou", limiar_sobre=0.20):
    """Avaliação 1:1 Húngaro diretamente sobre mapa de rótulos (preserva separação do watershed)."""
    from scipy.optimize import linear_sum_assignment

    pred_bool = rotulos_pred > 0
    inter_total = int((pred_bool & verdade).sum())
    soma_total = int(pred_bool.sum() + verdade.sum())

    nv, rv = cv2.connectedComponents(verdade.astype(np.uint8))
    n_gt = nv - 1
    n_pr = int(rotulos_pred.max())

    if n_gt == 0 or n_pr == 0:
        return dict(inter=inter_total, soma=soma_total, lesoes=n_gt,
                    lesoes_achadas=0, previstas=n_pr, previstas_corretas=0)

    gt_areas = np.bincount(rv.ravel(), minlength=nv)
    pred_areas = np.bincount(rotulos_pred.ravel(), minlength=n_pr + 1)
    scores = np.zeros((n_pr, n_gt), dtype=np.float64)

    ambos = (rotulos_pred > 0) & (rv > 0)
    if ambos.any():
        chaves = rotulos_pred[ambos].astype(np.int64) * nv + rv[ambos].astype(np.int64)
        unicas, contagens = np.unique(chaves, return_counts=True)
        for chave, inter in zip(unicas, contagens):
            pid = int(chave // nv)
            gid = int(chave % nv)
            pa = int(pred_areas[pid])
            ga = int(gt_areas[gid])
            inter = int(inter)
            if criterio == "iou":
                sc = inter / max(pa + ga - inter, 1)
            elif criterio == "gt_cov":
                sc = inter / max(ga, 1)
            else:
                sc = inter / max(pa, 1)
            if sc >= limiar_sobre:
                scores[pid - 1, gid - 1] = sc

    linhas, colunas = linear_sum_assignment(-scores)
    tp = int(sum(1 for r, col in zip(linhas, colunas) if scores[r, col] > 0))
    return dict(inter=inter_total, soma=soma_total, lesoes=n_gt,
                lesoes_achadas=tp, previstas=n_pr, previstas_corretas=tp)


def avaliar_experimento(nome, probs_lista, verdades, sigma=4, usar_watershed=False, n_boot=10000):
    limiares = dt.LIMIARES_ESTENDIDOS
    idx_050 = int(np.where(np.isclose(limiares, 0.5))[0][0])
    n_img = len(verdades)

    if not usar_watershed:
        dets = [ar.detectar_com_sigma(p, sigma, dt.RAIO_REGIAO_UNET) for p in probs_lista]
        mascaras = ar.mascaras_por_limiar(dets, verdades, limiares)
        av20 = ar.criar_avaliador("iou_020")
        av50 = ar.criar_avaliador("iou_050")
        avleg = ar.criar_avaliador("legado")
        # Memoiza por contagem de detecções ativas por imagem (evita reavaliar máscaras idênticas)
        mat20 = [[None] * n_img for _ in range(len(limiares))]
        for j in range(n_img):
            cache_n = {}
            for ti, t in enumerate(limiares):
                cnt = sum(1 for _, _, conf in dets[j] if conf >= float(t))
                if cnt not in cache_n:
                    cache_n[cnt] = av20(mascaras[ti][j], verdades[j])
                mat20[ti][j] = cache_n[cnt]
        ponto_50_iou50 = ar.resumir_com_f1([av50(mascaras[idx_050][j], verdades[j]) for j in range(n_img)])
        ponto_50_leg = ar.resumir_com_f1([avleg(mascaras[idx_050][j], verdades[j]) for j in range(n_img)])
        get_iou50 = lambda idx: ar.resumir_com_f1([av50(mascaras[idx][j], verdades[j]) for j in range(n_img)])
    else:
        caches = [preparar_watershed_imagem(p, sigma=sigma) for p in probs_lista]
        mat20 = [[None] * n_img for _ in range(len(limiares))]
        rot_cache_por_img = [{} for _ in range(n_img)]
        for j in range(n_img):
            ps, itens = caches[j]
            cache_eval = {}
            for ti, t in enumerate(limiares):
                cnt = sum(1 for it in itens if it[0] >= float(t))
                if cnt not in cache_eval:
                    rot = rotulos_watershed_de_cache(ps, itens, float(t))
                    rot_cache_por_img[j][cnt] = rot
                    cache_eval[cnt] = avaliar_rotulos_1para1(rot, verdades[j], "iou", 0.20)
                mat20[ti][j] = cache_eval[cnt]

        def get_rot(idx, j):
            _, itens = caches[j]
            cnt = sum(1 for it in itens if it[0] >= float(limiares[idx]))
            return rot_cache_por_img[j][cnt]

        ponto_50_iou50 = ar.resumir_com_f1([avaliar_rotulos_1para1(get_rot(idx_050, j), verdades[j], "iou", 0.50) for j in range(n_img)])
        ponto_50_leg = ar.resumir_com_f1([c.avaliar(get_rot(idx_050, j) > 0, verdades[j]) for j in range(n_img)])
        get_iou50 = lambda idx: ar.resumir_com_f1([avaliar_rotulos_1para1(get_rot(idx, j), verdades[j], "iou", 0.50) for j in range(n_img)])

    ponto_050, ic_050 = ar.bootstrap_cluster_pacientes(mat20[idx_050], n_boot=n_boot)

    linhas_lopo, lims_lopo = ar.avaliar_lopo_de_matriz(mat20, limiares)
    ponto_lopo, ic_lopo = ar.bootstrap_cluster_pacientes(linhas_lopo, n_boot=n_boot)

    curva = []
    for ti, t in enumerate(limiares):
        r = ar.resumir_com_f1(mat20[ti])
        r["limiar"] = float(t)
        curva.append(r)
    melhor_in, pontos_fp, _ = dt.resumo_froc(curva)

    lim_med = float(np.median(lims_lopo))
    idx_med = int(np.argmin(np.abs(limiares - lim_med)))
    iou50_lopo_med = get_iou50(idx_med)

    return dict(
        nome=nome,
        sigma=sigma,
        watershed=usar_watershed,
        fixo_050_iou20=ponto_050,
        fixo_050_iou20_ic95=ic_050,
        fixo_050_iou50=ponto_50_iou50,
        fixo_050_legado=ponto_50_leg,
        lopo_iou20=ponto_lopo,
        lopo_iou20_ic95=ic_lopo,
        lopo_limiar_med=lim_med,
        lopo_limiar_min=float(np.min(lims_lopo)),
        lopo_limiar_max=float(np.max(lims_lopo)),
        iou50_no_limiar_lopo=iou50_lopo_med,
        otimo_insample_iou20=melhor_in,
        sens_05fp_iou20=pontos_fp[0.5],
        por_paciente_lopo=linhas_lopo,
    )


def main():
    nossas = c.nossas_imagens()
    nomes = [nm for nm, _, _ in nossas]
    verdades = [m for _, _, m in nossas]

    # 1) Inferência U-Net v2 para extrair logits originais e espelhados nas 20 panorâmicas
    cache_logits = c.RESULTADOS / "validacao" / "logits_UNET_V2_duplo.npz"
    if cache_logits.exists():
        print("Carregando logits U-Net v2 em cache...", flush=True)
        Z = np.load(cache_logits)
        z1_list = [Z[f"{nm}_orig"].astype(np.float32) for nm in nomes]
        z2_list = [Z[f"{nm}_flip"].astype(np.float32) for nm in nomes]
    else:
        print("Rodando inferência U-Net v2 (logits orig + flip) nas 20 panorâmicas...", flush=True)
        modelo, meta = unet.carregar(c.MODELOS / "unet_lesoes_v2.pt")
        largura = meta.get("largura", 2000)
        z1_list, z2_list = [], []
        t0 = time.time()
        salvar_dict = {}
        for k, (nm, img14, _) in enumerate(nossas, 1):
            orig = c.ler_cinza(c.NOSSAS / "imagens" / f"{nm}.png")
            img20, _ = c.normalizar(orig, largura)
            z1, z2 = prever_logits_duplo(modelo, img20)
            z1_r = cv2.resize(z1, (img14.shape[1], img14.shape[0]), interpolation=cv2.INTER_AREA)
            z2_r = cv2.resize(z2, (img14.shape[1], img14.shape[0]), interpolation=cv2.INTER_AREA)
            z1_list.append(z1_r)
            z2_list.append(z2_r)
            salvar_dict[f"{nm}_orig"] = z1_r.astype(np.float16)
            salvar_dict[f"{nm}_flip"] = z2_r.astype(np.float16)
            print(f"  [{k}/20] pac {nm} ({(time.time() - t0) / k:.1f}s/img)", flush=True)
        np.savez_compressed(cache_logits, **salvar_dict)

    # Mapas de probabilidade derivados dos logits da U-Net v2
    p_v2_orig = [sigmoid(z1) for z1 in z1_list]
    p_v2_tta_prob = [0.5 * (sigmoid(z1) + sigmoid(z2)) for z1, z2 in zip(z1_list, z2_list)]
    p_v2_tta_logit = [sigmoid(0.5 * (z1 + z2)) for z1, z2 in zip(z1_list, z2_list)]
    p_v2_tta_max = [np.maximum(sigmoid(z1), sigmoid(z2)) for z1, z2 in zip(z1_list, z2_list)]

    # Mapas salvos das outras U-Nets (todos out-of-fold)
    carregar_npz = lambda k: [np.load(c.RESULTADOS / "validacao" / f"probs_{k}.npz")[nm].astype(np.float32) for nm in nomes]
    p_v1 = carregar_npz("UNET")
    p_v1_ft = carregar_npz("UNET_FT")
    p_v2_saved = carregar_npz("UNET_V2")
    p_v2_ft = carregar_npz("UNET_V2_FT")

    p_ens_v1_v2 = [0.5 * a + 0.5 * b for a, b in zip(p_v1, p_v2_saved)]
    p_ens_v2_v2ft = [0.5 * a + 0.5 * b for a, b in zip(p_v2_saved, p_v2_ft)]
    p_ens_v1ft_v2ft = [0.5 * a + 0.5 * b for a, b in zip(p_v1_ft, p_v2_ft)]

    experimentos_cfg = [
        ("U-Net v2 (atual: TTA prob, σ=4)", p_v2_saved, 4, False),
        ("U-Net v2 (TTA prob, σ=2)", p_v2_saved, 2, False),
        ("U-Net v2 (TTA prob, σ=4 + Watershed Fiji)", p_v2_saved, 4, True),
        ("U-Net v2 (TTA prob, σ=2 + Watershed Fiji)", p_v2_saved, 2, True),
        ("U-Net v2 (sem TTA, σ=2 + Watershed)", p_v2_orig, 2, True),
        ("U-Net v2 (TTA logits, σ=2 + Watershed)", p_v2_tta_logit, 2, True),
        ("U-Net v2 (TTA max, σ=2 + Watershed)", p_v2_tta_max, 2, True),
        ("U-Net v1 (só Hanói, σ=4)", p_v1, 4, False),
        ("U-Net v1 + ajuste fino CV (σ=4)", p_v1_ft, 4, False),
        ("U-Net v1 + ajuste fino CV (σ=2 + Watershed)", p_v1_ft, 2, True),
        ("U-Net v2 + ajuste fino CV (σ=4)", p_v2_ft, 4, False),
        ("U-Net v2 + ajuste fino CV (σ=2 + Watershed)", p_v2_ft, 2, True),
        ("Ensemble U-Net v1 + v2 (só Hanói, σ=2 + Watershed)", p_ens_v1_v2, 2, True),
        ("Ensemble U-Net v2 + v2 FT (CV, σ=2 + Watershed)", p_ens_v2_v2ft, 2, True),
        ("Ensemble U-Net v1 FT + v2 FT (CV, σ=2 + Watershed)", p_ens_v1ft_v2ft, 2, True),
    ]

    resultados = []
    for nome, probs, sig, ws in experimentos_cfg:
        print(f"Avaliando: {nome}...", flush=True)
        resultados.append(avaliar_experimento(nome, probs, verdades, sigma=sig, usar_watershed=ws))

    # Salvar JSON
    out_json = c.RESULTADOS / "validacao" / "experimentos_unet.json"
    out_json.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")

    # Montar relatório pronto para a reunião
    melhor_lopo = max(resultados, key=lambda r: r["lopo_iou20"]["f1"])
    linhas = [
        "# Reavaliação U-Net nas 20 Panorâmicas Marcadas (45 Lesões)",
        "",
        "Protocolo rigoroso: pareamento **1-para-1 (algoritmo Húngaro)** em `IoU ≥ 0,20` (detecção) e `IoU ≥ 0,50` (localização estrita), "
        "seleção de limiar **sem vazamento (LOPO)** em grade estendida (`0,05–0,995`) e **IC 95% por bootstrap clusterizado por paciente** ($B=10.000$).",
        "",
        "## 1. Comparação geral das variantes U-Net (LOPO sem vazamento — 1:1 IoU ≥ 0,20)",
        "",
        "| Configuração | F1 LOPO | Sensibilidade LOPO (IC 95%) | Precisão LOPO | FP/img | Dice | Limiar LOPO | Sens. IoU≥0,50 | Sens. ≤0,5 FP/img |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in resultados:
        m = r["lopo_iou20"]
        ic = r["lopo_iou20_ic95"]["sensibilidade"]
        i50 = r["iou50_no_limiar_lopo"]["sensibilidade"]
        destaque = "**" if r["nome"] == melhor_lopo["nome"] else ""
        linhas.append(
            f"| {destaque}{r['nome']}{destaque} | {destaque}{m['f1']:.3f}{destaque} | "
            f"{m['sensibilidade']:.1%} [{ic[0]:.1%}, {ic[1]:.1%}] | {m['precisao']:.1%} | "
            f"{m['falsos_por_imagem']:.2f} | {m['dice']:.2f} | {r['lopo_limiar_med']:.3f} | "
            f"{i50:.1%} | {r['sens_05fp_iou20']:.1%} |"
        )

    linhas += [
        "",
        "## 2. Comparação no limiar fixo 0,50 (sem nenhum ajuste de limiar)",
        "",
        "| Configuração | 1:1 IoU≥0,20 (Sens / Prec / FP/img / F1) | 1:1 IoU≥0,50 Sens | Métrica legada M:N (Sens / Prec) |",
        "|---|---|---|---|",
    ]
    for r in resultados:
        m = r["fixo_050_iou20"]
        i50 = r["fixo_050_iou50"]
        leg = r["fixo_050_legado"]
        linhas.append(
            f"| {r['nome']} | {m['sensibilidade']:.1%} / {m['precisao']:.1%} / {m['falsos_por_imagem']:.2f} / {m['f1']:.3f} | "
            f"{i50['sensibilidade']:.1%} | {leg['sensibilidade']:.1%} / {leg['precisao']:.1%} |"
        )

    # Tabela por paciente para a melhor configuração LOPO e para a U-Net v2 baseline
    base_v2 = resultados[0]
    linhas += [
        "",
        f"## 3. Resultado paciente a paciente (1:1 IoU ≥ 0,20, LOPO): Baseline vs Melhor ({melhor_lopo['nome']})",
        "",
        "| Paciente | Lesões | U-Net v2 atual (Achadas / FP) | Melhor U-Net LOPO (Achadas / FP) |",
        "|---|---|---|---|",
    ]
    for nm, b_row, m_row in zip(nomes, base_v2["por_paciente_lopo"], melhor_lopo["por_paciente_lopo"]):
        fp_b = b_row["previstas"] - b_row["previstas_corretas"]
        fp_m = m_row["previstas"] - m_row["previstas_corretas"]
        linhas.append(
            f"| {nm} | {b_row['lesoes']} | {b_row['lesoes_achadas']}/{b_row['lesoes']} ({fp_b} FP) | "
            f"{m_row['lesoes_achadas']}/{m_row['lesoes']} ({fp_m} FP) |"
        )

    out_md = c.RESULTADOS / "relatorio_reuniao_unet.md"
    md = "\n".join(linhas) + "\n"
    out_md.write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
