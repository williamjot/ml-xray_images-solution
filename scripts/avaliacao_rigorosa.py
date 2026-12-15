"""Avaliação rigorosa (Etapa 1): pareamento 1:1, limiar sem vazamento (LOPO),
bootstrap clusterizado por paciente, testes pareados (McNemar) e calibração.

Mantém `comum.avaliar()` inalterada para compatibilidade histórica (equivalência R/C++),
enquanto fornece métricas padronizadas de detecção 1-para-1 (algoritmo Húngaro) e
quantifica o viés de otimismo da seleção de limiar no conjunto de teste.

Uso:
    python scripts/avaliacao_rigorosa.py [--bootstrap 10000] [--testar-tta]

Saída:
    Resultados/auditoria_rigorosa.md
    Resultados/validacao/auditoria_rigorosa.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.stats import binomtest

import comparar
import comum as c
import deteccao as dt


# ------------------------------------------------------------------ pareamento 1:1

def avaliar_1para1(pred, verdade, criterio="iou", limiar_sobre=0.20, devolver_pares=False):
    """Avaliação por imagem com pareamento ótimo 1-para-1 (algoritmo Húngaro).

    Critérios suportados:
      - "iou"       : inter / uniao >= limiar_sobre
      - "gt_cov"    : inter / area_gt >= limiar_sobre (definição textual do README)
      - "pred_cov"  : inter / area_pred >= limiar_sobre (1:1 do critério legado)
      - "centroide" : centróide da componente prevista cai dentro da lesão GT
    """
    inter_total = int((pred & verdade).sum())
    soma_total = int(pred.sum() + verdade.sum())

    nv, rv = cv2.connectedComponents(verdade.astype(np.uint8))
    if criterio == "centroide":
        np_, rp, _, cent = cv2.connectedComponentsWithStats(pred.astype(np.uint8))
    else:
        np_, rp = cv2.connectedComponents(pred.astype(np.uint8))
    n_gt = nv - 1
    n_pr = np_ - 1

    if n_gt == 0 or n_pr == 0:
        res = dict(
            inter=inter_total,
            soma=soma_total,
            lesoes=n_gt,
            lesoes_achadas=0,
            previstas=n_pr,
            previstas_corretas=0,
        )
        if devolver_pares:
            res["gt_achadas_ids"] = set()
            res["pred_corretas_ids"] = set()
        return res

    scores = np.zeros((n_pr, n_gt), dtype=np.float64)

    if criterio == "centroide":
        H, W = verdade.shape
        for pid in range(1, np_):
            cx = int(np.clip(round(float(cent[pid][0])), 0, W - 1))
            cy = int(np.clip(round(float(cent[pid][1])), 0, H - 1))
            gid = int(rv[cy, cx])
            if gid > 0:
                scores[pid - 1, gid - 1] = 1.0
    else:
        gt_areas = np.bincount(rv.ravel(), minlength=nv)
        pred_areas = np.bincount(rp.ravel(), minlength=np_)
        ambos = (rp > 0) & (rv > 0)
        if ambos.any():
            chaves = rp[ambos].astype(np.int64) * nv + rv[ambos].astype(np.int64)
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
                elif criterio == "pred_cov":
                    sc = inter / max(pa, 1)
                else:
                    raise ValueError(f"critério desconhecido: {criterio}")
                if sc >= limiar_sobre:
                    scores[pid - 1, gid - 1] = sc

    linhas, colunas = linear_sum_assignment(-scores)
    pares = [(int(r) + 1, int(col) + 1) for r, col in zip(linhas, colunas) if scores[r, col] > 0]
    tp = len(pares)

    res = dict(
        inter=inter_total,
        soma=soma_total,
        lesoes=n_gt,
        lesoes_achadas=tp,
        previstas=n_pr,
        previstas_corretas=tp,
    )
    if devolver_pares:
        res["pred_corretas_ids"] = {p for p, _ in pares}
        res["gt_achadas_ids"] = {g for _, g in pares}
    return res


def criar_avaliador(nome):
    if nome == "legado":
        return c.avaliar
    if nome == "iou_020":
        return lambda p, v: avaliar_1para1(p, v, criterio="iou", limiar_sobre=0.20)
    if nome == "iou_050":
        return lambda p, v: avaliar_1para1(p, v, criterio="iou", limiar_sobre=0.50)
    if nome == "gt_cov_020":
        return lambda p, v: avaliar_1para1(p, v, criterio="gt_cov", limiar_sobre=0.20)
    if nome == "centroide":
        return lambda p, v: avaliar_1para1(p, v, criterio="centroide")
    raise ValueError(f"avaliador desconhecido: {nome}")


# ------------------------------------------------------------------ estatística

def wilson_ic95(k, n, z=1.959963984540054):
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    centro = (p + z * z / (2.0 * n)) / den
    meio = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (float(max(0.0, centro - meio)), float(min(1.0, centro + meio)))


def f1_de(sens, prec):
    return float(2.0 * sens * prec / max(sens + prec, 1e-9))


def resumir_com_f1(linhas):
    r = c.resumir(linhas)
    r["f1"] = f1_de(r["sensibilidade"], r["precisao"])
    return r


def bootstrap_cluster_pacientes(linhas_por_paciente, n_boot=10000, semente=42):
    """Bootstrap não-paramétrico vetorizado reamostrando pacientes inteiros."""
    n = len(linhas_por_paciente)
    ponto = resumir_com_f1(linhas_por_paciente)
    campos = ("inter", "soma", "lesoes", "lesoes_achadas", "previstas", "previstas_corretas")
    M = np.array([[l[k] for k in campos] for l in linhas_por_paciente], dtype=np.float64)
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, n, size=(n_boot, n))
    S = M[idx].sum(axis=1)  # (n_boot, 6)
    dice = 2.0 * S[:, 0] / np.maximum(S[:, 1], 1.0)
    sens = S[:, 3] / np.maximum(S[:, 2], 1.0)
    prec = S[:, 5] / np.maximum(S[:, 4], 1.0)
    f1 = 2.0 * sens * prec / np.maximum(sens + prec, 1e-9)
    fpi = (S[:, 4] - S[:, 5]) / float(n)
    amostras = dict(sensibilidade=sens, precisao=prec, f1=f1, falsos_por_imagem=fpi, dice=dice)
    ics = {
        k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for k, v in amostras.items()
    }
    return ponto, ics


def mcnemar_exato(acertos_a, acertos_b):
    a = np.asarray(acertos_a, dtype=bool)
    b = np.asarray(acertos_b, dtype=bool)
    so_a = int((a & ~b).sum())
    so_b = int((~a & b).sum())
    pval = float(binomtest(so_a, so_a + so_b, 0.5).pvalue) if (so_a + so_b) > 0 else 1.0
    return dict(n_a=int(a.sum()), n_b=int(b.sum()), so_a=so_a, so_b=so_b, p=pval)


# ------------------------------------------------------------------ limiar sem vazamento (LOPO)

def mascaras_por_limiar(deteccoes_por_img, verdades, limiares=dt.LIMIARES_ESTENDIDOS):
    """Constrói máscaras para todos os limiares em uma única varredura decrescente por imagem."""
    n_t = len(limiares)
    n_img = len(verdades)
    # limiares em ordem crescente -> percorremos do maior para o menor acumulando OR
    saida = [[None] * n_img for _ in range(n_t)]
    for j, (dets, gt) in enumerate(zip(deteccoes_por_img, verdades)):
        m = np.zeros(gt.shape, dtype=bool)
        idx = 0
        n_d = len(dets)
        for ti in range(n_t - 1, -1, -1):
            t = float(limiares[ti])
            while idx < n_d and dets[idx][2] >= t:
                reg, (y0, x0), _ = dets[idx]
                m[y0:y0 + reg.shape[0], x0:x0 + reg.shape[1]] |= reg
                idx += 1
            saida[ti][j] = m.copy()
    return saida


def avaliar_lopo_de_matriz(matriz, limiares=dt.LIMIARES_ESTENDIDOS):
    """Leave-One-Patient-Out usando matriz pré-calculada (T limiares x N pacientes)."""
    n = len(matriz[0])
    linhas_lopo = []
    limiares_escolhidos = []
    for i in range(n):
        melhor_t_idx = 0
        melhor_f1 = -1.0
        for ti in range(len(limiares)):
            treino = [matriz[ti][j] for j in range(n) if j != i]
            r = resumir_com_f1(treino)
            if r["f1"] > melhor_f1:
                melhor_f1 = r["f1"]
                melhor_t_idx = ti
        limiares_escolhidos.append(float(limiares[melhor_t_idx]))
        linhas_lopo.append(matriz[melhor_t_idx][i])
    return linhas_lopo, limiares_escolhidos


def avaliar_lopo_limiar(deteccoes_por_img, verdades, limiares=dt.LIMIARES_ESTENDIDOS, avaliador=None):
    """Leave-One-Patient-Out para seleção de limiar sem vazamento.

    Pré-calcula a matriz (T limiares x N pacientes) de resultados; para cada paciente i,
    escolhe o limiar que maximiza F1 nos outros N-1 pacientes e aplica esse limiar ao paciente i.
    """
    avaliador = avaliador or criar_avaliador("iou_020")
    mascaras = mascaras_por_limiar(deteccoes_por_img, verdades, limiares)
    matriz = [
        [avaliador(mascaras[ti][j], verdades[j]) for j in range(len(verdades))]
        for ti in range(len(limiares))
    ]
    return avaliar_lopo_de_matriz(matriz, limiares)


# ------------------------------------------------------------------ calibração e temperature scaling

def _clip_prob(p, eps=1e-4):
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p):
    p = _clip_prob(p)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def metricas_calibracao(probs, rotulos, n_bins=10):
    """ECE (Expected Calibration Error), Brier Score e NLL."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(rotulos, dtype=np.float64)
    if len(p) == 0:
        return dict(n=0, n_pos=0, ece=0.0, brier=0.0, nll=0.0)
    brier = float(np.mean((p - y) ** 2))
    pc = _clip_prob(p)
    nll = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
    bordas = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b < n_bins - 1:
            m = (p >= bordas[b]) & (p < bordas[b + 1])
        else:
            m = (p >= bordas[b]) & (p <= bordas[b + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(y[m].mean()) - float(p[m].mean()))
    return dict(n=int(len(p)), n_pos=int(y.sum()), ece=float(ece), brier=brier, nll=nll)


def extrair_candidatas_rotuladas(deteccoes_por_img, verdades, criterio="iou", limiar_sobre=0.20):
    """Extrai (paciente_idx, confianca, acertou_bool) para cada componente candidata (conf >= PICO_MIN)."""
    pac_ids, confs, ys = [], [], []
    for i, (dets, gt) in enumerate(zip(deteccoes_por_img, verdades)):
        mk = dt.mascara(dets, dt.PICO_MIN, gt.shape)
        mapa_conf = np.zeros(gt.shape, dtype=np.float32)
        for reg, (y0, x0), conf in dets:
            if conf >= dt.PICO_MIN:
                sub = mapa_conf[y0:y0 + reg.shape[0], x0:x0 + reg.shape[1]]
                sub[reg] = np.maximum(sub[reg], conf)
        res = avaliar_1para1(mk, gt, criterio=criterio, limiar_sobre=limiar_sobre, devolver_pares=True)
        np_, rp = cv2.connectedComponents(mk.astype(np.uint8))
        if np_ > 1:
            from scipy import ndimage as ndi
            max_confs = ndi.maximum(mapa_conf, labels=rp, index=np.arange(1, np_))
            for pid, conf_max in enumerate(np.atleast_1d(max_confs), start=1):
                pac_ids.append(i)
                confs.append(float(conf_max))
                ys.append(1 if pid in res["pred_corretas_ids"] else 0)
    return np.array(pac_ids, dtype=np.int32), np.array(confs, dtype=np.float64), np.array(ys, dtype=np.int32)


def temperature_scaling_lopo(pac_ids, probs, ys):
    """Aplica Temperature Scaling out-of-fold (LOPO por paciente) nos logits das candidatas."""
    if len(probs) == 0 or len(np.unique(ys)) < 2:
        return dict(
            antes=metricas_calibracao(probs, ys),
            depois_lopo=metricas_calibracao(probs, ys),
            temperaturas=[],
            temp_mediana=1.0,
        )
    logits = _logit(probs)
    probs_cal = np.empty_like(probs)
    temps = []
    for i in np.unique(pac_ids):
        tr = pac_ids != i
        te = pac_ids == i
        if len(np.unique(ys[tr])) < 2:
            T = 1.0
        else:
            def nll_t(T):
                p = _clip_prob(_sigmoid(logits[tr] / T))
                return float(-np.mean(ys[tr] * np.log(p) + (1.0 - ys[tr]) * np.log(1.0 - p)))
            opt = minimize_scalar(nll_t, bounds=(0.1, 20.0), method="bounded")
            T = float(opt.x)
        temps.append(T)
        probs_cal[te] = _sigmoid(logits[te] / T)
    return dict(
        antes=metricas_calibracao(probs, ys),
        depois_lopo=metricas_calibracao(probs_cal, ys),
        temperaturas=temps,
        temp_mediana=float(np.median(temps)) if temps else 1.0,
    )


# ------------------------------------------------------------------ diagnósticos de pós-processamento e TTA

def detectar_com_sigma(prob, sigma, raio_regiao=dt.RAIO_REGIAO_UNET):
    h, w = prob.shape
    ps = cv2.GaussianBlur(prob, (0, 0), sigma) if sigma > 0 else prob.astype(np.float32)
    from scipy import ndimage as ndi
    picos = (ps == ndi.maximum_filter(ps, size=2 * dt.RAIO_PICO + 1)) & (ps >= dt.PICO_MIN)
    ys, xs = np.nonzero(picos)
    saida = []
    for i in np.argsort(-ps[ys, xs]):
        y, x = ys[i], xs[i]
        pk = float(ps[y, x])
        y0, y1 = max(0, y - raio_regiao), min(h, y + raio_regiao + 1)
        x0, x1 = max(0, x - raio_regiao), min(w, x + raio_regiao + 1)
        _, rot = cv2.connectedComponents((ps[y0:y1, x0:x1] >= 0.5 * pk).astype(np.uint8))
        saida.append((rot == rot[y - y0, x - x0], (y0, x0), pk))
    return saida


def diagnosticar_suavizacao(P_v2, nossas, sigmas=(0, 2, 4)):
    av = criar_avaliador("iou_020")
    verdades = [m for _, _, m in nossas]
    saida = {}
    for s in sigmas:
        dets = [detectar_com_sigma(P_v2[nm].astype(np.float32), s) for nm, _, _ in nossas]
        r50 = resumir_com_f1([av(dt.mascara(d, 0.5, v.shape), v) for d, v in zip(dets, verdades)])
        curva = dt.froc(dets, verdades, limiares=dt.LIMIARES_ESTENDIDOS, avaliador=av)
        melhor, pontos, _ = dt.resumo_froc(curva)
        saida[str(s)] = dict(em_050=r50, melhor_f1=melhor, sens_05fp=pontos[0.5])
    return saida


def diagnosticar_tta_borda(nossas, pacientes_borda=("03", "10", "17")):
    """Compara previsão normal vs espelhada (sem TTA) nos casos de borda usando U-Net v2."""
    modelo_path = c.MODELOS / "unet_lesoes_v2.pt"
    if not modelo_path.exists():
        return None
    import unet
    modelo, meta = unet.carregar(modelo_path)
    largura = meta.get("largura", 2000)
    por_nome = {nm: (img, m) for nm, img, m in nossas}
    relatorio = []
    for nm in pacientes_borda:
        if nm not in por_nome:
            continue
        img14, gt = por_nome[nm]
        orig = c.ler_cinza(c.NOSSAS / "imagens" / f"{nm}.png")
        img20, _ = c.normalizar(orig, largura)
        p_orig = unet.prever(modelo, img20, espelhar=False)
        p_flip = unet.prever(modelo, img20[:, ::-1].copy(), espelhar=False)[:, ::-1]
        p_tta = 0.5 * (p_orig + p_flip)
        red = lambda p: cv2.resize(p, (img14.shape[1], img14.shape[0]), interpolation=cv2.INTER_AREA)
        p_orig, p_flip, p_tta = red(p_orig), red(p_flip), red(p_tta)
        nv, rv = cv2.connectedComponents(gt.astype(np.uint8))
        for gid in range(1, nv):
            gm = rv == gid
            relatorio.append(dict(
                paciente=nm,
                lesao=gid,
                pmax_orig=float(p_orig[gm].max()),
                pmax_flip=float(p_flip[gm].max()),
                pmax_tta=float(p_tta[gm].max()),
                pmax_tta_suav=float(cv2.GaussianBlur(p_tta, (0, 0), dt.SUAVIZACAO)[gm].max()),
            ))
    return relatorio


# ------------------------------------------------------------------ pipeline principal

def acertos_por_lesao(deteccoes_por_img, verdades, limiar, avaliador_nome="iou_020"):
    hits = []
    for dets, gt in zip(deteccoes_por_img, verdades):
        mk = dt.mascara(dets, limiar, gt.shape)
        nv, rv = cv2.connectedComponents(gt.astype(np.uint8))
        if avaliador_nome == "legado":
            np_, rp = cv2.connectedComponents(mk.astype(np.uint8))
            area = np.bincount(rp.ravel(), minlength=np_)
            sobre = np.bincount(rp[gt], minlength=np_)
            corretas = np.flatnonzero(sobre >= c.FRACAO_ACERTO * np.maximum(area, 1))
            corretas = corretas[corretas > 0]
            achadas = set(np.unique(rv[np.isin(rp, corretas)])) - {0}
        else:
            crit, thr = {"iou_020": ("iou", 0.20), "iou_050": ("iou", 0.50),
                         "gt_cov_020": ("gt_cov", 0.20), "centroide": ("centroide", 0.0)}[avaliador_nome]
            achadas = avaliar_1para1(mk, gt, criterio=crit, limiar_sobre=thr, devolver_pares=True)["gt_achadas_ids"]
        for gid in range(1, nv):
            hits.append(1 if gid in achadas else 0)
    return np.array(hits, dtype=np.int32)


def executar_auditoria(n_boot=10000, testar_tta=False):
    nossas = c.nossas_imagens()
    verdades = [m for _, _, m in nossas]
    criterios = ("iou_020", "iou_050", "gt_cov_020", "centroide", "legado")

    resultados = dict(
        n_pacientes=len(nossas),
        n_lesoes=int(sum(cv2.connectedComponents(v.astype(np.uint8))[0] - 1 for v in verdades)),
        n_boot=n_boot,
        limiares_estendidos=[float(t) for t in dt.LIMIARES_ESTENDIDOS],
        variantes={},
        mcnemar_iou_020={},
        mcnemar_legado={},
    )

    dets_cache = {}
    hits_iou = {}
    hits_legado = {}

    idx_050 = int(np.where(np.isclose(dt.LIMIARES_ESTENDIDOS, 0.5))[0][0])

    for chave, desc, raio in comparar.VARIANTES:
        arq = c.RESULTADOS / "validacao" / f"probs_{chave}.npz"
        if not arq.exists():
            continue
        print(f"Auditando {chave}...", flush=True)
        P = np.load(arq)
        dets = [dt.detectar(P[nm].astype(np.float32), raio) for nm, _, _ in nossas]
        dets_cache[chave] = dets
        mascaras = mascaras_por_limiar(dets, verdades, dt.LIMIARES_ESTENDIDOS)

        # 1) Avaliação multi-critério no limiar fixo 0,50 e no melhor F1 in-sample (grade estendida)
        por_criterio = {}
        matriz_iou_020 = None
        for crit in criterios:
            av = criar_avaliador(crit)
            matriz = [
                [av(mascaras[ti][j], verdades[j]) for j in range(len(verdades))]
                for ti in range(len(dt.LIMIARES_ESTENDIDOS))
            ]
            if crit == "iou_020":
                matriz_iou_020 = matriz
            ponto_050, ic_050 = bootstrap_cluster_pacientes(matriz[idx_050], n_boot=n_boot)

            curva = []
            for ti, t in enumerate(dt.LIMIARES_ESTENDIDOS):
                r = resumir_com_f1(matriz[ti])
                r["limiar"] = float(t)
                curva.append(r)
            melhor_in, pontos_fp, _ = dt.resumo_froc(curva)

            por_criterio[crit] = dict(
                fixo_050=ponto_050,
                fixo_050_ic95=ic_050,
                otimo_insample=melhor_in,
                sens_por_fp={str(k): v for k, v in pontos_fp.items()},
            )

        # 2) LOPO sem vazamento no critério principal (IoU >= 0.20, 1:1) — reusa matriz_iou_020
        linhas_lopo, lims_lopo = avaliar_lopo_de_matriz(matriz_iou_020, dt.LIMIARES_ESTENDIDOS)
        ponto_lopo, ic_lopo = bootstrap_cluster_pacientes(linhas_lopo, n_boot=n_boot)

        # 3) Calibração + Temperature Scaling LOPO por candidata (IoU >= 0.20, 1:1)
        pac_ids, confs, ys = extrair_candidatas_rotuladas(dets, verdades, criterio="iou", limiar_sobre=0.20)
        cal = temperature_scaling_lopo(pac_ids, confs, ys)

        resultados["variantes"][chave] = dict(
            descricao=desc,
            criterios=por_criterio,
            lopo_iou_020=dict(
                metricas=ponto_lopo,
                ic95=ic_lopo,
                limiar_mediana=float(np.median(lims_lopo)),
                limiar_min=float(np.min(lims_lopo)),
                limiar_max=float(np.max(lims_lopo)),
            ),
            calibracao_iou_020=cal,
        )

        # Acertos por lesão no ponto ótimo in-sample (para McNemar pareado)
        t_iou = por_criterio["iou_020"]["otimo_insample"]["limiar"]
        t_leg = por_criterio["legado"]["otimo_insample"]["limiar"]
        hits_iou[chave] = acertos_por_lesao(dets, verdades, t_iou, "iou_020")
        hits_legado[chave] = acertos_por_lesao(dets, verdades, t_leg, "legado")

    if "UNET_V2" in hits_iou:
        for chave in hits_iou:
            if chave == "UNET_V2":
                continue
            resultados["mcnemar_iou_020"][chave] = mcnemar_exato(hits_iou["UNET_V2"], hits_iou[chave])
            resultados["mcnemar_legado"][chave] = mcnemar_exato(hits_legado["UNET_V2"], hits_legado[chave])

    # 4) Diagnóstico de suavização na U-Net v2
    arq_v2 = c.RESULTADOS / "validacao" / "probs_UNET_V2.npz"
    if arq_v2.exists():
        resultados["suavizacao_unet_v2"] = diagnosticar_suavizacao(np.load(arq_v2), nossas)

    if testar_tta:
        resultados["tta_borda_unet_v2"] = diagnosticar_tta_borda(nossas)

    return resultados


def formatar_md(res):
    linhas = [
        "# Auditoria Rigorosa de Performance (Etapa 1)",
        "",
        f"Conjunto local: **{res['n_pacientes']} panorâmicas ({res['n_lesoes']} lesões, 0 controles negativos)** · "
        f"Bootstrap clusterizado por paciente: **B = {res['n_boot']}** · "
        f"Grade de limiares estendida: **0,05 a 0,995**.",
        "",
        "## 1. Pareamento 1:1 (Húngaro) vs métrica legada — limiar fixo 0,50 (sem vazamento)",
        "",
        "| Modelo | 1:1 IoU≥0,20 Sens (IC 95%) | 1:1 IoU≥0,20 Prec | 1:1 IoU≥0,20 F1 | 1:1 IoU≥0,50 Sens | 1:1 gt≥0,20 Sens | 1:1 Centróide | Legado M:N Sens / Prec |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for chave, v in res["variantes"].items():
        c20 = v["criterios"]["iou_020"]["fixo_050"]
        ic20 = v["criterios"]["iou_020"]["fixo_050_ic95"]["sensibilidade"]
        c50 = v["criterios"]["iou_050"]["fixo_050"]
        cgt = v["criterios"]["gt_cov_020"]["fixo_050"]
        cc = v["criterios"]["centroide"]["fixo_050"]
        leg = v["criterios"]["legado"]["fixo_050"]
        linhas.append(
            f"| {v['descricao']} | {c20['sensibilidade']:.1%} [{ic20[0]:.1%}, {ic20[1]:.1%}] | "
            f"{c20['precisao']:.1%} | {c20['f1']:.2f} | {c50['sensibilidade']:.1%} | "
            f"{cgt['sensibilidade']:.1%} | {cc['sensibilidade']:.1%} | "
            f"{leg['sensibilidade']:.1%} / {leg['precisao']:.1%} |"
        )

    linhas += [
        "",
        "## 2. Viés de seleção de limiar (In-sample vs LOPO sem vazamento vs fixo 0,50) — 1:1 IoU≥0,20",
        "",
        "| Modelo | Fixo 0,50 (F1) | LOPO sem vazamento (F1, Sens, Prec, FP/img) | Limiar LOPO (med [min–max]) | Otimista in-sample (F1, limiar) |",
        "|---|---|---|---|---|",
    ]
    for chave, v in res["variantes"].items():
        f50 = v["criterios"]["iou_020"]["fixo_050"]["f1"]
        lo = v["lopo_iou_020"]
        lm = lo["metricas"]
        oi = v["criterios"]["iou_020"]["otimo_insample"]
        linhas.append(
            f"| {v['descricao']} | {f50:.3f} | **{lm['f1']:.3f}** ({lm['sensibilidade']:.1%}, {lm['precisao']:.1%}, {lm['falsos_por_imagem']:.2f}) | "
            f"{lo['limiar_mediana']:.3f} [{lo['limiar_min']:.3f}–{lo['limiar_max']:.3f}] | "
            f"{oi['f1']:.3f} ({oi['limiar']:.3f}) |"
        )

    linhas += [
        "",
        "## 3. Testes pareados exatos de McNemar contra U-Net v2 (por lesão, N=45)",
        "",
        "| Comparação | 1:1 IoU≥0,20 (v2 vs outro, p-valor) | Legado M:N (v2 vs outro, p-valor) |",
        "|---|---|---|",
    ]
    for chave in res["mcnemar_iou_020"]:
        m1 = res["mcnemar_iou_020"][chave]
        m2 = res["mcnemar_legado"][chave]
        desc = res["variantes"][chave]["descricao"]
        linhas.append(
            f"| U-Net v2 vs {desc} | {m1['n_a']}/45 vs {m1['n_b']}/45 (só v2={m1['so_a']}, só outro={m1['so_b']}, **p={m1['p']:.4f}**) | "
            f"{m2['n_a']}/45 vs {m2['n_b']}/45 (p={m2['p']:.4f}) |"
        )

    linhas += [
        "",
        "## 4. Calibração por candidata e Temperature Scaling (LOPO) — 1:1 IoU≥0,20",
        "",
        "| Modelo | Candidatas (TP/Total) | ECE antes → depois | Brier antes → depois | NLL antes → depois | T mediana |",
        "|---|---|---|---|---|---|",
    ]
    for chave, v in res["variantes"].items():
        cal = v["calibracao_iou_020"]
        a, d = cal["antes"], cal["depois_lopo"]
        linhas.append(
            f"| {v['descricao']} | {a['n_pos']}/{a['n']} | {a['ece']:.3f} → **{d['ece']:.3f}** | "
            f"{a['brier']:.3f} → **{d['brier']:.3f}** | {a['nll']:.3f} → **{d['nll']:.3f}** | {cal['temp_mediana']:.2f} |"
        )

    if "suavizacao_unet_v2" in res:
        linhas += [
            "",
            "## 5. Efeito da suavização (`GaussianBlur`) na U-Net v2 — 1:1 IoU≥0,20",
            "",
            "| Sigma | @0,50 Sens / Prec / FP/img / F1 | Melhor F1 (limiar) | Sens c/ ≤0,5 FP/img |",
            "|---|---|---|---|",
        ]
        for s, d in res["suavizacao_unet_v2"].items():
            e = d["em_050"]
            m = d["melhor_f1"]
            linhas.append(
                f"| σ={s} | {e['sensibilidade']:.1%} / {e['precisao']:.1%} / {e['falsos_por_imagem']:.2f} / {e['f1']:.3f} | "
                f"{m['f1']:.3f} ({m['limiar']:.3f}) | {d['sens_05fp']:.1%} |"
            )

    if res.get("tta_borda_unet_v2"):
        linhas += [
            "",
            "## 6. Diagnóstico de TTA (espelhamento) nos casos de borda da U-Net v2",
            "",
            "| Paciente | Lesão | pmax original | pmax espelhada | pmax TTA (média) | pmax TTA suavizada (σ=4) |",
            "|---|---|---|---|---|---|",
        ]
        for r in res["tta_borda_unet_v2"]:
            linhas.append(
                f"| {r['paciente']} | {r['lesao']} | {r['pmax_orig']:.3f} | {r['pmax_flip']:.3f} | "
                f"{r['pmax_tta']:.3f} | {r['pmax_tta_suav']:.3f} |"
            )

    return "\n".join(linhas) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--testar-tta", action="store_true", help="roda U-Net v2 sem/com TTA nos casos de borda")
    args = ap.parse_args()

    res = executar_auditoria(n_boot=args.bootstrap, testar_tta=args.testar_tta)
    out_json = c.RESULTADOS / "validacao" / "auditoria_rigorosa.json"
    out_md = c.RESULTADOS / "auditoria_rigorosa.md"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    md = formatar_md(res)
    out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
