"""Números do manuscrito para o modelo final (U-Net v2 + separação por watershed, limiar 0,50).

Avaliação nas 20 panorâmicas marcadas (45 lesões), que a rede nunca viu no treinamento:
pareamento 1-para-1 (algoritmo húngaro) com IoU >= 0,20; IC95% de Wilson para proporções e
bootstrap por paciente (2.000 reamostragens) para o Dice; maxila = metade superior da imagem.

Uso: python estatisticas_manuscrito.py
Saída: Resultados/manuscrito/estatisticas.json e tabela_pacientes.csv
"""
import csv
import json

import cv2
import numpy as np

import comum as c
from avaliacao_rigorosa import wilson_ic95
from gerar_apresentacao_treinamento import parear_componentes
from gerar_figuras_professor import rotular

LIMIAR = 0.50


def main():
    P = np.load(c.RESULTADOS / "validacao" / "probs_UNET_V2.npz")
    saida = c.RESULTADOS / "manuscrito"
    saida.mkdir(parents=True, exist_ok=True)
    lesoes, pacientes = [], []
    for nm, img14, gt14 in c.nossas_imagens():
        rot = rotular(P[nm].astype(np.float32), LIMIAR, True)
        info = parear_componentes(rot, gt14, limiar_iou=0.20)
        rv = info["rv"]
        h = gt14.shape[0]
        for g in range(1, info["n_gt"] + 1):
            m = rv == g
            ys, xs = np.nonzero(m)
            lesoes.append(dict(paciente=nm, achada=g in info["tp_gts"], maxila=bool(ys.mean() < h / 2),
                               diametro=float(np.sqrt(4 * m.sum() / np.pi))))
        pacientes.append(dict(paciente=nm, lesoes=info["n_gt"], achadas=info["tp"], fp=info["fp"],
                              dice=round(info["dice"], 3), inter=info["inter"], soma=info["soma"],
                              previstas=info["n_pr"]))

    n = len(lesoes)
    tp = sum(l["achada"] for l in lesoes)
    pr = sum(p["previstas"] for p in pacientes)
    fp = sum(p["fp"] for p in pacientes)
    sens_ic = wilson_ic95(tp, n)
    prec_ic = wilson_ic95(tp, pr)
    inter = np.array([p["inter"] for p in pacientes], float)
    soma = np.array([p["soma"] for p in pacientes], float)
    dice = 2 * inter.sum() / soma.sum()
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(2000):
        k = rng.integers(0, len(pacientes), len(pacientes))
        boots.append(2 * inter[k].sum() / soma[k].sum())
    sens, prec = tp / n, tp / pr
    mx = [l for l in lesoes if l["maxila"]]
    md = [l for l in lesoes if not l["maxila"]]
    achadas_d = [l["diametro"] for l in lesoes if l["achada"]]
    perdidas_d = [l["diametro"] for l in lesoes if not l["achada"]]
    perdidas_peq = sum(d < 25 for d in perdidas_d)
    res = dict(
        limiar=LIMIAR, lesoes=n, achadas=tp, previstas=pr, falsos_positivos=fp, imagens=len(pacientes),
        sensibilidade=sens, sensibilidade_ic95=sens_ic, precisao=prec, precisao_ic95=prec_ic,
        f1=2 * sens * prec / (sens + prec), fp_por_imagem=fp / len(pacientes),
        dice=dice, dice_ic95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        pacientes_com_todas=sum(p["achadas"] == p["lesoes"] for p in pacientes),
        pacientes_sem_fp=sum(p["fp"] == 0 for p in pacientes),
        maxila=dict(total=len(mx), achadas=sum(l["achada"] for l in mx)),
        mandibula=dict(total=len(md), achadas=sum(l["achada"] for l in md)),
        diametro_mediano_achadas=float(np.median(achadas_d)), diametro_iqr_achadas=np.percentile(achadas_d, [25, 75]).tolist(),
        diametro_mediano_perdidas=float(np.median(perdidas_d)), diametro_iqr_perdidas=np.percentile(perdidas_d, [25, 75]).tolist(),
        perdidas_menores_25px=perdidas_peq, perdidas_maxila=sum(l["maxila"] and not l["achada"] for l in lesoes),
        diametro_mediano_todas=float(np.median([l["diametro"] for l in lesoes])),
    )
    sens_por_tamanho = {}
    for nome, a, b in (("<25 px", 0, 25), ("25-40 px", 25, 40), (">=40 px", 40, 1e9)):
        g = [l for l in lesoes if a <= l["diametro"] < b]
        sens_por_tamanho[nome] = dict(total=len(g), achadas=sum(l["achada"] for l in g))
    res["por_tamanho"] = sens_por_tamanho
    (saida / "estatisticas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(saida / "tabela_pacientes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["paciente", "lesoes", "achadas", "fp", "dice"], delimiter=";",
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(pacientes)
    with open(saida / "lesoes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(lesoes[0]), delimiter=";")
        w.writeheader()
        w.writerows(lesoes)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
