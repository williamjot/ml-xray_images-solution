"""Validação externa independente no conjunto DENTEX (50 com lesão + 50 sem lesão).

Nem a U-Net v2 (treinada só em Hanói) nem a U-Net v2 FT (ajustada apenas nas 20 locais)
viram nenhuma imagem do DENTEX no treino. O DENTEX contém panorâmicas anotadas com
diagnósticos por dente (`category_id_3 == 2`: Periapical Lesion) e controles negativos
reais (dentes saudáveis, cáries, cáries profundas e impactados).

Uso:
    python scripts/validar_dentex.py [--n-pos 50] [--n-neg 50] [--semente 42]

Saída:
    Resultados/validacao_externa_dentex.md
    Resultados/validacao/validacao_externa_dentex.json
    Resultados/validacao/dentex_probs_50x50.npz
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

import avaliacao_rigorosa as ar
import comum as c
import deteccao as dt
import experimentos_unet as eu
import unet

DENTEX_DIR = c.RAIZ / "Externos" / "DENTEX"
DENTEX_JSON = DENTEX_DIR / "train_quadrant_enumeration_disease.json"
DENTEX_IMGS = DENTEX_DIR / "imagens"


def carregar_amostra_dentex(n_pos=50, n_neg=50, semente=42):
    """Seleciona amostra balanceada determinística (n_pos com lesão periapical + n_neg sem)."""
    d = json.loads(DENTEX_JSON.read_text(encoding="utf-8"))
    cats = d.get("categories_3", [])
    periap_ids = {cat["id"] for cat in cats if "periap" in cat["name"].lower()}

    por_img = {im["id"]: dict(info=im, periap=[]) for im in d["images"]}
    for ann in d["annotations"]:
        if ann.get("category_id_3") in periap_ids:
            por_img[ann["image_id"]]["periap"].append(ann)

    pos = [v for v in por_img.values() if len(v["periap"]) > 0 and (DENTEX_IMGS / v["info"]["file_name"]).exists()]
    neg = [v for v in por_img.values() if len(v["periap"]) == 0 and (DENTEX_IMGS / v["info"]["file_name"]).exists()]
    pos.sort(key=lambda x: x["info"]["file_name"])
    neg.sort(key=lambda x: x["info"]["file_name"])

    rng = np.random.default_rng(semente)
    idx_pos = sorted(rng.choice(len(pos), min(n_pos, len(pos)), replace=False))
    idx_neg = sorted(rng.choice(len(neg), min(n_neg, len(neg)), replace=False))
    amostra = [pos[i] for i in idx_pos] + [neg[i] for i in idx_neg]
    return amostra


def mascaras_dentes_periap(item, forma14, dilatacao_px=25):
    """Constrói lista de máscaras individuais (uma por dente com lesão periapical) em 1400 px."""
    H0, W0 = item["info"]["height"], item["info"]["width"]
    H1, W1 = forma14
    sx, sy = W1 / W0, H1 / H0
    estritas, dilatadas = [], []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilatacao_px + 1, 2 * dilatacao_px + 1))

    for ann in item["periap"]:
        m = np.zeros((H1, W1), dtype=np.uint8)
        for seg in ann.get("segmentation", []):
            pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        if m.any():
            estritas.append(m > 0)
            dilatadas.append(cv2.dilate(m, kernel) > 0)
    return estritas, dilatadas


def carregar_motor_inferencia(caminho_pt, caminho_onnx=None):
    """Usa ONNX Runtime se disponível (mais rápido em CPU); senão PyTorch."""
    if caminho_onnx is not None and Path(caminho_onnx).exists():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(caminho_onnx), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

        def prever_ort(img_norm):
            h, w = img_norm.shape
            H, W = -(-h // 32) * 32, -(-w // 32) * 32
            x = np.pad(img_norm, ((0, H - h), (0, W - w)), mode="reflect").astype(np.float32) / 255.0
            out = sess.run([out_name], {inp_name: x[None, None]})[0]
            return out[0, 0, :h, :w].astype(np.float32)

        return prever_ort, "ONNX Runtime"

    modelo, _ = unet.carregar(caminho_pt)
    return (lambda img_norm: unet.prever(modelo, img_norm, espelhar=True)), "PyTorch CPU"


def exportar_onnx_se_preciso(caminho_pt, caminho_onnx):
    """Exporta modelo PyTorch (.pt) para ONNX (com TTA) para acelerar inferência CPU."""
    if caminho_onnx.exists():
        return True
    try:
        import torch
        modelo, _ = unet.carregar(caminho_pt)

        class InferenceGraph(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.model = m

            def forward(self, image):
                direct = torch.sigmoid(self.model(image))
                mirrored = torch.sigmoid(self.model(torch.flip(image, dims=(-1,))))
                return (direct + torch.flip(mirrored, dims=(-1,))) / 2

        g = InferenceGraph(modelo.eval()).eval()
        ex = torch.linspace(0, 1, 256 * 320, dtype=torch.float32).reshape(1, 1, 256, 320)
        with torch.inference_mode():
            torch.onnx.export(
                g, (ex,), str(caminho_onnx),
                input_names=["image"], output_names=["probability"],
                dynamic_axes={"image": {2: "height", 3: "width"}, "probability": {2: "height", 3: "width"}},
                opset_version=18,
            )
        return True
    except Exception as e:
        print(f"Aviso: exportação ONNX falhou ({e}), usando PyTorch CPU.", flush=True)
        return False


def avaliar_dentes_1para1(rotulos_pred, gt_lista):
    """Pareamento 1:1 Húngaro entre detecções previstas e lista de máscaras de dentes GT.

    Uma detecção casa com um dente GT se >=20% da área prevista cai dentro da máscara do dente
    OU se o centróide da detecção cai dentro da máscara do dente.
    """
    n_gt = len(gt_lista)
    n_pr = int(rotulos_pred.max())
    if n_gt == 0 or n_pr == 0:
        return dict(tp=0, n_gt=n_gt, n_pr=n_pr, fp=n_pr)

    scores = np.zeros((n_pr, n_gt), dtype=np.float64)
    H, W = rotulos_pred.shape
    for pid in range(1, n_pr + 1):
        pm = rotulos_pred == pid
        pa = int(pm.sum())
        if pa == 0:
            continue
        ys, xs = np.nonzero(pm)
        cy = int(np.clip(round(float(ys.mean())), 0, H - 1))
        cx = int(np.clip(round(float(xs.mean())), 0, W - 1))
        for gid, gm in enumerate(gt_lista):
            inter = int((pm & gm).sum())
            cov = inter / pa
            if cov >= 0.20 or bool(gm[cy, cx]):
                scores[pid - 1, gid] = max(cov, 0.20)

    linhas, colunas = linear_sum_assignment(-scores)
    tp = int(sum(1 for r, col in zip(linhas, colunas) if scores[r, col] > 0))
    return dict(tp=tp, n_gt=n_gt, n_pr=n_pr, fp=n_pr - tp)


def avaliar_configuracao(nome, probs, amostra, gts_estritas, gts_dilatadas, limiar, usar_watershed=False):
    img_tp = img_fn = img_tn = img_fp = 0
    scores_img = []
    labels_img = []
    fp_negativos = []
    dentes_dil = []
    dentes_est = []

    for p, item, gt_e, gt_d in zip(probs, amostra, gts_estritas, gts_dilatadas):
        tem_lesao = len(item["periap"]) > 0
        labels_img.append(1 if tem_lesao else 0)

        # Score contínuo por imagem = maior pico suavizado (>= 0)
        ps = cv2.GaussianBlur(p, (0, 0), dt.SUAVIZACAO)
        scores_img.append(float(ps.max()))

        if usar_watershed:
            ps_c, itens_c = eu.preparar_watershed_imagem(p, sigma=dt.SUAVIZACAO)
            rot = eu.rotulos_watershed_de_cache(ps_c, itens_c, limiar)
        else:
            dets = dt.detectar(p, dt.RAIO_REGIAO_UNET)
            mk = dt.mascara(dets, limiar, p.shape)
            _, rot = cv2.connectedComponents(mk.astype(np.uint8))

        n_det = int(rot.max())
        if tem_lesao:
            if n_det > 0:
                img_tp += 1
            else:
                img_fn += 1
        else:
            if n_det == 0:
                img_tn += 1
            else:
                img_fp += 1
            fp_negativos.append(n_det)

        dentes_dil.append(avaliar_dentes_1para1(rot, gt_d))
        dentes_est.append(avaliar_dentes_1para1(rot, gt_e))

    n_pos = img_tp + img_fn
    n_neg = img_tn + img_fp
    sens_img = img_tp / max(n_pos, 1)
    espec_img = img_tn / max(n_neg, 1)
    vpp_img = img_tp / max(img_tp + img_fp, 1)
    vpn_img = img_tn / max(img_tn + img_fn, 1)
    acur_img = (img_tp + img_tn) / max(n_pos + n_neg, 1)
    auroc_img = float(roc_auc_score(labels_img, scores_img))

    def resumir_dentes(lista):
        tp = sum(r["tp"] for r in lista)
        ngt = sum(r["n_gt"] for r in lista)
        npr = sum(r["n_pr"] for r in lista)
        fp = sum(r["fp"] for r in lista)
        sens = tp / max(ngt, 1)
        prec = tp / max(npr, 1)
        f1 = 2 * sens * prec / max(sens + prec, 1e-9)
        return dict(
            tp=tp, n_gt=ngt, n_pr=npr, fp=fp,
            sens=sens, sens_ic95=list(ar.wilson_ic95(tp, ngt)),
            prec=prec, prec_ic95=list(ar.wilson_ic95(tp, npr)),
            f1=f1, fp_por_img=fp / len(lista),
        )

    return dict(
        nome=nome,
        limiar=limiar,
        watershed=usar_watershed,
        nivel_imagem=dict(
            n_pos=n_pos, n_neg=n_neg,
            tp=img_tp, fn=img_fn, tn=img_tn, fp=img_fp,
            sensibilidade=sens_img, sens_ic95=list(ar.wilson_ic95(img_tp, n_pos)),
            especificidade=espec_img, espec_ic95=list(ar.wilson_ic95(img_tn, n_neg)),
            vpp=vpp_img, vpn=vpn_img, acuracia=acur_img, auroc=auroc_img,
            fp_por_img_negativos=float(np.mean(fp_negativos)) if fp_negativos else 0.0,
            fp_max_negativos=int(np.max(fp_negativos)) if fp_negativos else 0,
        ),
        nivel_dente_dilatado=resumir_dentes(dentes_dil),
        nivel_dente_estrito=resumir_dentes(dentes_est),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pos", type=int, default=50)
    ap.add_argument("--n-neg", type=int, default=50)
    ap.add_argument("--semente", type=int, default=42)
    args = ap.parse_args()

    amostra = carregar_amostra_dentex(args.n_pos, args.n_neg, args.semente)
    n_tot = len(amostra)
    n_dentes_tot = sum(len(x["periap"]) for x in amostra)
    print(f"DENTEX externo: {n_tot} panorâmicas ({args.n_pos} com lesão [{n_dentes_tot} dentes], {args.n_neg} sem lesão)", flush=True)

    cache_npz = c.RESULTADOS / "validacao" / f"dentex_probs_{args.n_pos}x{args.n_neg}_s{args.semente}.npz"
    if cache_npz.exists():
        print(f"Carregando probabilidades em cache: {cache_npz.name}", flush=True)
        Z = np.load(cache_npz)
        probs_v2 = [Z[f"v2_{x['info']['file_name']}"].astype(np.float32) for x in amostra]
        probs_ft = [Z[f"ft_{x['info']['file_name']}"].astype(np.float32) for x in amostra]
    else:
        onnx_v2 = c.RAIZ / "ML ODONTO" / "modelos" / "unet_lesoes_v2.onnx"
        onnx_ft = c.MODELOS / "unet_lesoes_v2_ft.onnx"
        exportar_onnx_se_preciso(c.MODELOS / "unet_lesoes_v2_ft.pt", onnx_ft)

        prever_v2, back_v2 = carregar_motor_inferencia(c.MODELOS / "unet_lesoes_v2.pt", onnx_v2)
        prever_ft, back_ft = carregar_motor_inferencia(c.MODELOS / "unet_lesoes_v2_ft.pt", onnx_ft)
        print(f"Motores: U-Net v2 ({back_v2}) | U-Net v2 FT ({back_ft})", flush=True)

        probs_v2, probs_ft = [], []
        salvar = {}
        t0 = time.time()
        for k, item in enumerate(amostra, 1):
            fn = item["info"]["file_name"]
            orig = c.ler_cinza(DENTEX_IMGS / fn)
            img14, _ = c.normalizar(orig, c.LARGURA)
            img20, _ = c.normalizar(orig, 2000)

            p2 = cv2.resize(prever_v2(img20), (img14.shape[1], img14.shape[0]), interpolation=cv2.INTER_AREA)
            pf = cv2.resize(prever_ft(img20), (img14.shape[1], img14.shape[0]), interpolation=cv2.INTER_AREA)
            probs_v2.append(p2)
            probs_ft.append(pf)
            salvar[f"v2_{fn}"] = p2.astype(np.float16)
            salvar[f"ft_{fn}"] = pf.astype(np.float16)
            if k % 5 == 0 or k == n_tot:
                elapsed = time.time() - t0
                print(f"  [{k:3d}/{n_tot}] {elapsed / k:.1f}s/img (decorrido {elapsed/60:.1f} min)", flush=True)
        np.savez_compressed(cache_npz, **salvar)

    gts_est, gts_dil = [], []
    for item, p in zip(amostra, probs_v2):
        e, d = mascaras_dentes_periap(item, p.shape, dilatacao_px=25)
        gts_est.append(e)
        gts_dil.append(d)

    configs = [
        ("U-Net v2 (atual, limiar 0,50)", probs_v2, 0.50, False),
        ("U-Net v2 + Watershed Fiji (limiar 0,50)", probs_v2, 0.50, True),
        ("U-Net v2 (alta precisão, limiar 0,85)", probs_v2, 0.85, False),
        ("U-Net v2 FT local (limiar 0,98 — ótimo LOPO)", probs_ft, 0.98, False),
        ("U-Net v2 FT local (limiar 0,50)", probs_ft, 0.50, False),
    ]

    resultados = []
    for nome, pr, thr, ws in configs:
        print(f"Avaliando: {nome}...", flush=True)
        resultados.append(avaliar_configuracao(nome, pr, amostra, gts_est, gts_dil, thr, ws))

    out_json = c.RESULTADOS / "validacao" / "validacao_externa_dentex.json"
    out_json.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")

    linhas = [
        "# Validação Externa Independente — DENTEX (50 com lesão + 50 sem lesão)",
        "",
        f"Conjunto externo totalmente fora do treino da U-Net v2 e da U-Net v2 FT: "
        f"**{n_tot} panorâmicas PNG** (**{args.n_pos} positivas** contendo **{n_dentes_tot} dentes com lesão periapical** "
        f"e **{args.n_neg} controles negativos** sem lesão periapical, contendo dentes normais, cáries e impactados).",
        "",
        "## 1. Desempenho por imagem (triagem de paciente: positivo vs controle negativo)",
        "",
        "| Modelo | Sensibilidade (IC 95%) | Especificidade (IC 95%) | VPP | VPN | Acurácia | AUROC | FP/img nos 50 controles negativos |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in resultados:
        ni = r["nivel_imagem"]
        linhas.append(
            f"| {r['nome']} | **{ni['sensibilidade']:.1%}** [{ni['sens_ic95'][0]:.1%}, {ni['sens_ic95'][1]:.1%}] "
            f"({ni['tp']}/{ni['n_pos']}) | **{ni['especificidade']:.1%}** [{ni['espec_ic95'][0]:.1%}, {ni['espec_ic95'][1]:.1%}] "
            f"({ni['tn']}/{ni['n_neg']}) | {ni['vpp']:.1%} | {ni['vpn']:.1%} | {ni['acuracia']:.1%} | "
            f"{ni['auroc']:.3f} | **{ni['fp_por_img_negativos']:.2f}** (máx {ni['fp_max_negativos']}) |"
        )

    linhas += [
        "",
        "## 2. Desempenho por dente/lesão (pareamento 1:1 Húngaro com anotações DENTEX)",
        "",
        "*Nota metodológica:* o DENTEX anota o polígono do **dente inteiro** com lesão periapical. "
        "Reportamos tanto a região do dente dilatada em +25 px (cobrindo o osso periapical ao redor do ápice) "
        "quanto a interseção estrita com o polígono original do dente.",
        "",
        "| Modelo | Sens. dente+ápice (IC 95%) | Precisão detecção | F1 | FP/img (100 imgs) | Sens. polígono estrito |",
        "|---|---|---|---|---|---|",
    ]
    for r in resultados:
        dd = r["nivel_dente_dilatado"]
        de = r["nivel_dente_estrito"]
        linhas.append(
            f"| {r['nome']} | {dd['sens']:.1%} [{dd['sens_ic95'][0]:.1%}, {dd['sens_ic95'][1]:.1%}] ({dd['tp']}/{dd['n_gt']}) | "
            f"{dd['prec']:.1%} ({dd['tp']}/{dd['n_pr']}) | **{dd['f1']:.3f}** | {dd['fp_por_img']:.2f} | "
            f"{de['sens']:.1%} ({de['tp']}/{de['n_gt']}) |"
        )

    out_md = c.RESULTADOS / "validacao_externa_dentex.md"
    md = "\n".join(linhas) + "\n"
    out_md.write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
