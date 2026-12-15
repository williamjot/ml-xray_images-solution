"""Testes automatizados dos scripts de treinamento e notebooks do Colab.

Roda sem dados de pacientes (pode ir para CI) e, quando as 20 panorâmicas locais
existem, também valida que nenhuma lesão real some na erosão do ajuste fino.

Uso:
    pytest scripts/test_treino.py
    python scripts/test_treino.py
"""
import json
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

SCRIPTS = Path(__file__).resolve().parent
RAIZ = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import ajuste_fino_unet
import avaliacao_rigorosa as ar
import comum as c
import dentes as dn
import deteccao as dt
import duas_etapas as de
import treinar
import treino_dentes
import treino_duas_etapas
import treino_unet
import treino_unet_v3
import unet


def test_sintaxe_todos_scripts():
    arquivos = sorted(SCRIPTS.glob("*.py"))
    assert len(arquivos) > 0
    for arq in arquivos:
        py_compile.compile(str(arq), doraise=True)


def test_notebooks_colab_sincronizados():
    nbs = sorted((RAIZ / "colab").glob("*.ipynb"))
    assert len(nbs) == 5
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            src = "".join(cell.get("source", []))
            if src.startswith("%%writefile /content/scripts/"):
                first, rest = src.split("\n", 1)
                fname = first.split("/")[-1].strip()
                actual = (SCRIPTS / fname).read_text(encoding="utf-8")
                assert rest.strip() == actual.strip(), (
                    f"{nb_path.name} está dessincronizado com scripts/{fname}"
                )


def test_salvar_e_ler_com_acento_no_caminho():
    with tempfile.TemporaryDirectory(prefix="lesões_teste_") as td:
        p = Path(td) / "panorâmica_01.png"
        img = np.arange(64, dtype=np.uint8).reshape(8, 8)
        c.salvar_imagem(p, img)
        lida = c.ler_cinza(p)
        assert np.array_equal(lida, img)


def test_perda_unet_todos_pixels_ignorados_sem_nan():
    logits = torch.zeros((2, 1, 32, 32), dtype=torch.float32)
    rot = torch.full((2, 32, 32), treino_unet.IGNORAR, dtype=torch.long)
    for tipo in ("dice", "tversky"):
        l = treino_unet.perda(logits, rot, tipo)
        assert torch.isfinite(l), f"perda({tipo}) gerou {l.item()}"


def test_treino_unet_recortes_e_forward_cpu():
    with tempfile.TemporaryDirectory(prefix="lesões_rec_") as td:
        p = Path(td)
        img = np.random.default_rng(0).integers(0, 255, (600, 900), dtype=np.uint8)
        rot = np.zeros((600, 900), dtype=np.uint8)
        rot[200:250, 300:360] = 1
        rot[190:260, 290:370] = np.where(rot[190:260, 290:370] == 1, 1, treino_unet.IGNORAR)
        c.salvar_imagem(p / "a_img.png", img)
        c.salvar_imagem(p / "a_rot.png", rot)
        ds = treino_unet.Recortes(["a"], p, n_amostras=4, semente=0)
        x, y = ds[0]
        assert x.dtype == torch.float32
        assert x.shape == (1, *treino_unet.RECORTE)
        assert y.shape == treino_unet.RECORTE
        m = unet.UNetResNet34(pre_treinada=False)
        out = m(x[None])
        l = treino_unet.perda(out, y[None], "tversky")
        assert torch.isfinite(l)


def test_ajuste_fino_preserva_lesao_pequena():
    m = np.zeros((100, 100), dtype=bool)
    cv2.circle(m.view(np.uint8), (50, 50), 4, 1, -1)  # diâmetro 9 px
    rot = ajuste_fino_unet.rotulo(m, borda_px=4)
    assert (rot == 1).sum() > 0, "lesão pequena sumiu após rotulo()"
    # Também testa se existe o conjunto local das 20 panorâmicas
    if (c.NOSSAS / "imagens").exists() and list((c.NOSSAS / "imagens").glob("*.png")):
        for nm, img, mask in c.nossas_imagens():
            n, comp = cv2.connectedComponents(mask.astype(np.uint8))
            rot14 = ajuste_fino_unet.rotulo(mask, ajuste_fino_unet.BORDA)
            for k in range(1, n):
                assert (rot14[comp == k] == 1).any(), f"lesão {k} da img {nm} sumiu em 1400 px"
            img20, _ = c.normalizar(c.ler_cinza(c.NOSSAS / "imagens" / f"{nm}.png"), 2000)
            m20 = c.redimensionar_mascara(c.ler_cinza(c.NOSSAS / "mascaras" / f"{nm}.png"), img20.shape)
            rot20 = ajuste_fino_unet.rotulo(m20, round(ajuste_fino_unet.BORDA * 2000 / c.LARGURA))
            n20, comp20 = cv2.connectedComponents(m20.astype(np.uint8))
            for k in range(1, n20):
                assert (rot20[comp20 == k] == 1).any(), f"lesão {k} da img {nm} sumiu em 2000 px"


def test_treino_dentes_auc_com_empates():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert abs(treino_dentes.auc(y, p) - 0.5) < 1e-9
    rng = np.random.default_rng(42)
    y2 = rng.integers(0, 2, size=50)
    p2 = rng.choice([0.1, 0.5, 0.9], size=50)
    assert abs(treino_dentes.auc(y2, p2) - roc_auc_score(y2, p2)) < 1e-9


def test_treino_dentes_recortes_sem_positivos():
    td = Path(tempfile.mkdtemp())
    try:
        imgs = np.random.default_rng(0).integers(
            0, 255, (4, treino_dentes.TOTAL, treino_dentes.TOTAL), dtype=np.uint8
        )
        np.save(td / "img_00000.npy", imgs)
        np.save(td / "rot_00000.npy", np.zeros(4, dtype=np.uint8))
        np.save(td / "diam_00000.npy", np.zeros(4, dtype=np.float32))
        partes = [dict(parte="00000", fonte=["hanoi"] * 4, nomes=["n1"] * 4)]
        ds = treino_dentes.Recortes(td, partes, {"n1"}, n=6)
        for i in range(6):
            x, y = ds[i]
            assert x.dtype == torch.float32
            assert float(y.item()) == 0.0
        del ds
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_treino_duas_etapas_padding_imagem_baixa():
    img = np.zeros((400, 600), dtype=np.uint8)
    pts = np.array([[200.0, 200.0]], dtype=np.float32)
    ds = treino_duas_etapas.RecortesApices([(img, pts)], n=2, semente=0, tam=(512, 768))
    x, alvo = ds[0]
    assert x.shape == (1, 512, 768) and alvo.shape == (1, 512, 768)
    assert x.dtype == torch.float32


def test_unet_prever_forma_arbitraria_e_froc():
    m = unet.UNetResNet34(pre_treinada=False).eval()
    img = np.random.default_rng(0).integers(0, 255, (101, 137), dtype=np.uint8)
    p = unet.prever(m, img, espelhar=True)
    assert p.shape == (101, 137) and p.dtype == np.float32
    assert np.all((p >= 0) & (p <= 1))

    prob = np.zeros((200, 300), dtype=np.float32)
    cv2.circle(prob, (100, 100), 15, 0.9, -1)
    verdade = np.zeros((200, 300), dtype=bool)
    cv2.circle(verdade.view(np.uint8), (100, 100), 15, 1, -1)
    dets = dt.detectar(prob, dt.RAIO_REGIAO_UNET)
    assert len(dets) == 1
    melhor, _, _ = dt.resumo_froc(dt.froc([dets], [verdade]))
    assert melhor["sensibilidade"] == 1.0 and melhor["precisao"] == 1.0


def test_rf_pipeline_sintetico():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (120, 160), dtype=np.uint8)
    F = c.atributos(img)
    m = np.zeros((120, 160), dtype=bool)
    m[40:60, 60:80] = True
    X, y = c.amostrar(F, m, np.zeros_like(m), 100, 200, rng)
    clf = treinar.treinar(X, y)
    p = c.prever_probabilidade(clf, img, lote=5000)
    assert p.shape == img.shape and p.dtype == np.float32


def test_avaliacao_1para1_sem_inflacao_m_para_n():
    # 1 previsão grande cobrindo 2 GTs adjacentes: deve contar apenas 1 TP (não 2)
    gt = np.zeros((100, 100), dtype=bool)
    gt[20:40, 20:40] = True
    gt[20:40, 44:64] = True
    pred_um = np.zeros((100, 100), dtype=bool)
    pred_um[20:40, 20:64] = True
    r_leg = c.avaliar(pred_um, gt)
    r_11 = ar.avaliar_1para1(pred_um, gt, criterio="iou", limiar_sobre=0.20)
    assert r_leg["lesoes_achadas"] == 2
    assert r_11["lesoes_achadas"] == 1 and r_11["previstas_corretas"] == 1

    # 2 previsões dentro da mesma GT: deve gerar 1 TP + 1 FP (não 2 TPs)
    gt2 = np.zeros((100, 100), dtype=bool)
    gt2[20:60, 20:60] = True
    pred_dois = np.zeros((100, 100), dtype=bool)
    pred_dois[22:36, 22:36] = True
    pred_dois[42:56, 42:56] = True
    r2_11 = ar.avaliar_1para1(pred_dois, gt2, criterio="pred_cov", limiar_sobre=0.20)
    assert r2_11["lesoes_achadas"] == 1 and r2_11["previstas"] == 2 and r2_11["previstas_corretas"] == 1


def test_grade_estendida_lopo_bootstrap_e_calibracao():
    assert float(dt.LIMIARES_ESTENDIDOS[-1]) == 0.995
    assert len(dt.LIMIARES_ESTENDIDOS) > len(dt.LIMIARES_PADRAO)

    # 4 pacientes sintéticos com 1 lesão cada
    verdades, dets = [], []
    for k in range(4):
        gt = np.zeros((100, 100), dtype=bool)
        gt[30:50, 30:50] = True
        prob = np.zeros((100, 100), dtype=np.float32)
        prob[30:50, 30:50] = 0.98
        if k == 0:
            prob[75:85, 75:85] = 0.25  # FP de baixa confiança
        verdades.append(gt)
        dets.append(dt.detectar(prob, dt.RAIO_REGIAO_UNET))

    linhas_lopo, lims = ar.avaliar_lopo_limiar(dets, verdades, dt.LIMIARES_ESTENDIDOS, ar.criar_avaliador("iou_020"))
    assert len(linhas_lopo) == 4 and len(lims) == 4
    ponto, ics = ar.bootstrap_cluster_pacientes(linhas_lopo, n_boot=200, semente=0)
    assert 0.0 <= ics["sensibilidade"][0] <= ponto["sensibilidade"] <= ics["sensibilidade"][1] <= 1.0

    # Calibração e temperature scaling sintéticos
    pac = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    p = np.array([0.99, 0.95, 0.99, 0.90, 0.98, 0.20, 0.99, 0.10])
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    cal = ar.temperature_scaling_lopo(pac, p, y)
    assert np.isfinite(cal["antes"]["ece"]) and np.isfinite(cal["depois_lopo"]["ece"])
    assert cal["depois_lopo"]["nll"] <= cal["antes"]["nll"] + 0.5


def test_treino_unet_v3_perda_recortes_e_validacao():
    # Perda v3 deve ser finita em lote só de ignorados e em lote 100% negativo
    logits = torch.zeros((2, 1, 32, 32), dtype=torch.float32)
    l_ign = treino_unet_v3.perda_v3(logits, torch.full((2, 32, 32), treino_unet_v3.IGNORAR, dtype=torch.long))
    l_neg = treino_unet_v3.perda_v3(logits, torch.zeros((2, 32, 32), dtype=torch.long))
    assert torch.isfinite(l_ign) and torch.isfinite(l_neg)

    # RecortesV3 com 1 imagem positiva + 1 controle negativo + validação dupla
    with tempfile.TemporaryDirectory(prefix="lesões_v3_") as td:
        p = Path(td)
        p_pos, p_neg = p / "pos", p / "neg"
        p_pos.mkdir(); p_neg.mkdir()
        rng = np.random.default_rng(0)
        img_pos = rng.integers(0, 255, (600, 900), dtype=np.uint8)
        rot_pos = np.zeros((600, 900), dtype=np.uint8)
        rot_pos[200:230, 300:330] = 1
        c.salvar_imagem(p_pos / "h1_img.png", img_pos)
        c.salvar_imagem(p_pos / "h1_rot.png", rot_pos)
        (p_pos / "h1_meta.json").write_text(json.dumps([dict(x=315.0, y=215.0, area=900)]), encoding="utf-8")

        img_neg = rng.integers(0, 255, (600, 900), dtype=np.uint8)
        c.salvar_imagem(p_neg / "neg_n1_img.png", img_neg)

        ds = treino_unet_v3.RecortesV3(["h1"], p_pos, ["n1.png"], p_neg, n_amostras=6, p_negativo=0.5, semente=0)
        x, y = ds[0]
        assert x.shape == (1, *treino_unet_v3.RECORTE) and y.shape == treino_unet_v3.RECORTE

        m = unet.UNetResNet34(pre_treinada=False)
        out = m(x[None])
        assert torch.isfinite(treino_unet_v3.perda_v3(out, y[None]))

        v = treino_unet_v3.validar_v3(m, ["h1"], p_pos, ["n1.png"], p_neg)
        assert 0.0 <= v["dice"] <= 1.0 and 0.0 <= v["especificidade_neg"] <= 1.0


if __name__ == "__main__":
    testes = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in testes:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"\nTodos os {len(testes)} testes passaram.")
