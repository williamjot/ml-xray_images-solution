"""Treina a U-Net v3 (Hanói + controles negativos reais do DENTEX, feito para Google Colab GPU).

Principais evoluções em relação à v2 (baseadas na auditoria de performance):
  1. Controles negativos reais (589 panorâmicas do DENTEX sem lesão periapical):
     ensina a rede que forame mentual, seio maxilar, canal mandibular e cáries NÃO são
     lesões periapicais (reduz FPs anatômicos de alta confiança).
  2. Oversampling de lesões pequenas: pondera a escolha de lesões pelo inverso da raiz
     da área para reforçar o sinal nas lesões pequenas/maxilares.
  3. Perda BCE (com leve label smoothing para calibração) + Focal-Tversky (alpha=0.35,
     beta=0.65, gamma=0.75) para focar exemplos difíceis sem saturar excessivamente os logits.
  4. Validação dupla a cada checkpoint: Dice em Hanói (positivas) + Especificidade e
     FP/imagem nos controles negativos do DENTEX.
  5. Arquitetura 100% compatível com UNetResNet34 (unet.py) e com o motor C++/ONNX do app.

Uso:
    python treino_unet_v3.py --saida PASTA [--iteracoes 14000] [--lote 8] [--largura 2000]
                             [--p-negativo 0.20] [--continuar]
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from torch.utils.data import DataLoader, Dataset

import comum as c
from unet import UNetResNet34, prever

RECORTE = (512, 768)
IGNORAR = 2
DENTEX = c.RAIZ / "Externos" / "DENTEX"

FT_ALPHA = 0.35   # peso FP
FT_BETA = 0.65    # peso FN
FT_GAMMA = 0.75   # foco em exemplos difíceis (< 1 acentua erro alto)
LABEL_SMOOTH = 0.02


def nomes_negativos_dentex(pasta_dentex=DENTEX):
    """Lista nomes de arquivos PNG do DENTEX disease que NÃO possuem lesão periapical."""
    js = Path(pasta_dentex) / "train_quadrant_enumeration_disease.json"
    img_dir = Path(pasta_dentex) / "imagens"
    if not js.exists() or not img_dir.exists():
        return []
    d = json.loads(js.read_text(encoding="utf-8"))
    cats = d.get("categories_3", [])
    periap_ids = {cat["id"] for cat in cats if "periap" in cat["name"].lower()}
    com_lesao = {a["image_id"] for a in d["annotations"] if a.get("category_id_3") in periap_ids}
    negs = []
    for im in d["images"]:
        if im["id"] not in com_lesao and (img_dir / im["file_name"]).exists():
            negs.append(im["file_name"])
    return sorted(negs)


def preparar_um_hanoi(nome, pasta, largura):
    destino = pasta / f"{nome}_img.png"
    meta_p = pasta / f"{nome}_meta.json"
    if destino.exists() and meta_p.exists():
        return
    img, m, inc = c.imagem_hanoi(nome, largura)
    rot = np.zeros(img.shape, np.uint8)
    rot[inc] = IGNORAR
    rot[m] = 1
    c.salvar_imagem(pasta / f"{nome}_rot.png", rot)
    c.salvar_imagem(destino, img)
    # Salva centróides e áreas das lesões para oversampling de lesões pequenas
    n, _, st, cent = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    lesoes = [
        dict(x=float(cent[k][0]), y=float(cent[k][1]), area=int(st[k, cv2.CC_STAT_AREA]))
        for k in range(1, n)
    ]
    meta_p.write_text(json.dumps(lesoes), encoding="utf-8")


def preparar_um_negativo(fname, pasta_dentex, pasta_out, largura):
    stem = Path(fname).stem
    destino = pasta_out / f"neg_{stem}_img.png"
    if destino.exists():
        return
    img, _ = c.normalizar(c.ler_cinza(Path(pasta_dentex) / "imagens" / fname), largura)
    c.salvar_imagem(destino, img)


def preparar_tudo(nomes_pos, nomes_neg, pasta_pos, pasta_neg, pasta_dentex, workers, largura):
    pasta_pos.mkdir(parents=True, exist_ok=True)
    t = time.time()
    Parallel(n_jobs=workers)(delayed(preparar_um_hanoi)(nm, pasta_pos, largura) for nm in nomes_pos)
    if nomes_neg:
        pasta_neg.mkdir(parents=True, exist_ok=True)
        Parallel(n_jobs=workers)(
            delayed(preparar_um_negativo)(fn, pasta_dentex, pasta_neg, largura) for fn in nomes_neg
        )
    print(
        f"Pré-processamento: {len(nomes_pos)} Hanói + {len(nomes_neg)} DENTEX negativos em {time.time() - t:.0f}s",
        flush=True,
    )


def _pad_minimo(img, rot, ch, cw):
    if img.shape[0] < ch or img.shape[1] < cw:
        py, px = max(0, ch - img.shape[0]), max(0, cw - img.shape[1])
        img = np.pad(img, ((0, py), (0, px)), mode="reflect")
        rot = np.pad(rot, ((0, py), (0, px)), constant_values=IGNORAR)
    return img, rot


def _aumentar(img, rot, rng):
    ch, cw = img.shape
    if rng.random() < 0.5:
        img, rot = img[:, ::-1], rot[:, ::-1]
    if rng.random() < 0.5:
        ang = float(rng.uniform(-8.0, 8.0))
        esc = float(rng.uniform(0.9, 1.1))
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), ang, esc)
        img = cv2.warpAffine(img, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        rot = cv2.warpAffine(rot, M, (cw, ch), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORAR)
    img = np.clip(
        img ** rng.uniform(0.7, 1.4) * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08), 0, 1
    ).astype(np.float32)
    return img, rot


class RecortesV3(Dataset):
    """Recortes multi-fonte: positivos (oversampling de lesões pequenas) + controles negativos DENTEX."""

    def __init__(self, nomes_pos, pasta_pos, nomes_neg, pasta_neg, n_amostras,
                 p_negativo=0.20, p_lesao=0.55, semente=0):
        self.nomes_pos = list(nomes_pos)
        self.pasta_pos = Path(pasta_pos)
        self.nomes_neg = list(nomes_neg)
        self.pasta_neg = Path(pasta_neg)
        self.n = n_amostras
        self.p_negativo = p_negativo if len(self.nomes_neg) > 0 else 0.0
        self.p_lesao = p_lesao
        self.semente = semente

        # Carrega metadados das lesões para ponderação por inverso da raiz da área
        self.metas = {}
        for nm in self.nomes_pos:
            mp = self.pasta_pos / f"{nm}_meta.json"
            if mp.exists():
                self.metas[nm] = json.loads(mp.read_text(encoding="utf-8"))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.semente * 1_000_003 + i)
        ch, cw = RECORTE

        if self.p_negativo > 0 and rng.random() < self.p_negativo:
            fn = self.nomes_neg[rng.integers(len(self.nomes_neg))]
            img = c.ler_cinza(self.pasta_neg / f"neg_{Path(fn).stem}_img.png")
            rot = np.zeros(img.shape, np.uint8)
            img, rot = _pad_minimo(img, rot, ch, cw)
            h, w = img.shape
            # 70% na faixa dentária/mandibular (onde ficam forame mentual, seio maxilar e cáries)
            if rng.random() < 0.7:
                cy = rng.integers(int(0.20 * h), max(int(0.85 * h), int(0.20 * h) + 1))
                cx = rng.integers(int(0.15 * w), max(int(0.85 * w), int(0.15 * w) + 1))
                y0 = int(np.clip(cy - ch // 2, 0, h - ch))
                x0 = int(np.clip(cx - cw // 2, 0, w - cw))
            else:
                y0 = int(rng.integers(0, h - ch + 1))
                x0 = int(rng.integers(0, w - cw + 1))
        else:
            nm = self.nomes_pos[rng.integers(len(self.nomes_pos))]
            img = c.ler_cinza(self.pasta_pos / f"{nm}_img.png")
            rot = c.ler_cinza(self.pasta_pos / f"{nm}_rot.png")
            img, rot = _pad_minimo(img, rot, ch, cw)
            h, w = img.shape
            lesoes = self.metas.get(nm, [])
            if lesoes and rng.random() < self.p_lesao:
                pesos = np.array([1.0 / max(math.sqrt(l["area"]), 5.0) for l in lesoes], dtype=np.float64)
                pesos /= pesos.sum()
                les = lesoes[int(rng.choice(len(lesoes), p=pesos))]
                y0 = int(np.clip(round(les["y"]) - rng.integers(ch // 4, 3 * ch // 4), 0, h - ch))
                x0 = int(np.clip(round(les["x"]) - rng.integers(cw // 4, 3 * cw // 4), 0, w - cw))
            else:
                y0 = int(rng.integers(0, h - ch + 1))
                x0 = int(rng.integers(0, w - cw + 1))

        img = img[y0:y0 + ch, x0:x0 + cw].astype(np.float32) / 255.0
        rot = rot[y0:y0 + ch, x0:x0 + cw]
        img, rot = _aumentar(img, rot, rng)
        return torch.from_numpy(img.copy())[None], torch.from_numpy(rot.copy()).long()


def perda_v3(logits, rot, label_smooth=LABEL_SMOOTH):
    """BCE suavizada + Focal-Tversky, apenas nos pixels fora da zona IGNORAR."""
    logits = logits[:, 0]
    valido = (rot != IGNORAR).float()
    alvo = (rot == 1).float()
    alvo_bce = alvo * (1.0 - label_smooth) + 0.5 * label_smooth
    bce = (F.binary_cross_entropy_with_logits(logits, alvo_bce, reduction="none") * valido).sum() / valido.sum().clamp_min(1.0)

    p = torch.sigmoid(logits) * valido
    vp = (p * alvo).sum()
    fp = (p * (1.0 - alvo)).sum()
    fn = ((1.0 - p) * alvo).sum()
    tversky = (vp + 1.0) / (vp + FT_ALPHA * fp + FT_BETA * fn + 1.0)
    focal_tversky = (1.0 - tversky).clamp_min(1e-6).pow(FT_GAMMA)
    return bce + focal_tversky


def validar_v3(modelo, val_pos, pasta_pos, val_neg, pasta_neg):
    """Mede Dice nas positivas (Hanói) + Especificidade e FP/img nos controles negativos (DENTEX)."""
    modelo.eval()
    inter = soma = 0
    for nm in val_pos:
        img = c.ler_cinza(Path(pasta_pos) / f"{nm}_img.png")
        rot = c.ler_cinza(Path(pasta_pos) / f"{nm}_rot.png")
        pred = prever(modelo, img, espelhar=False) >= 0.5
        valido = rot != IGNORAR
        inter += int((pred & (rot == 1)).sum())
        soma += int((pred & valido).sum() + (rot == 1).sum())
    dice_pos = 2.0 * inter / max(soma, 1)

    espec_neg = 1.0
    fp_img_neg = 0.0
    if val_neg:
        tn = fp_tot = 0
        for fn in val_neg:
            img = c.ler_cinza(Path(pasta_neg) / f"neg_{Path(fn).stem}_img.png")
            prob = prever(modelo, img, espelhar=False)
            mk = (prob >= 0.5).astype(np.uint8)
            n_comp, _, st, _ = cv2.connectedComponentsWithStats(mk)
            # Conta componentes com área mínima equivalente (>= 30 px em 2000w)
            n_fp = sum(1 for k in range(1, n_comp) if st[k, cv2.CC_STAT_AREA] >= 30)
            if n_fp == 0:
                tn += 1
            fp_tot += n_fp
        espec_neg = tn / len(val_neg)
        fp_img_neg = fp_tot / len(val_neg)

    modelo.train()
    escore = dice_pos * (0.5 + 0.5 * espec_neg) if val_neg else dice_pos
    return dict(dice=float(dice_pos), especificidade_neg=float(espec_neg),
                fp_img_neg=float(fp_img_neg), escore=float(escore))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--iteracoes", type=int, default=14000)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--validar-cada", type=int, default=1000)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-val-neg", type=int, default=100)
    ap.add_argument("--p-negativo", type=float, default=0.20)
    ap.add_argument("--largura", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limite-imagens", type=int, default=0, help="só para testes rápidos")
    ap.add_argument("--continuar", action="store_true")
    ap.add_argument("--iniciar-de", default="", help="opcional: pesos iniciais (ex.: unet_lesoes_v2.pt)")
    ap.add_argument("--sem-pre-treino", action="store_true")
    args = ap.parse_args()

    disp = "cuda" if torch.cuda.is_available() else "cpu"
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    nomes_pos = c.nomes_hanoi()
    np.random.default_rng(0).shuffle(nomes_pos)
    nomes_neg = nomes_negativos_dentex()
    np.random.default_rng(0).shuffle(nomes_neg)

    if args.limite_imagens:
        nomes_pos = nomes_pos[:args.limite_imagens]
        nomes_neg = nomes_neg[:args.limite_imagens]

    n_val = min(args.n_val, max(1, len(nomes_pos) // 5))
    val_pos, tr_pos = nomes_pos[:n_val], nomes_pos[n_val:]

    n_val_neg = min(args.n_val_neg, len(nomes_neg) // 5) if nomes_neg else 0
    val_neg, tr_neg = nomes_neg[:n_val_neg], nomes_neg[n_val_neg:]

    pasta_pos = c.HANOI / f"preparadas_v3_{args.largura}"
    pasta_neg = DENTEX / f"preparadas_neg_v3_{args.largura}"
    preparar_tudo(nomes_pos, nomes_neg, pasta_pos, pasta_neg, DENTEX, max(args.workers, 1), args.largura)
    print(
        f"Treino: {len(tr_pos)} Hanói + {len(tr_neg)} DENTEX neg | "
        f"Validação: {len(val_pos)} pos + {len(val_neg)} neg | disp: {disp}",
        flush=True,
    )

    modelo = UNetResNet34(pre_treinada=not args.sem_pre_treino).to(disp)
    if args.iniciar_de and Path(args.iniciar_de).exists() and not args.continuar:
        ck0 = torch.load(args.iniciar_de, map_location=disp, weights_only=False)
        modelo.load_state_dict(ck0["modelo"])
        print(f"Pesos iniciais carregados de {args.iniciar_de}", flush=True)

    opt = torch.optim.AdamW(modelo.parameters(), lr=3e-4, weight_decay=1e-4)
    agenda = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / 300.0) * 0.5 * (1.0 + math.cos(math.pi * it / args.iteracoes))
    )
    escalador = torch.amp.GradScaler(enabled=disp == "cuda")
    inicio, melhor = 0, -1.0
    ck_path = saida / "checkpoint_v3.pt"
    if args.continuar and ck_path.exists():
        ck = torch.load(ck_path, map_location=disp, weights_only=False)
        modelo.load_state_dict(ck["modelo"])
        opt.load_state_dict(ck["opt"])
        agenda.load_state_dict(ck["agenda"])
        if "escalador" in ck:
            escalador.load_state_dict(ck["escalador"])
        inicio, melhor = ck["iteracao"], ck["melhor"]
        print(f"Retomando da iteração {inicio} (melhor escore {melhor:.3f})", flush=True)

    restantes = max(0, args.iteracoes - inicio)
    ds = RecortesV3(tr_pos, pasta_pos, tr_neg, pasta_neg, restantes * args.lote,
                    p_negativo=args.p_negativo, semente=inicio)
    dados = DataLoader(ds, batch_size=args.lote, num_workers=args.workers, pin_memory=disp == "cuda")

    modelo.train()
    t, acum = time.time(), 0.0
    for it, (x, y) in enumerate(dados, start=inicio + 1):
        x, y = x.to(disp, non_blocking=True), y.to(disp, non_blocking=True)
        with torch.autocast(device_type=disp, dtype=torch.float16, enabled=disp == "cuda"):
            logits = modelo(x)
        l = perda_v3(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        escala_antes = escalador.get_scale()
        escalador.scale(l).backward()
        escalador.step(opt)
        escalador.update()
        if escalador.get_scale() >= escala_antes:
            agenda.step()
        acum += l.item()
        if it % 50 == 0:
            print(f"it {it}/{args.iteracoes} perda {acum / 50:.3f} ({(time.time() - t) / 50:.2f}s/it)", flush=True)
            t, acum = time.time(), 0.0
        if it % args.validar_cada == 0 or it == args.iteracoes:
            v = validar_v3(modelo, val_pos, pasta_pos, val_neg, pasta_neg)
            meta = dict(
                versao="v3",
                iteracao=it,
                dice_validacao=v["dice"],
                especificidade_neg=v["especificidade_neg"],
                fp_img_neg=v["fp_img_neg"],
                escore_validacao=v["escore"],
                versao_atributos=c.VERSAO_ATRIBUTOS,
                largura=args.largura,
                perda="focal_tversky",
                p_negativo=args.p_negativo,
                n_treino_pos=len(tr_pos),
                n_treino_neg=len(tr_neg),
            )
            if v["escore"] > melhor:
                melhor = v["escore"]
                torch.save({"modelo": modelo.state_dict(), "meta": meta}, saida / "unet_lesoes_v3.pt")
            torch.save(
                {"modelo": modelo.state_dict(), "opt": opt.state_dict(), "agenda": agenda.state_dict(),
                 "escalador": escalador.state_dict(), "iteracao": it, "melhor": melhor},
                ck_path,
            )
            print(
                f"== validação it {it}: Dice {v['dice']:.3f} | Espec. neg {v['especificidade_neg']:.1%} "
                f"({v['fp_img_neg']:.2f} FP/img) | Escore {v['escore']:.3f} (melhor {melhor:.3f})",
                flush=True,
            )
    print(f"Fim. Melhor modelo em {saida / 'unet_lesoes_v3.pt'}")


if __name__ == "__main__":
    main()
