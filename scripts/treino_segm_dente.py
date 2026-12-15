"""Segmentador de dente a partir da caixa: dado o retângulo de um dente, contorna aquele dente.

Treinado com os polígonos de dentes do DENTEX (634 panorâmicas, 18.095 dentes contornados e
numerados por especialistas; CC BY-NC-SA 4.0). Na inferência a caixa vem do detector YOLO de
dentes (numerar_dentes.py), treinado nas caixas desses mesmos polígonos.

Recorte: caixa do dente ampliada em 12% na largura e 8% na altura, redimensionada para
96 x 192 px (largura x altura), depois de CLAHE (2,0; 8 x 8) na panorâmica inteira.
Para simular a imprecisão do detector, no treino a caixa é sorteada com escala de 0,9 a 1,15 e
deslocamento de até 8% em cada direção. Alvo: o polígono só daquele dente.
Rede: U-Net com codificador ResNet18 (ImageNet); perda BCE + Dice; AdamW 3e-4, cosseno;
treino em CPU. Validação: 50 panorâmicas do DENTEX fora do treino, com as caixas verdadeiras
(sem sorteio), Dice por dente.

Uso: python treino_segm_dente.py [--imagens-treino 360] [--passos 1500]
Saída: Modelos/dentes_yolo/segm_dente.pt e segm_dente.json
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import comum as c
import unet

DENTEX = c.RAIZ / "Externos" / "DENTEX"
SAIDA = c.MODELOS / "dentes_yolo"
LARG, ALT = 96, 192
MARGEM_X, MARGEM_Y = 0.12, 0.08


class UNetResNet18(unet.UNetResNet34):
    """Mesma U-Net de unet.py, com codificador ResNet18 (camadas de mesmos canais)."""

    def __init__(self, pre_treinada=False):
        super().__init__(False)
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pre_treinada else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.c1, self.c2, self.c3, self.c4 = r.layer1, r.layer2, r.layer3, r.layer4


def clahe(cinza):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cinza)


def janela(caixa, forma):
    """Caixa (x1, y1, x2, y2) → janela ampliada (x1, y1, x2, y2) inteira, dentro da imagem."""
    x1, y1, x2, y2 = caixa
    w, h = x2 - x1, y2 - y1
    return (int(round(x1 - MARGEM_X * w)), int(round(y1 - MARGEM_Y * h)),
            int(round(x2 + MARGEM_X * w)), int(round(y2 + MARGEM_Y * h)))


def recortar(img, jan):
    """Recorte da janela (com borda refletida se sair da imagem), redimensionado a LARG x ALT."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = jan
    pad = max(0, -x1, -y1, x2 - W, y2 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    return cv2.resize(img[y1:y2, x1:x2], (LARG, ALT), interpolation=cv2.INTER_AREA)


def preparar(json_d, ids, rng, sortear):
    imgs = {im["id"]: im for im in json_d["images"]}
    por_img = {}
    for a in json_d["annotations"]:
        por_img.setdefault(a["image_id"], []).append(a)
    X, Y = [], []
    for k, iid in enumerate(ids, 1):
        im = imgs[iid]
        cinza = c.ler_cinza(DENTEX / "enumeracao" / im["file_name"])
        if cinza is None:
            continue
        cinza = clahe(cinza)
        for a in por_img.get(iid, []):
            pts = np.array(a["segmentation"][0], np.float32).reshape(-1, 2)
            x, y, w, h = a["bbox"]
            if sortear:
                s = rng.uniform(0.9, 1.15, 2)
                cx = x + w / 2 + rng.uniform(-0.08, 0.08) * w
                cy = y + h / 2 + rng.uniform(-0.08, 0.08) * h
                w, h = w * s[0], h * s[1]
                x, y = cx - w / 2, cy - h / 2
            jan = janela((x, y, x + w, y + h), cinza.shape)
            m = np.zeros(cinza.shape, np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
            X.append(recortar(cinza, jan))
            Y.append(recortar(m, jan) > 127)
        if k % 50 == 0:
            print(f"  {k}/{len(ids)} imagens, {len(X)} dentes", flush=True)
    return np.stack(X), np.stack(Y)


def dice_perda(logit, alvo):
    p = torch.sigmoid(logit)
    inter = (p * alvo).sum((2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((2, 3)) + alvo.sum((2, 3)) + 1)).mean()


@torch.no_grad()
def avaliar(modelo, X, Y, lote=48):
    modelo.eval()
    dices = []
    for i in range(0, len(X), lote):
        x = torch.from_numpy(X[i:i + lote]).float()[:, None] / 255
        p = (torch.sigmoid(modelo(x))[:, 0] > 0.5).numpy()
        y = Y[i:i + lote]
        inter = (p & y).sum((1, 2))
        dices.append(2 * inter / np.maximum(p.sum((1, 2)) + y.sum((1, 2)), 1))
    modelo.train()
    return float(np.concatenate(dices).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagens-treino", type=int, default=360)
    ap.add_argument("--imagens-val", type=int, default=50)
    ap.add_argument("--passos", type=int, default=1500)
    ap.add_argument("--lote", type=int, default=12)
    ap.add_argument("--semente", type=int, default=42)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.semente)
    rng = np.random.default_rng(args.semente)

    d = json.load(open(DENTEX / "train_quadrant_enumeration.json", encoding="utf-8"))
    ids = sorted(im["id"] for im in d["images"])
    rng.shuffle(ids)
    ids_val, ids_tr = ids[:args.imagens_val], ids[args.imagens_val:args.imagens_val + args.imagens_treino]
    t0 = time.time()
    print("preparando validação", flush=True)
    Xv, Yv = preparar(d, ids_val, rng, sortear=False)
    print("preparando treino", flush=True)
    Xt, Yt = preparar(d, ids_tr, rng, sortear=True)
    print(f"treino {len(Xt)} dentes ({len(ids_tr)} imagens), validação {len(Xv)} ({len(ids_val)}) "
          f"em {time.time() - t0:.0f}s", flush=True)

    modelo = UNetResNet18(pre_treinada=True)
    opt = torch.optim.AdamW(modelo.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=args.passos, pct_start=0.07)
    melhor, hist, t = -1.0, [], time.time()
    for it in range(1, args.passos + 1):
        idx = rng.integers(0, len(Xt), args.lote)
        x = Xt[idx].astype(np.float32) / 255
        y = Yt[idx].astype(np.float32)
        vira = rng.random(args.lote) < 0.5
        x[vira], y[vira] = x[vira][:, :, ::-1], y[vira][:, :, ::-1]
        gama = rng.uniform(0.75, 1.35, (args.lote, 1, 1))
        x = np.clip(x ** gama * rng.uniform(0.85, 1.15, (args.lote, 1, 1)), 0, 1).astype(np.float32)
        xt = torch.from_numpy(np.ascontiguousarray(x))[:, None]
        yt = torch.from_numpy(np.ascontiguousarray(y))[:, None]
        logit = modelo(xt)
        perda = F.binary_cross_entropy_with_logits(logit, yt) + dice_perda(logit, yt)
        opt.zero_grad()
        perda.backward()
        opt.step()
        sched.step()
        if it % 50 == 0:
            print(f"it {it}/{args.passos} perda {perda.item():.3f} ({(time.time() - t) / it:.2f}s/it)", flush=True)
        if it % 300 == 0 or it == args.passos:
            dv = avaliar(modelo, Xv, Yv)
            hist.append(dict(iteracao=it, dice_val=dv))
            print(f"== validação it {it}: Dice por dente {dv:.3f}", flush=True)
            if dv > melhor:
                melhor = dv
                meta = dict(iteracao=it, dice_validacao=dv, largura=LARG, altura=ALT, margem_x=MARGEM_X,
                            margem_y=MARGEM_Y, arquitetura="UNetResNet18", n_treino=len(Xt),
                            n_val=len(Xv), imagens_treino=len(ids_tr), imagens_val=len(ids_val))
                torch.save({"modelo": modelo.state_dict(), "meta": meta}, SAIDA / "segm_dente.pt")
    json.dump(dict(melhor=melhor, historico=hist, ids_val=[int(i) for i in ids_val]),
              open(SAIDA / "segm_dente.json", "w", encoding="utf-8"), indent=2)
    print(f"Fim. Melhor Dice {melhor:.3f}", flush=True)


if __name__ == "__main__":
    main()
