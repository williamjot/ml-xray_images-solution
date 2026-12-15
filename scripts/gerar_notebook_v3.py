"""Gera colab/Treino_UNet_v3_Lesoes.ipynb embutindo comum.py, unet.py e treino_unet_v3.py.

Rode de novo sempre que um desses arquivos mudar, para o Colab usar o mesmo código:
    python scripts/gerar_notebook_v3.py
"""
import json
from pathlib import Path

AQUI = Path(__file__).resolve().parent
DESTINO = AQUI.parent / "colab" / "Treino_UNet_v3_Lesoes.ipynb"
PASTA_DRIVE = "ML_Odonto_UNet_v3"
URL_ORIGINAIS = "https://data.mendeley.com/public-files/datasets/kx52tk2ddj/files/0d016bd4-d5ac-4363-ac35-c74d87ba4022/file_downloaded"
URL_ANOTACOES = "https://data.mendeley.com/public-files/datasets/kx52tk2ddj/files/fa6e54cc-4094-4165-9987-3a8589213696/file_downloaded"
URL_DENTEX = "https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX/training_data.zip"


def md(texto):
    return {"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n").splitlines(keepends=True)}


def code(texto):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": texto.strip("\n").splitlines(keepends=True)}


def arquivo(nome):
    return code(f"%%writefile /content/scripts/{nome}\n" + (AQUI / nome).read_text(encoding="utf-8"))


celulas = [
    md(f"""
# Treino da U-Net v3 — Hanói + Controles Negativos DENTEX + Focal-Tversky (ML Odonto)

Treina a **U-Net v3** (mesma arquitetura `UNetResNet34`, 100% compatível com o `ML ODONTO.exe`) **só com dados públicos**:
1. **Hanói** (3.920 panorâmicas com lesões periapicais, Mendeley CC BY 4.0) — com *oversampling* de lesões pequenas.
2. **DENTEX `quadrant-enumeration-disease`** (**589 controles negativos** sem lesão periapical, contendo dentes normais, cáries e impactados — ensina a rede a rejeitar forame mentual, seio maxilar e cáries).
3. **Perda BCE suavizada + Focal-Tversky** (`alpha=0,35`, `beta=0,65`, `gamma=0,75`) para melhorar calibração e foco em lesões difíceis.
4. **Validação dupla** a cada 1.000 iterações: Dice em 200 panorâmicas de Hanói + **Especificidade e FP/imagem em 100 controles negativos do DENTEX**.

Nenhuma radiografia de paciente vem para o Colab: a avaliação nas 20 panorâmicas locais e a aplicação rodam no computador local.

**Antes de começar:** *Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4 (ou L4)*.
Os checkpoints ficam em `MyDrive/{PASTA_DRIVE}`. Se a sessão cair, rode as células 1–6 de novo e troque `CONTINUAR = False` por `CONTINUAR = True` na célula 7.
"""),
    md("### 1. GPU"),
    code("!nvidia-smi -L"),
    md("### 2. Google Drive (onde ficam os checkpoints)"),
    code(f"""
from google.colab import drive
drive.mount('/content/drive')
SAIDA = '/content/drive/MyDrive/{PASTA_DRIVE}'
!mkdir -p "{{SAIDA}}" /content/scripts
"""),
    md("### 3–5. Código do projeto (gerado a partir de `scripts/`)"),
    arquivo("comum.py"),
    arquivo("unet.py"),
    arquivo("treino_unet_v3.py"),
    md(f"""### 6A. Preparar Hanói (~810 MB)
*Nota:* o Mendeley bloqueia IPs de datacenter do Colab (erro 403). Por isso, suba uma única vez `originais.rar` e `annots.rar` (de `ML Odonto/Externos/Hanoi/`) para `MyDrive/{PASTA_DRIVE}/` (ou `MyDrive/Hanoi/`). A célula extrai direto do Drive em ~15 s."""),
    code(f"""
%%bash
set -e
mkdir -p /content/Externos/Hanoi/imagens /content/Externos/Hanoi/anotacoes
cd /content/Externos/Hanoi
if [ ! -d "imagens/Original JPG Images" ]; then
  which unrar > /dev/null || (apt-get -qq update && apt-get -qq install -y unrar > /dev/null)
  ORIG=""
  ANN=""
  for d in "/content/drive/MyDrive/{PASTA_DRIVE}" "/content/drive/MyDrive/Hanoi" "/content/drive/MyDrive"; do
    [ -f "$d/originais.rar" ] && ORIG="$d/originais.rar"
    [ -f "$d/annots.rar" ] && ANN="$d/annots.rar"
  done
  if [ -n "$ORIG" ] && [ -n "$ANN" ]; then
    echo "Usando arquivos do Google Drive: $ORIG"
    unrar x -o+ -inul "$ORIG" imagens/
    unrar x -o+ -inul "$ANN" anotacoes/
  else
    echo "Não achei originais.rar e annots.rar no Drive; tentando baixar do Mendeley..."
    UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
    curl -fSL --retry 3 -A "$UA" -o originais.rar "{URL_ORIGINAIS}"
    curl -fSL --retry 3 -A "$UA" -o annots.rar "{URL_ANOTACOES}"
    unrar x -o+ -inul originais.rar imagens/
    unrar x -o+ -inul annots.rar anotacoes/
    rm originais.rar annots.rar
  fi
fi
echo "Hanói -> imagens: $(ls 'imagens/Original JPG Images' | wc -l)  anotações: $(ls 'anotacoes/Image Annots' | wc -l)"
"""),
    md("### 6B. Baixar os 589 controles negativos do DENTEX (lido de dentro do zip remoto)"),
    code(f"""
!pip -q install fsspec aiohttp
import json, os, time, zipfile, fsspec

D = '/content/Externos/DENTEX'
os.makedirs(D + '/imagens', exist_ok=True)
z = zipfile.ZipFile(fsspec.open('{URL_DENTEX}', block_size=2**23).open())
nomes_zip = z.namelist()
js_zip = next(n for n in nomes_zip if n.endswith('train_quadrant_enumeration_disease.json'))
pre = js_zip.rsplit('/', 1)[0] + '/'

js_local = D + '/train_quadrant_enumeration_disease.json'
if not os.path.exists(js_local):
    open(js_local, 'wb').write(z.read(js_zip))

d = json.loads(open(js_local, encoding='utf-8').read())
periap_ids = {{c['id'] for c in d.get('categories_3', []) if 'periap' in c['name'].lower()}}
com_lesao = {{a['image_id'] for a in d['annotations'] if a.get('category_id_3') in periap_ids}}
alvos_neg = {{im['file_name'] for im in d['images'] if im['id'] not in com_lesao}}

xrays = [n for n in nomes_zip if n.startswith(pre) and '/xrays/' in n and n.split('/')[-1] in alvos_neg]
assert len(xrays) > 0, f'Nenhuma imagem negativa encontrada em {{pre}}'
t = time.time()
for k, n in enumerate(xrays, 1):
    dst = D + '/imagens/' + n.split('/')[-1]
    if not os.path.exists(dst):
        open(dst, 'wb').write(z.read(n))
    if k % 100 == 0 or k == len(xrays):
        print(f'DENTEX negativos: {{k}}/{{len(xrays)}} ({{time.time() - t:.0f}}s)', flush=True)
print('Total controles negativos DENTEX prontos:', len(os.listdir(D + '/imagens')))
"""),
    md("### 7. Treinar U-Net v3 (~2h em GPU T4)"),
    code("""
CONTINUAR = False
ITERACOES = 14000
P_NEGATIVO = 0.20
flag = '--continuar' if CONTINUAR else ''
!cd /content/scripts && python -u treino_unet_v3.py --saida "{SAIDA}" --iteracoes {ITERACOES} --lote 8 --workers 2 --largura 2000 --p-negativo {P_NEGATIVO} --validar-cada 1000 {flag}
"""),
    md("### 8. Baixar o modelo treinado (salve em `ML Odonto/Modelos/unet_lesoes_v3.pt`)"),
    code("""
from google.colab import files
files.download(f'{SAIDA}/unet_lesoes_v3.pt')
"""),
]

nb = {
    "cells": celulas,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
DESTINO.parent.mkdir(exist_ok=True)
DESTINO.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Gerado {DESTINO}")
