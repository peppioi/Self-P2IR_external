# [TMI'25] Landmark-Free Preoperative-to-Intraoperative Registration in Laparoscopic Liver Resection

<p align="center">
<img src="figs/pipeline.png" alt="intro" width="100%"/>
</p>

Official Implementation of "[Landmark-Free Preoperative-to-Intraoperative Registration in Laparoscopic Liver Resection](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=11016089)" 

[Jun Zhou](https://scholar.google.com/citations?hl=zh-CN&user=pEgMa-UAAAAJ), [Bingchen Gao](https://scholar.google.com/citations?hl=en&user=mLD6ce4AAAAJ&view_op=list_works&sortby=pubdate), [Kai Wang](https://www.researchgate.net/scientific-contributions/Kai-Wang-2079876800), [Jialun Pei*](https://scholar.google.com/citations?user=1lPivLsAAAAJ&hl=en), [Pheng-Ann Heng](https://scholar.google.com/citations?user=OFdytjoAAAAJ&hl=zh-CN) and [Jing Qin](https://harry-qinjing.github.io/)

[![IEEE TMI](https://img.shields.io/badge/IEEE%20TMI-blue)](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=11016089) [![arXiv](https://img.shields.io/badge/arxiv-2504.15152-red)](https://arxiv.org/abs/2504.15152)

## Qualitative results

<p align="center">
<img src="figs/registration_results.png" alt="intro" width="100%"/>
</p>

## Installation
**Conda virtual environment**

We recommend using conda to setup the environment.

We tested the code on python 3.8 and pytorch '1.10.1+cu111'.

```bash
conda env create -f environment.yml
conda activate Self-P2IR
cd cpp_wrappers; sh compile_wrappers.sh; cd ..
cd extensions/chamfer_distance; python setup.py install; cd ../..
cd extensions/earth_movers_distance; python setup.py install; cd ../..
```

## Prepare 
Download the processed P2I-LReg dataset, you can download it here [BAIDU DISK](https://pan.baidu.com/share/init?surl=BQYoYFro32NnpfWu5Whs0A&pwd=96j7) or [OneDrive](https://gocuhk-my.sharepoint.com/:f:/r/personal/jialunpei_cuhk_edu_hk/Documents/TMI2025-Liver%20Registration_Self-P2IR%20Dataset?csf=1&web=1&e=B7hm0o). Our Pretrained model can be downloaded [here](https://drive.google.com/drive/folders/1tjkddrjTgmF3qp_BsPLWt9bIhhy5_P6L?usp=sharing).
- or you can download dataset via [Kaggle](https://www.kaggle.com/datasets/junezhou001/p2i-lreg) CLI
  ``` bash
  kaggle datasets download junezhou001/p2i-lreg

### P2I-LReg structure
```
├── P2I-LReg Dataset
    ├── 01
    │   ├── model/
    │   ├── real/
    │   │   ├── labels/
    │   │   ├── liverPcds/
    │   │   ├── scale/
    │   │   └── CAM_K.yml
    │   ├── syn/
    │   │   ├── labels/
    │   │   ├── liverPcds/
    │   │   ├── CAM_K.yml
    │   │   └── camPose.yml
    │   ├── train/test.txt
    ├── 02
    │   └── ...
    ├── ...
```

## Train & Inference
```bash
sh train.sh
or
sh test.sh
```

## Guida completa: training del modulo non rigido con trasformazioni rigide esterne

Questa repository ora puo essere usata anche senza la fase di pretraining sintetico se disponi gia, per ogni frame reale, di:

- un modello epatico preoperatorio nel sistema di riferimento TC / Blender;
- una nuvola di punti intraoperatoria ricostruita da un modulo di stima della profondita;
- una maschera binaria del fegato;
- un fattore di scala per frame;
- una trasformazione rigida stimata con il tuo metodo geometrico.

Il codice modificato mantiene le loss autosupervisionate originali del modulo non rigido, ma bypassa il modulo rigido appreso `PoseNet` e usa direttamente la tua trasformazione rigida esterna.

### 1. Cosa si aspetta il codice modificato

Durante il training con `dataset: real`, la pipeline ora funziona cosi:

1. carica la point cloud preoperatoria come point cloud **source**;
2. carica la point cloud intraoperatoria da `real/liverPcds/` come point cloud **target**;
3. applica una trasformazione rigida `preoperatoria -> intraoperatoria`;
4. esegue il modulo di deformazione non rigida autosupervisionato;
5. usa il fattore di scala per frame in `real/scale/<sample>.txt` solo all'interno del ramo di rendering.

Questo significa che il codice si aspetta che `real/liverPcds/<sample>.ply` sia coerente con la trasformazione rigida che gli fornisci.

### 2. Il tuo caso: registrazione geometrica su point cloud intraoperatorie scalate

Nel tuo scenario:

- la nuvola di punti preoperatoria e ottenuta da Blender;
- la nuvola di punti intraoperatoria e ricostruita da un modulo di profondita metrica;
- nella registrazione rigida geometrica la point cloud **intraoperatoria** e la **source**;
- la point cloud **preoperatoria** e la **target**;
- prima della registrazione rigida, la point cloud intraoperatoria viene scalata con un fattore specifico del frame `s_f`.

Usando una notazione compatta:

```text
P_pre        = point cloud preoperatoria nel sistema TC / Blender
Q_raw        = point cloud intraoperatoria nel sistema camera
s_f          = fattore di scala scalare specifico del frame
Q_scaled     = s_f * Q_raw
T_sc2ct      = trasformazione rigida stimata dal tuo metodo geometrico
               dalla point cloud nel sistema camera scalato al sistema TC / Blender
```

Se la registrazione geometrica e stata eseguita con:

```text
source = Q_scaled
target = P_pre
```

allora la trasformazione rigida stimata soddisfa:

```text
P_pre ~= T_sc2ct * Q_scaled
```

e quindi:

```text
Q_scaled ~= inv(T_sc2ct) * P_pre
Q_raw    ~= (1 / s_f) * inv(T_sc2ct) * P_pre
```

Quindi, se hai gia verificato che:

```text
(1 / s_f) * inv(T_sc2ct) * P_pre
```

riporta correttamente la point cloud preoperatoria nel sistema di riferimento camera e la allinea con la point cloud intraoperatoria grezza, allora il comportamento e esattamente quello atteso.

### 3. Regola pratica piu importante

Per questa repository, la configurazione consigliata e:

- salvare la point cloud intraoperatoria **scalata** `Q_scaled` in `real/liverPcds/<sample>.ply`;
- salvare il fattore di scala `s_f` in `real/scale/<sample>.txt`;
- salvare la trasformazione rigida geometrica `T_sc2ct` oppure la sua inversa, a seconda della configurazione che preferisci.

Questa e l'opzione piu sicura perche rispetta la logica nativa del ramo `real`:

- l'allineamento non rigido viene fatto rispetto alla point cloud salvata in `real/liverPcds/`;
- il fattore di scala viene usato in seguito per rendere coerenti deformazione 3D e loss di rendering sulle immagini.

Se invece in `real/liverPcds/<sample>.ply` salvi la point cloud camera-space **grezza, non scalata**, la logica attuale della repository non e piu completamente coerente con la pipeline originale del ramo `real`. In quel caso, la soluzione consigliata e:

1. preprocessare offline ogni point cloud intraoperatoria;
2. costruire `Q_scaled = s_f * Q_raw`;
3. salvare `Q_scaled` in `real/liverPcds/`;
4. mantenere `s_f` in `real/scale/`.

In questo modo eviti di introdurre un'ulteriore modifica al codice oltre a quelle gia fatte.

### 4. Quale file di trasformazione devi salvare

Hai due opzioni equivalenti.

#### Opzione A: salvare la trasformazione originale del tuo metodo geometrico

Se il tuo metodo geometrico produce direttamente:

```text
T_sc2ct : sistema camera scalato -> sistema TC / Blender
```

allora puoi salvare quella matrice cosi com'e e impostare:

```yaml
rigid_transform_inverse: True
```

perche la repository ha bisogno della direzione opposta:

```text
preoperatoria -> intraoperatoria scalata
```

#### Opzione B: salvare offline la trasformazione inversa

Se preferisci, puoi invertire tu la matrice prima di salvarla:

```text
T_pre2sc = inv(T_sc2ct)
```

e poi impostare:

```yaml
rigid_transform_inverse: False
```

Entrambe le opzioni sono corrette. In genere l'Opzione A e la piu semplice se stai gia salvando l'output originale del tuo metodo geometrico.

### 5. Assi OpenCV vs Blender

Nel loader del ramo `real`, la point cloud intraoperatoria viene convertita dagli assi camera OpenCV agli assi usati nella repository tramite:

```text
diag(1, -1, -1)
```

Quindi:

- se la trasformazione rigida salvata e ancora espressa nel sistema camera **OpenCV**, imposta:

```yaml
rigid_transform_apply_ocv2blender: True
```

- se hai gia convertito tu la trasformazione prima di salvarla, imposta:

```yaml
rigid_transform_apply_ocv2blender: False
```

Nel tuo caso, se la registrazione rigida e stata eseguita nel sistema camera originale, il settaggio piu probabile e:

```yaml
rigid_transform_apply_ocv2blender: True
```

### 6. Configurazione consigliata per il tuo caso

Se:

- `real/liverPcds/<sample>.ply` contiene le point cloud intraoperatorie **scalate**;
- il tuo metodo di registrazione rigida produce la matrice originale `T_sc2ct`;
- questa matrice e espressa nel sistema camera OpenCV;

allora la configurazione consigliata e:

```yaml
dataset: real
data_root: '/path/to/your/dataset'
patient_ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

rigid_registration_mode: external
rigid_transform_subdir: rigid_transforms
rigid_transform_ext: .txt

rigid_transform_inverse: True
rigid_transform_apply_ocv2blender: True
```

Se invece salvi direttamente `inv(T_sc2ct)`, allora usa:

```yaml
rigid_transform_inverse: False
rigid_transform_apply_ocv2blender: True
```

### 7. Struttura delle cartelle attesa dal loader

Il loader modificato **non** assume piu 21 pazienti ne un numero fisso di frame.

- i pazienti vengono scoperti automaticamente a partire da `data_root`;
- ogni paziente puo avere un numero diverso di frame;
- vengono usati solo i sample elencati in `train_real.txt` e `test_real.txt`.

La struttura attesa e:

```text
your_dataset/
├── 01/
│   ├── model/
│   │   └── reconstructed_mesh_world_m.obj
│   ├── real/
│   │   ├── CAM_K.yml
│   │   ├── labels/
│   │   │   ├── frame_00001_json/
│   │   │   │   ├── img.png
│   │   │   │   └── label.png
│   │   │   ├── frame_00002_json/
│   │   │   └── ...
│   │   ├── liverPcds/
│   │   │   ├── frame_00001_json.ply
│   │   │   ├── frame_00002_json.ply
│   │   │   └── ...
│   │   ├── scale/
│   │   │   ├── frame_00001_json.txt
│   │   │   ├── frame_00002_json.txt
│   │   │   └── ...
│   │   └── rigid_transforms/
│   │       ├── frame_00001_json.txt
│   │       ├── frame_00002_json.txt
│   │       └── ...
│   ├── train_real.txt
│   └── test_real.txt
├── 02/
├── ...
└── 15/
```

Ogni riga di `train_real.txt` e `test_real.txt` deve contenere un identificativo del sample, ad esempio:

```text
frame_00001_json
frame_00002_json
frame_00031_json
```

Lo stesso identificativo deve comparire in:

- `labels/<sample>/img.png`
- `labels/<sample>/label.png`
- `liverPcds/<sample>.ply`
- `scale/<sample>.txt`
- `rigid_transforms/<sample>.txt`

### 8. Formati accettati per la trasformazione rigida

Ogni file di trasformazione puo essere salvato come:

- matrice `4x4`;
- matrice `3x4`;
- dizionario contenente `R` e `t`.

Il loader accetta:

- `.txt`
- `.npy`
- `.npz`
- `.json`
- `.yml`
- `.yaml`

Esempio:

```text
1 0 0 0.012
0 1 0 0.008
0 0 1 0.154
0 0 0 1
```

oppure:

```json
{
  "R": [[...], [...], [...]],
  "t": [tx, ty, tz]
}
```

### 9. Significato del file di scala

Per ogni frame:

- `real/scale/<sample>.txt` deve contenere lo scalare `s_f`;
- `real/liverPcds/<sample>.ply` dovrebbe contenere la point cloud che e stata scalata con quello stesso fattore;
- la repository usa `s_f` nel ramo di rendering per passare dallo spazio 3D scalato allo spazio coerente con l'immagine.

In altre parole, il file di scala deve rimanere separato dalla trasformazione rigida.

Non devi inserire il fattore `1 / s_f` dentro la trasformazione rigida esterna se la point cloud salvata in `real/liverPcds/` e gia la point cloud scalata usata nella registrazione rigida.

### 10. Nota sul centro di scala

Nell'implementazione attuale, il ramo di rendering applica la scala rispetto al centro della bounding box axis-aligned della point cloud intraoperatoria.

Se nel tuo preprocessing la scala e stata applicata rispetto a un centro diverso:

- l'allineamento rigido in 3D puo comunque sembrare corretto;
- ma la supervisione basata su maschera e rendering puo peggiorare.

Se succede, controlla la gestione della scala in `models/mynetwork.py` e adattala alla convenzione del tuo preprocessing.

### 11. Configurazione minima per il training

Modifica `configs/train/main_config.yaml` e imposta almeno:

```yaml
dataset: real
data_root: '/path/to/your/dataset'
patient_ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

batch_size: 1
num_workers: 0
max_points: 8192

rigid_registration_mode: external
rigid_transform_subdir: rigid_transforms
rigid_transform_ext: .txt
rigid_transform_inverse: True
rigid_transform_apply_ocv2blender: True
```

Puoi lasciare `patient_ids: []` se in `data_root` hai solo le cartelle dei pazienti che vuoi usare. In quel caso il loader li rilevera automaticamente.

### 12. Configurazione minima per il test

Modifica `configs/test/main_config.yaml` con le stesse impostazioni del ramo rigido esterno:

```yaml
dataset: real
data_root: '/path/to/your/dataset'
patient_ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

rigid_registration_mode: external
rigid_transform_subdir: rigid_transforms
rigid_transform_ext: .txt
rigid_transform_inverse: True
rigid_transform_apply_ocv2blender: True
```

### 13. Come avviare il training

Questa repository e pensata soprattutto per ambienti Linux / WSL.

Per il training su singola GPU, il comando piu semplice e:

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch \
  --nproc_per_node=1 \
  main.py \
  --config configs/train/main_config.yaml \
  --gpus 1
```

In alternativa puoi modificare `train.sh` impostando:

```bash
n_gpu=1
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=$n_gpu main.py --config="configs/train/main_config.yaml" --gpus=$n_gpu
```

e poi lanciare:

```bash
sh train.sh
```

### 14. Come avviare test / inferenza

Per il test:

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch \
  --nproc_per_node=1 \
  --master_port 12121 \
  main.py \
  --config configs/test/main_config.yaml \
  --gpus 1
```

oppure:

```bash
sh test.sh
```

### 15. Controlli da fare prima del training

Prima di avviare il training completo, verifica manualmente almeno un frame:

1. carica la point cloud preoperatoria;
2. carica la point cloud intraoperatoria da `real/liverPcds/`;
3. carica il fattore di scala da `real/scale/`;
4. carica la trasformazione rigida;
5. applica esattamente la stessa convenzione scelta nel config:
   - inverti la matrice se `rigid_transform_inverse: True`;
   - applica `OpenCV -> Blender` se `rigid_transform_apply_ocv2blender: True`;
6. verifica che la point cloud preoperatoria trasformata si sovrapponga alla point cloud intraoperatoria salvata.

Se questo controllo fallisce, non conviene avviare ancora il training.

### 16. Casi tipici di errore

Se l'allineamento rigido e sbagliato:

- prova a cambiare `rigid_transform_inverse`;
- prova a cambiare `rigid_transform_apply_ocv2blender`;
- verifica se in `real/liverPcds/` hai salvato la point cloud intraoperatoria scalata oppure quella grezza.

Se l'allineamento 3D e corretto ma la maschera renderizzata e scadente:

- verifica il fattore di scala `s_f`;
- verifica se il centro di scala usato nel tuo preprocessing coincide con quello usato nella repository;
- verifica che `img.png`, `label.png`, `CAM_K.yml` e la point cloud appartengano davvero allo stesso frame.

Se l'allineamento diventa corretto solo dopo aver moltiplicato la point cloud preoperatoria trasformata per `1 / s_f`:

- molto probabilmente stai confrontando con la point cloud intraoperatoria **grezza**;
- mentre la repository si aspetta in `real/liverPcds/` la point cloud **scalata**.

### 17. Riassunto operativo per il tuo caso specifico

Per il tuo scenario, il workflow consigliato e:

1. per ogni frame, ricostruire la point cloud intraoperatoria dalla profondita;
2. scalarla con il fattore specifico del frame `s_f`;
3. salvare questa point cloud scalata in `real/liverPcds/<sample>.ply`;
4. salvare `s_f` in `real/scale/<sample>.txt`;
5. eseguire la registrazione rigida geometrica con:
   - source = point cloud intraoperatoria scalata,
   - target = point cloud preoperatoria;
6. salvare la trasformazione rigida risultante in `real/rigid_transforms/<sample>.txt`;
7. nel config impostare:
   - `rigid_registration_mode: external`
   - `rigid_transform_inverse: True`
   - `rigid_transform_apply_ocv2blender: True`
8. avviare il training del ramo `real`.

Questa e la configurazione piu coerente con la repository modificata e quella che richiede il minor numero di assunzioni aggiuntive e di ulteriori modifiche al codice.

## Citation
If you find the code useful, please cite our paper.
```latex
@article{zhou2025landmark,
  title={Landmark-Free Preoperative-to-Intraoperative Registration in Laparoscopic Liver Resection},
  author={Zhou, Jun and Gao, Bingchen and Wang, Kai and Pei, Jialun and Heng, Pheng-Ann and Qin, Jing},
  journal={IEEE Transactions on Medical Imaging},
  year={2025},
  publisher={IEEE}
}
```

## Acknowledgment
Our code is developed based on [Lepard](https://github.com/rabbityl/lepard) and [NDP](https://github.com/rabbityl/DeformationPyramid). We thank the authors for providing the source code.
