# Cek apakah foto uji PlantDoc (102) dan foto kentang Jawa Tengah (1.102) punya kembaran
# di folder lab (yang berisi PlantVillage + 877 foto PlantWildV2).
# Jalankan di Google Colab (satu cell). Hanya membaca dan mencetak, tidak mengubah file apa pun.
# Waktu: sekitar 10-20 menit (membaca ~14.500 foto dari Drive).

from google.colab import drive
drive.mount('/content/drive')
import os, numpy as np, pandas as pd
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor
!pip -q install imagehash
import imagehash

ROOT = '/content/drive/MyDrive/Dataset_finpro_AI'
CSV = next(p for p in [f'{ROOT}/split_dataset.csv', f'{ROOT}/split_dataset(2).csv', '/content/split_dataset.csv'] if os.path.exists(p))
EVAL = f'{ROOT}/outputs/results/efficientnet_v4_noleak_evaluation'
MAX_DIST = 6   # sama dengan cek PlantDoc di Retrain_V4_NoLeak (0-4 = foto sama, 16+ = beda)
PLANTWILD_CLASSES = ['Corn___Common_rust', 'Corn___Gray_leaf_spot', 'Potato___Early_blight',
                     'Potato___Late_blight', 'Tomato___Early_blight', 'Tomato___Late_blight']

def to_drive(p):
    return p.replace('/content/dataset', ROOT, 1)

def h64(path, invert=False):
    try:
        im = Image.open(path).convert('RGB')
        if invert:
            im = ImageOps.invert(im)   # sebagian foto uji PlantDoc warnanya dibalik oleh Roboflow
        return int(str(imagehash.phash(im)), 16)
    except Exception as e:
        print('GAGAL', path, e); return None

def hash_all(paths, invert=False):
    with ThreadPoolExecutor(32) as ex:
        return list(ex.map(lambda p: h64(p, invert), paths))

def dist_matrix(a, b):
    a = np.array(a, dtype=np.uint64); b = np.array(b, dtype=np.uint64)
    out = np.empty((len(a), len(b)), dtype=np.int16)
    for i in range(0, len(a), 500):
        x = (a[i:i+500, None] ^ b[None, :])
        out[i:i+500] = np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(axis=-1)
    return out

# ---- Foto lab (semua split)
lab = pd.read_csv(CSV)
lab['path'] = lab.image_path.map(to_drive)
print('Hashing', len(lab), 'foto lab ...')
lab['h'] = hash_all(lab.path.tolist())
lab = lab.dropna(subset=['h']).reset_index(drop=True)

def check(name, csv_name):
    t = pd.read_csv(f'{EVAL}/{csv_name}')
    t['path'] = t.image_path.map(to_drive)
    hn = hash_all(t.path.tolist()); hi = hash_all(t.path.tolist(), invert=True)
    ok = [i for i in range(len(t)) if hn[i] is not None]
    d = np.minimum(dist_matrix([hn[i] for i in ok], lab.h.tolist()),
                   dist_matrix([hi[i] for i in ok], lab.h.tolist()))
    rows = []
    for k, i in enumerate(ok):
        j = int(d[k].argmin())
        if d[k, j] <= MAX_DIST:
            rows.append(dict(test_file=t.image_path[i].split('/')[-1], test_label=t.canonical_label[i],
                             dist=int(d[k, j]), lab_file='/'.join(lab.image_path[j].split('/')[-2:]),
                             lab_split=lab.split[j], correct=t.canonical_label[i] == t.predicted_label[i]))
    r = pd.DataFrame(rows)
    print(f'\n{name}: {len(r)} dari {len(t)} foto uji punya kembaran di folder lab (jarak <= {MAX_DIST})')
    if len(r):
        print(r.lab_split.value_counts().to_string())
        print('Di kelas PlantWildV2:', r.lab_file.str.split('/').str[0].isin(PLANTWILD_CLASSES).sum())
        print('Model V4 benar di foto ini:', int(r.correct.sum()), 'dari', len(r))
        print('Jarak terkecil per foto:', sorted(r.dist.tolist()))
        print(r.sort_values('dist').head(30).to_string(index=False))
    return r

r_pd = check('PlantDoc uji', 'efficientnet_v4_plantdoc_predictions.csv')
r_cj = check('Kentang Jawa Tengah uji', 'efficientnet_v4_central_java_predictions.csv')
print('\nSalin seluruh output cell ini dan kirim ke Claude.')
