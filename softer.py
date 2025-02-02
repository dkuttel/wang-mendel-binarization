import cv2
import numpy as np
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

@dataclass
class Ring:
    operation: str
    soft_value: float
    iterations: int
    dilation_size: int = 100
    shape: int = cv2.MORPH_ELLIPSE

dilation_size = 100
soft_value = 1.0
softer_value = 0.25
iteration = 1
rings = [Ring('dilate', soft_value, iteration, dilation_size), Ring('dilate', softer_value, iteration, dilation_size)]
threshold_val = 127
folder = 'test'
root_folder = f'N:\\daniel.kuttel\\Repos\\preview-module-segmentation-train'
input_folder = f'{root_folder}\\dataset\\{folder}\\annots'
output_folder = f'{root_folder}\\dataset_soft\\{folder}\\softer_annots_{soft_value}_{softer_value}'

# Ha még nem létezik a kimeneti mappa, hozzuk létre
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

def process_mask(filename, rings: list[Ring]):
    mask_path = os.path.join(input_folder, filename)
    mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    _, bin_mask = cv2.threshold(mask_gray, threshold_val, 255, cv2.THRESH_BINARY)

    # Kezdeti bináris maszk inicializálása
    out_mask = np.zeros_like(bin_mask, dtype=np.float32)
    out_mask[bin_mask == 255] = 1.0

    # Az aktuális maszkot használjuk az iterációkhoz
    current_mask = bin_mask.copy()

    for params in rings:
        # Morfológiai kernel létrehozása (pl. 5x5 ellipszis)
        kernel = cv2.getStructuringElement(params.shape, (params.dilation_size, params.dilation_size))

        # Diláció végrehajtása az adott iterációs számmal
        dilated = cv2.dilate(current_mask, kernel, iterations=params.iterations)
        # Gyűrűs terület meghatározása
        ring = (dilated == 255) & (current_mask == 0)
        # Gyűrű hozzáadása a kimeneti maszkhoz a soft értékkel
        out_mask[ring] = params.soft_value
        # Frissítjük a jelenlegi maszkot a dilált maszkkal
        current_mask = dilated

    # Átalakítás 8 bites formátumra
    out_mask_8bit = (out_mask * 255).astype(np.uint8)
    out_path = os.path.join(output_folder, filename)
    cv2.imwrite(out_path, out_mask_8bit)

    return out_path

# 2) Gyűjtsük be a feldolgozandó fájlneveket
filenames = [f for f in os.listdir(input_folder) if f.endswith(".png")]

# 3) Párhuzamos feldolgozás ThreadPoolExecutor használatával
with ThreadPoolExecutor() as executor:
    # Submitoljuk a feldolgozást minden fájlra
    futures = {executor.submit(process_mask, fn, rings): fn for fn in filenames}

    # Ahogy a future-ök elkészülnek, kiírjuk az eredményt vagy a hibát
    for future in as_completed(futures):
        fn = futures[future]
        try:
            out_path = future.result()   # Ez várja be a process_mask futását
            # print(f"{fn} feldolgozva, kimenet: {out_path}")
        except Exception as e:
            print(f"Hiba a {fn} feldolgozása során: {e}")
