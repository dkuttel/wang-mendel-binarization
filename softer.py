import cv2
import numpy as np
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

input_folder = r'N:\daniel.kuttel\Repos\preview-module-segmentation-train\dataset_soft\train\annots'
output_folder = r'N:\daniel.kuttel\Repos\preview-module-segmentation-train\dataset_soft\train\softer_annots'
dilation_size = 100
soft_value = 0.4
rectangle_value = 0.2
threshold_val = 127

# Ha még nem létezik a kimeneti mappa, hozzuk létre
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Morfológiai kernel létrehozása (pl. 5x5 ellipszis)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size, dilation_size))

def process_mask(filename):
    mask_path = os.path.join(input_folder, filename)
    mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    _, bin_mask = cv2.threshold(mask_gray, threshold_val, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(bin_mask, kernel, iterations=1)

    out_mask = np.zeros_like(bin_mask, dtype=np.float32)
    out_mask[bin_mask == 255] = 1.0
    dilated_ring = (dilated == 255) & (bin_mask == 0)
    out_mask[dilated_ring] = soft_value

    # Befoglaló négyszög helyes koordináták szerint
    nonzero_coords = np.column_stack(np.where(out_mask > 0))
    if nonzero_coords.size > 0:
        y_min, x_min = nonzero_coords.min(axis=0)  # Sor és oszlop sorrend!
        y_max, x_max = nonzero_coords.max(axis=0)

        # Méretek növelése
        width = x_max - x_min
        height = y_max - y_min
        x_min = max(0, int(x_min - 0.1 * width))
        y_min = max(0, int(y_min - 0.1 * height))
        x_max = min(bin_mask.shape[1] - 1, int(x_max + 0.1 * width))
        y_max = min(bin_mask.shape[0] - 1, int(y_max + 0.1 * height))

        # Négyszög hozzáadása
        out_mask[y_min:y_max, x_min:x_max] = np.maximum(out_mask[y_min:y_max, x_min:x_max], rectangle_value)

    out_mask_8bit = (out_mask * 255).astype(np.uint8)
    out_path = os.path.join(output_folder, filename)
    cv2.imwrite(out_path, out_mask_8bit)

    return out_path

# 2) Gyűjtsük be a feldolgozandó fájlneveket
filenames = [f for f in os.listdir(input_folder) if f.endswith(".png")]

# 3) Párhuzamos feldolgozás ThreadPoolExecutor használatával
with ThreadPoolExecutor() as executor:
    # Submitoljuk a feldolgozást minden fájlra
    futures = {executor.submit(process_mask, fn): fn for fn in filenames}

    # Ahogy a future-ök elkészülnek, kiírjuk az eredményt vagy a hibát
    for future in as_completed(futures):
        fn = futures[future]
        try:
            out_path = future.result()   # Ez várja be a process_mask futását
            print(f"{fn} feldolgozva, kimenet: {out_path}")
        except Exception as e:
            print(f"Hiba a {fn} feldolgozása során: {e}")
