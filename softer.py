import cv2
import numpy as np
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

@dataclass
class Ring:
    operation: str
    iterations: int
    kernel_size: int
    soft_value: float = None
    shape: int = cv2.MORPH_ELLIPSE

# Példa paraméterek: először zajcsökkentés, majd két gyűrű, melyek vastagsága kisebb
cleaning_kernel_size = 10  # kis kernel a zajcsökkentéshez
ring_iterations = 50  # hány pixeles kitolás egy gyűrűben (kis kernel ismételt alkalmazása)
kernel_size = 3  # kernel mérete a gyűrűkben
soft_value1 = 0.5
soft_value2 = 0.25

rings = [
    # Zaj eltávolítás: morfológiai nyitás (erózió utáni dilatáció) – ezek nem módosítják a soft értékeket,
    # csak tisztítják a maszkot.
    Ring('erode', 1, cleaning_kernel_size),
    Ring('dilate', 1, cleaning_kernel_size),
    # Soft ring-ek hozzáadása: kis lépésekben dilatálunk a tiszta maszk körül, és a „gyűrűs” részt soft értékkel töltjük fel.
    Ring('erode', 10, 3, 0),
    Ring('dilate', ring_iterations, kernel_size, soft_value1),
    Ring('dilate', ring_iterations, kernel_size, soft_value2)
]

threshold_val = 127
folder = 'train'
root_folder = r'N:\daniel.kuttel\Repos\preview-module-segmentation-train'
input_folder = os.path.join(root_folder, 'dataset', folder, 'annots_wo_gel')
output_folder = os.path.join(root_folder, 'dataset_soft', folder, f'softer_annots_{soft_value1}_{soft_value2}_{kernel_size}_v2')

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

def process_mask(filename, rings: list[Ring]):
    mask_path = os.path.join(input_folder, filename)
    mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        raise ValueError(f"Nem sikerült betölteni a képet: {mask_path}")
    
    # Binarizálás
    _, bin_mask = cv2.threshold(mask_gray, threshold_val, 255, cv2.THRESH_BINARY)
    
    # Másolat az eredeti maszkból (amelyet a soft ring-ekhez használunk)
    original_mask = bin_mask.copy()
    
    # 1. fázis: Zaj eltávolítása a maszkon (cleaning)
    clean_mask = bin_mask.copy()
    for params in rings[:2]:
        kernel = cv2.getStructuringElement(params.shape, (params.kernel_size, params.kernel_size))
        if params.operation == 'dilate':
            clean_mask = cv2.dilate(clean_mask, kernel, iterations=params.iterations)
        elif params.operation == 'erode':
            clean_mask = cv2.erode(clean_mask, kernel, iterations=params.iterations)
        else:
            raise ValueError(f"Invalid operation: {params.operation}")
    
    # Az eredeti, hard-label-es maszkot már rögzítjük az out_mask-ben
    out_mask = np.zeros_like(clean_mask, dtype=np.float32)
    out_mask[clean_mask == 255] = 1.0

    # 2. fázis: Soft ring-ek építése a tiszta maszk körül
    current_mask = clean_mask.copy()
    # Feldolgozzuk a soft ring-eket (az indexeléstől függetlenül a maradék ring paraméterek az első kettő után kezdődnek)
    for params in rings[2:]:
        kernel = cv2.getStructuringElement(params.shape, (params.kernel_size, params.kernel_size))
        if params.operation == 'dilate' and params.soft_value is not None:
            dilated = cv2.dilate(current_mask, kernel, iterations=params.iterations)
            # A ring: azon pixelek, amelyek most felkerültek, de korábban nem voltak benne
            ring = ((dilated == 255) & (current_mask == 0))
            out_mask[ring] = params.soft_value
            # Frissítjük a current_mask-et a következő iterációhoz
            current_mask = dilated.copy()
        elif params.operation == 'erode' and params.soft_value is not None:
            eroded = cv2.erode(current_mask, kernel, iterations=params.iterations)
            # A ring: azok a pixelek, amelyek most elvesztek (voltak current_mask-ben, de eroded-ben már nem)
            ring = (current_mask == 255) & (eroded == 0)
            out_mask[ring] = params.soft_value
            current_mask = eroded.copy()
        elif params.operation == 'dilate':
            current_mask = cv2.dilate(current_mask, kernel, iterations=params.iterations)
        elif params.operation == 'erode':
            current_mask = cv2.erode(current_mask, kernel, iterations=params.iterations)
        else:
            raise ValueError(f"Invalid operation: {params.operation}")

    # Mentés 8 bites képként
    out_mask_8bit = (out_mask * 255).astype(np.uint8)
    out_path = os.path.join(output_folder, filename)
    cv2.imwrite(out_path, out_mask_8bit)
    return out_path

# Gyűjtsük be a fájlneveket
filenames = [f for f in os.listdir(input_folder) if f.endswith(".png")]

with ThreadPoolExecutor() as executor:
    futures = {executor.submit(process_mask, fn, rings): fn for fn in filenames}
    for future in as_completed(futures):
        fn = futures[future]
        try:
            out_path = future.result()
            # print(f"{fn} feldolgozva, kimenet: {out_path}")
        except Exception as e:
            print(f"Hiba a {fn} feldolgozása során: {e}")
