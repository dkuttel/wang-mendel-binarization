import numpy as np
import skfuzzy as fuzz


import numpy as np
import skfuzzy as fuzz  # Fuzzy logikai számításokhoz

import numpy as np
import skfuzzy as fuzz

def classify(sample: np.ndarray, fuzzy_sets_np: np.ndarray, antecedent_matrix: np.ndarray, consequent_array: np.ndarray) -> int:
    """
    Optimalizált fuzzy osztályozó NumPy tömbökkel.

    Paraméterek:
    - sample (np.ndarray): 1D tömb, a bemeneti minta (shape: (n_features,))
    - fuzzy_sets_np (np.ndarray): 3D tömb, fuzzy halmazok (shape: (n_features, n_fuzzy_sets, n_points))
    - antecedent_matrix (np.ndarray): 2D tömb, minden szabály fuzzy indexeit tartalmazza (shape: (n_rules, n_features))
    - consequent_array (np.ndarray): 1D tömb, minden szabály osztálya (shape: (n_rules,))

    Visszatér:
    - int: A legjobban aktivált osztály
    """

    # Ellenőrzés: megfelelő bemeneti méretek
    assert sample.shape[0] == fuzzy_sets_np.shape[0] == antecedent_matrix.shape[1], \
        "A bemeneti minta, fuzzy halmazok és antecedens mátrix jellemzőszámának meg kell egyeznie!"

    # Linspaces létrehozása minden fuzzy halmazhoz
    n_points = fuzzy_sets_np.shape[2]  # Az egyes fuzzy halmazok pontszáma
    linspaces = np.linspace(0, 1, n_points)

    # Kiválasztjuk a fuzzy halmazokat minden jellemzőre és szabályra
    selected_fuzzy_sets = np.array([
        fuzzy_sets_np[j, antecedent_matrix[:, j], :]  # Kiválasztjuk a megfelelő fuzzy halmazokat
        for j in range(fuzzy_sets_np.shape[0])  # Minden jellemzőre
    ])

    # Transzponálás, hogy az adatok alakja megfelelő legyen (n_rules, n_features, n_points)
    selected_fuzzy_sets = np.transpose(selected_fuzzy_sets, (1, 0, 2))

    # Tagsági értékek számítása minden szabályra és minden jellemzőre
    memberships = np.array([
        [
            fuzz.interp_membership(linspaces, selected_fuzzy_sets[i, j, :], sample[j])
            for j in range(sample.shape[0])  # Minden jellemzőre
        ]
        for i in range(antecedent_matrix.shape[0])  # Minden szabályra
    ])

    # Aktivációs értékek kiszámítása minden szabályhoz (tagsági értékek szorzata)
    activations = np.prod(memberships, axis=1)

    # Legjobb osztály kiválasztása
    predicted_class = consequent_array[np.argmax(activations)]

    return predicted_class




def generate_mask_with_sliding_window_cupy(
        mean_prediction,
        std_prediction,
        window_size,
        fuzzy_sets,
        antecedent_matrix,
        consequent_matrix
):
    """
    Generate a binary mask using CuPy-based sliding window.
    """
    import cupy as cp
    import cupyx.scipy.signal as signal

    mean_cp = cp.asarray(mean_prediction, dtype=cp.float32)
    std_cp = cp.asarray(std_prediction, dtype=cp.float32)

    mean_cp = mean_cp.reshape(mean_cp.shape[0], mean_cp.shape[1])
    std_cp = std_cp.reshape(std_cp.shape[0], std_cp.shape[1])

    kernel = cp.ones((window_size, window_size), dtype=cp.float32) / (window_size ** 2)

    # Compute local mean using 2D convolution (fast sliding window)
    mean_filtered = signal.convolve2d(mean_cp, kernel, mode='same', boundary='wrap')
    std_filtered = signal.convolve2d(std_cp, kernel, mode='same', boundary='wrap')

    # Convert results back to NumPy for fuzzy classification
    mean_filtered_np = cp.asnumpy(mean_filtered)
    std_filtered_np = cp.asnumpy(std_filtered)

    # Flatten the arrays and combine them
    combined_features = np.stack((mean_filtered_np.flatten(), std_filtered_np.flatten()), axis=-1)

    mask = np.zeros_like(mean_filtered_np.flatten(), dtype=np.uint8)
    for pixel_features in combined_features:
        mask = classify(pixel_features, fuzzy_sets, antecedent_matrix, consequent_matrix)

    return mask

