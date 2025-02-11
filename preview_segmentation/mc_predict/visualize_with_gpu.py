import numpy as np

from preview_segmentation.wm.utils import classify

def generate_mask_with_sliding_window_cupy(
        mean_prediction,
        std_prediction,
        window_size,
        fuzzy_sets,
        antecedent_matrix,
        consequent_array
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

    combined_features = np.stack((mean_filtered_np, std_filtered_np), axis=-1)

    rules = np.column_stack((antecedent_matrix, consequent_array))

    mask = classify(combined_features, fuzzy_sets, rules)

    return mask

