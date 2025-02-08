import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from wm_visualizations import (
    visualize_fuzzy_partitions, visualize_rule_activations, visualize_class_decision, visualize_rule_network
)
from wm_utils import (
    create_fuzzy_partitions, generate_rules, resolve_conflicts, classify, save_sets_and_rules, load_sets_and_rules
)

def classify_by_threshold(sample, mean_threshold, std_threshold):
    return int(sample[0] > mean_threshold and sample[1] < std_threshold)

if __name__ == '__main__':
    # 1. Adat betöltése
    preview_dataset = pickle.load(open(r'D:\repos\preview-module-segmentation-train\dataset\edge_dataset.pkl', 'rb'))
    save_fuzzy = True
    load_fuzzy = False

    np.random.seed(42)
    np.random.shuffle(preview_dataset, )
    X = np.asarray([x[:2] for x in preview_dataset])
    y = np.asarray([int(x[-1].item()) for x in preview_dataset])
    class_names = np.asarray(['background', 'tissue'])

    # Bemeneti adatok normalizálása
    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

    # Adatok szétválasztása
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Tesztelés
    if load_fuzzy:
        fuzzy_sets, resolved_rules = load_sets_and_rules()
    else:
        fuzzy_sets = create_fuzzy_partitions(X_train)
        rules = generate_rules(X_train, y_train, fuzzy_sets)
        resolved_rules = resolve_conflicts(rules)

        if save_fuzzy:
            save_sets_and_rules(fuzzy_sets, resolved_rules)

    y_pred_fuzzy = [classify(sample, fuzzy_sets, resolved_rules) for sample in X_test]
    y_pred_argmax = [classify_by_threshold(sample, 0.9, 1) for sample in X_test]

    # Eredmények kiértékelése
    print('### FUZZY ###')
    print(classification_report(y_test, y_pred_fuzzy, target_names=class_names))

    print('### ARGMAX ###')
    print(classification_report(y_test, y_pred_argmax, target_names=class_names))
    # visualize_fuzzy_partitions(fuzzy_sets)

    # Vizualizáció egy mintára
    for i in range(0):
        sample = X_test[i]
        activations = visualize_rule_activations(sample, fuzzy_sets, resolved_rules)
        print(f"Top activated rules: {activations[:5]}")

        # Vizualizáció egy mintára
        visualize_class_decision(sample, fuzzy_sets, resolved_rules, class_names)

    # Vizualizáció a szabályhálózatról
    # visualize_rule_network(resolved_rules)