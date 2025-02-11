import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from preview_segmentation.wm.utils import (
    create_fuzzy_partitions, generate_rules, resolve_conflicts, classify, save_sets_and_rules, load_sets_and_rules,
    visualize_fuzzy_partitions, visualize_rule_activations, visualize_class_decision, visualize_rule_network,
    classify_by_threshold
)

def wang_mendel(X_train, y_train):
    """
    Applies the Wang-Mendel algorithm to generate fuzzy rules from training data.

    Parameters:
    X_train (array-like): The input features for training.
    y_train (array-like): The target values for training.

    Returns:
    tuple: A tuple containing:
        - fuzzy_sets (list): The generated fuzzy sets for the input features.
        - resolved_rules (list): The generated fuzzy rules after resolving conflicts.
    """
    fuzzy_sets = create_fuzzy_partitions(X_train)
    rules = generate_rules(X_train, y_train, fuzzy_sets)
    resolved_rules = resolve_conflicts(rules)

    return fuzzy_sets, resolved_rules

if __name__ == '__main__':
    preview_dataset = pickle.load(open(r'D:\repos\preview-segmentation\dataset\edge_dataset.pkl', 'rb'))
    evaluate = True

    np.random.seed(42)
    np.random.shuffle(preview_dataset, )
    X = np.asarray([x[:2] for x in preview_dataset])
    y = np.asarray([int(x[-1].item()) for x in preview_dataset])
    class_names = np.asarray(['background', 'tissue'])

    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    fuzzy_sets, resolved_rules = wang_mendel(X_train, y_train)

    save_sets_and_rules(fuzzy_sets, resolved_rules)

    if evaluate:
        y_pred_fuzzy = [classify(sample, fuzzy_sets, resolved_rules) for sample in X_test]
        y_pred_argmax = [classify_by_threshold(sample, 0.9, 1) for sample in X_test]

        print('### FUZZY ###')
        print(classification_report(y_test, y_pred_fuzzy, target_names=class_names))

        print('### ARGMAX ###')
        print(classification_report(y_test, y_pred_argmax, target_names=class_names))
        # visualize_fuzzy_partitions(fuzzy_sets)

        for i in range(0):
            sample = X_test[i]
            activations = visualize_rule_activations(sample, fuzzy_sets, resolved_rules)
            print(f"Top activated rules: {activations[:5]}")

            visualize_class_decision(sample, fuzzy_sets, resolved_rules, class_names)

        # visualize_rule_network(resolved_rules)