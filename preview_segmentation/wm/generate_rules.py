import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from preview_segmentation.wm.utils import (
    create_fuzzy_partitions, generate_rules, resolve_conflicts, classify, save_sets_and_rules,
    visualize_fuzzy_partitions, visualize_rule_activations, visualize_class_decision, visualize_rule_network,
    classify_by_threshold, cor_wm, classify_from_dict_rules
)

def cor_wang_mendel(X_train, y_train):
    """
    Applies the COR-WM method to generate cooperative fuzzy rules using simulated annealing.

    Parameters:
    X_train (array-like): Input features.
    y_train (array-like): Target values.

    Returns:
    tuple: fuzzy_sets (np.ndarray), rule_dict (dict)
    """
    fuzzy_sets = create_fuzzy_partitions(X_train)
    rule_dict = cor_wm(X_train, y_train, fuzzy_sets)
    return fuzzy_sets, rule_dict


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

def run():
    """
    Executes the workflow for loading a preview dataset, normalizing features, splitting data,
    generating fuzzy rules using the Wang-Mendel algorithm, saving the fuzzy sets and rules,
    and evaluating classification performance.
    Steps performed:
    1. Loads a pickled dataset containing feature-label pairs.
    2. Shuffles and normalizes the feature data.
    3. Splits the data into training and test sets.
    4. Generates fuzzy sets and rules from the training data using the Wang-Mendel algorithm.
    5. Saves the generated fuzzy sets and rules.
    6. If evaluation is enabled:
        - Classifies the test set using both fuzzy inference and a threshold-based method.
        - Prints classification reports for both methods.
        - Visualizes fuzzy partitions.
        - Optionally visualizes rule activations and class decisions for test samples.
    Note:
        - The dataset path and random seed are hardcoded.
    """
    preview_dataset = pickle.load(open(r'D:\repos\preview-segmentation\dataset\edge_masks\edge_dataset_6.pkl', 'rb'))
    evaluate = True
    save_sets_and_rules_flag = True
    mean_threshold, std_threshold = 0.3, 1
    method = 'wm'

    np.random.seed(42)
    np.random.shuffle(preview_dataset, )
    X = np.asarray([x[:2] for x in preview_dataset])
    y = np.asarray([int(x[-1].item()) for x in preview_dataset])
    class_names = np.asarray(['background', 'tissue'])

    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    if method == 'wm':
        fuzzy_sets, resolved_rules = wang_mendel(X_train, y_train)
    elif method == 'cor':
        fuzzy_sets, resolved_rules = cor_wang_mendel(X_train, y_train)
    else:
        raise ValueError("Invalid method. Use 'wm' or 'cor'.")

    print(f'First five rules are: {resolved_rules[:5]}')

    if save_sets_and_rules_flag:
        save_sets_and_rules(fuzzy_sets, resolved_rules)

    if evaluate:
        if method == 'wm':
            y_pred_fuzzy = [classify(sample, fuzzy_sets, resolved_rules) for sample in X_test]
        elif method == 'cor':
            y_pred_fuzzy = [classify_from_dict_rules(sample, fuzzy_sets, resolved_rules) for sample in X_test]
        else:
            raise ValueError("Invalid method. Use 'wm' or 'cor'.")

        y_pred_argmax = [classify_by_threshold(sample, mean_threshold, std_threshold) for sample in X_test]

        print('### FUZZY ###')
        print(classification_report(y_test, y_pred_fuzzy, target_names=class_names))

        print('### ARGMAX ###')
        print(classification_report(y_test, y_pred_argmax, target_names=class_names))
        visualize_fuzzy_partitions(fuzzy_sets)

        for i in range(0):
            sample = X_test[i]
            activations = visualize_rule_activations(sample, fuzzy_sets, resolved_rules)
            print(f"Top activated rules: {activations[:5]}")

            visualize_class_decision(sample, fuzzy_sets, resolved_rules, class_names)

        # visualize_rule_network(resolved_rules)

if __name__ == '__main__':
    run()