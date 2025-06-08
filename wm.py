import numpy as np
import skfuzzy as fuzz
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from visualizations import visualize_fuzzy_partitions, visualize_rule_activations, visualize_class_decision, visualize_rule_network

def create_fuzzy_partitions(data):
    """
    Create fuzzy partitions for the input data.

    Parameters:
    data (np.array): The input data.
    num_sets (int): Number of fuzzy sets to create for each feature.

    Returns:
    list of list of np.array: Fuzzy sets for each feature.
    """
    fuzzy_sets = []
    for i in range(data.shape[1]):
        universe = np.linspace(0, 1, 5)
        fuzzy_sets.append([
            fuzz.trimf(universe, [-1, 0, 0.25]),
            fuzz.trimf(universe, [0, 0.25, 0.5]),
            fuzz.trimf(universe, [0.25, 0.5, 0.75]),
            fuzz.trimf(universe, [0.5, 0.75, 1]),
            fuzz.trimf(universe, [0.75, 1, 1.25])
        ])
    return fuzzy_sets

def generate_rules(X, y, fs):
    """
    Generate fuzzy rules from the training data.

    Parameters:
    X (np.array): Training data features.
    y (np.array): Training data labels.
    fs (list of list of np.array): Fuzzy sets for each feature.

    Returns:
    list of tuple: Generated rules with antecedents and consequents.
    """
    rules = []
    for i, sample in enumerate(X):
        rule = []
        for j, feature in enumerate(sample):
            memberships = [fuzz.interp_membership(np.linspace(0, 1, len(fs[j][0])), fs[j][k], feature) for k in range(len(fs[j]))]
            best_match = np.argmax(memberships)
            rule.append(best_match)
        rules.append((tuple(rule), y[i]))
    return rules

def resolve_conflicts(rules):
    """
    Resolve conflicts in the generated rules.

    Parameters:
    rules (list of tuple): Generated rules with antecedents and consequents.

    Returns:
    dict: Resolved rules with unique antecedents and their most common consequents.
    """
    rule_dict = {}
    for antecedent, consequent in rules:
        if antecedent in rule_dict:
            rule_dict[antecedent].append(consequent)
        else:
            rule_dict[antecedent] = [consequent]

    resolved_rules = {}
    for antecedent, consequents in rule_dict.items():
        most_common = max(set(consequents), key=consequents.count)
        resolved_rules[antecedent] = most_common

    return resolved_rules

def classify_argmax(sample):
    """
    Classify a sample using the argmax method.

    Parameters:
    sample (list of float): The sample data point.

    Returns:
    int: Predicted class for the sample.
    """
    return np.argmax(sample)

def classify(sample, fuzzy_sets, rules):
    """
    Classify a sample using the fuzzy rules.

    Parameters:
    sample (list of float): The sample data point.
    fuzzy_sets (list of list of np.array): Fuzzy sets for each feature.
    rules (dict): Resolved rules with antecedents and consequents.

    Returns:
    int: Predicted class for the sample.
    """
    activations = []
    for antecedent, consequent in rules.items():
        activation = 1
        for i, feature in enumerate(sample):
            memberships = fuzz.interp_membership(np.linspace(0, 1, len(fuzzy_sets[i][0])), fuzzy_sets[i][antecedent[i]], feature)
            activation *= memberships
        activations.append((activation, consequent))
    return max(activations, key=lambda x: x[0])[1]

# 1. Adat betöltése
preview = np.load('.data\\validation_dataset.npy', allow_pickle=True)
np.random.seed(42)
np.random.shuffle(preview, )
X = np.asarray([x[0] for x in preview])
y = np.asarray([x[1] for x in preview])
class_names = np.asarray(['cytology', 'needle', 'regular', 'smear'])

# Bemeneti adatok normalizálása
X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

# Adatok szétválasztása
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Tesztelés
fuzzy_sets = create_fuzzy_partitions(X_train)
rules = generate_rules(X_train, y_train, fuzzy_sets)
resolved_rules = resolve_conflicts(rules)
y_pred_fuzzy = [classify(sample, fuzzy_sets, resolved_rules) for sample in X_test]
y_pred_argmax = [classify_argmax(sample) for sample in X_test]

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