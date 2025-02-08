import numpy as np
import skfuzzy as fuzz
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle
import matplotlib.pyplot as plt
import networkx as nx

def visualize_fuzzy_partitions(fuzzy_sets):
    """
    Visualize fuzzy partitions for each feature.

    Parameters:
    fuzzy_sets (list of list of np.array): List of fuzzy sets for each feature.
    """
    for i, fs in enumerate(fuzzy_sets):
        plt.figure()
        for f in fs:
            plt.plot(np.linspace(0, 1, len(f)), f)
        plt.title(f"Fuzzy Sets for Feature {i+1}")
        plt.xlabel("Normalized Feature Value")
        plt.ylabel("Membership Degree")
        plt.show()

def visualize_rule_activations(sample, fuzzy_sets, rules):
    """
    Visualize the activation levels of fuzzy rules for a given sample.

    Parameters:
    sample (list of float): The sample data point.
    fuzzy_sets (list of list of np.array): List of fuzzy sets for each feature.
    rules (dict): Dictionary of rules with antecedents as keys and consequents as values.

    Returns:
    list of tuple: Sorted list of rule activations and their corresponding consequents.
    """
    activations = []
    for antecedent, consequent in rules.items():
        activation = 1
        for i, feature in enumerate(sample):
            memberships = fuzz.interp_membership(np.linspace(0, 1, len(fuzzy_sets[i][0])), fuzzy_sets[i][antecedent[i]], feature)
            activation *= memberships
        activations.append((activation, consequent))
    
    activations = sorted(activations, key=lambda x: x[0], reverse=True)
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(activations)), [a[0] for a in activations])
    plt.xlabel("Rule Index")
    plt.ylabel("Activation Value")
    plt.title("Rule Activations for the Sample")
    plt.show()

    return activations

def visualize_class_decision(sample, fuzzy_sets, rules, class_names):
    """
    Visualize the aggregated activation values for each class based on fuzzy rules.

    Parameters:
    sample (list of float): The sample data point.
    fuzzy_sets (list of list of np.array): List of fuzzy sets for each feature.
    rules (dict): Dictionary of rules with antecedents as keys and consequents as values.
    class_names (list of str): List of class names.
    """
    class_activations = {cls: 0 for cls in class_names}
    for antecedent, consequent in rules.items():
        activation = 1
        for i, feature in enumerate(sample):
            memberships = fuzz.interp_membership(np.linspace(0, 1, len(fuzzy_sets[i][0])), fuzzy_sets[i][antecedent[i]], feature)
            activation *= memberships
        class_activations[class_names[consequent]] += activation
    
    plt.figure(figsize=(10, 6))
    plt.bar(class_activations.keys(), class_activations.values())
    plt.title("Class Activations")
    plt.ylabel("Aggregated Activation Value")
    plt.xlabel("Class")
    plt.show()

def visualize_rule_network(rules):
    """
    Visualize the network of fuzzy rules.

    Parameters:
    rules (dict): Dictionary of rules with antecedents as keys and consequents as values.
    """
    G = nx.DiGraph()
    for antecedent, consequent in rules.items():
        antecedent_str = " AND ".join([f"A{i}={val}" for i, val in enumerate(antecedent)])
        G.add_edge(antecedent_str, f"Class {consequent}")
    
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_size=3000, font_size=10, font_color='black', node_color='lightblue')
    plt.title("Fuzzy Rule Network")
    plt.show()


def save_sets_and_rules(fuzzy_sets, rules, filename="preview_fuzzy_rules.pkl"):
    with open(filename, "wb") as f:
        pickle.dump({"fuzzy_sets": fuzzy_sets, "rules": rules}, f)
    print("Model mentve:", filename)


def load_sets_and_rules(filename="preview_fuzzy_rules.pkl"):
    with open(filename, "rb") as f:
        data = pickle.load(f)
    print("Model betöltve:", filename)
    # TODO: save preview_fuzzy_rules.pkl as pure numpy arrays
    fuzzy_sets = np.stack([np.stack(feature_sets) for feature_sets in data["fuzzy_sets"]])
    antecedent_matrix = np.array(list(data['rules'].keys()))  # (N_rules, N_features) méretű mátrix
    consequent_array = np.array(list(data['rules'].values()))  # (N_rules,) méretű vektor
    return fuzzy_sets, antecedent_matrix, consequent_array


def create_fuzzy_partitions(data):
    """
    Create fuzzy partitions for the input data using numpy arrays.

    Parameters:
    data (np.array): The input data.

    Returns:
    np.array: A 3D numpy array containing fuzzy sets for each feature.
              Shape: (num_features, num_sets, len(universe))
    """
    num_features = data.shape[1]
    universe = np.linspace(0, 1, 5)

    fuzzy_sets = np.array([
        [
            fuzz.trimf(universe, [-1, 0, 0.25]),
            fuzz.trimf(universe, [0, 0.25, 0.5]),
            fuzz.trimf(universe, [0.25, 0.5, 0.75]),
            fuzz.trimf(universe, [0.5, 0.75, 1]),
            fuzz.trimf(universe, [0.75, 1, 1.25])
        ]
        for _ in range(num_features)
    ])

    return fuzzy_sets


def generate_rules(X, y, fs):
    """
    Generate fuzzy rules from the training data using numpy arrays.

    Parameters:
    X (np.array): Training data features.
    y (np.array): Training data labels.
    fs (np.array): Fuzzy sets for each feature (shape: num_features x num_sets x universe_length).

    Returns:
    np.array: Array of rules with antecedents and consequents.
              Shape: (num_samples, num_features + 1), where last column is the consequent.
    """
    num_samples, num_features = X.shape
    num_sets = fs.shape[1]

    universe = np.linspace(0, 1, fs.shape[2])
    memberships = np.array([
        [[fuzz.interp_membership(universe, fs[j, k], X[i, j]) for k in range(num_sets)]
         for j in range(num_features)]
        for i in range(num_samples)
    ])  # Shape: (num_samples, num_features, num_sets)

    best_matches = np.argmax(memberships, axis=2)  # Shape: (num_samples, num_features)

    rules = np.hstack((best_matches, y.reshape(-1, 1)))  # Shape: (num_samples, num_features + 1)

    return rules


import numpy as np

def resolve_conflicts(rules):
    """
    Resolve conflicts in the generated rules using numpy arrays.

    Parameters:
    rules (np.array): Generated rules with antecedents and consequents.
                      Shape: (num_samples, num_features + 1)

    Returns:
    np.array: Resolved rules as a structured numpy array.
              Shape: (num_unique_rules, num_features + 1)
    """
    antecedents = rules[:, :-1]
    consequents = rules[:, -1]

    unique_antecedents, indices = np.unique(antecedents, axis=0, return_inverse=True)

    resolved_consequents = np.zeros(len(unique_antecedents), dtype=int)

    for i, unique in enumerate(unique_antecedents):
        matching_indices = np.where(indices == i)[0]
        corresponding_consequents = consequents[matching_indices]

        unique_vals, counts = np.unique(corresponding_consequents, return_counts=True)
        resolved_consequents[i] = unique_vals[np.argmax(counts)]

    resolved_rules = np.hstack((unique_antecedents, resolved_consequents.reshape(-1, 1)))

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

def classify(sample: np.ndarray, fs: np.ndarray, rules: np.ndarray) -> int:
    """
    Classify a sample using the fuzzy rules.

    Parameters:
    sample (np.ndarray): The sample data point.
    fs (np.ndarray): Fuzzy sets for each feature.
    rules (np.ndarray): Resolved rules with antecedents and consequents.

    Returns:
    int: Predicted class for the sample.
    """
    antecedent_matrix = rules[:, :-1]
    consequent_array = rules[:, -1]

    memberships = np.array([
        [
            fuzz.interp_membership(np.linspace(0, 1, len(fs[0, 0])), fs[i, antecedent[i]], sample[i])
            for i in range(sample.shape[0])
        ]
        for antecedent in antecedent_matrix
    ])
    activations = np.prod(memberships, axis=1)
    return consequent_array[np.argmax(activations)]

def classify_(sample: list[float], fuzzy_sets: list[list[np.ndarray]], rules: dict[tuple[int, ...], int]) -> int:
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

if __name__ == '__main__':
    # 1. Adat betöltése
    if False:
        iris = load_iris()
        X = iris.data
        y = iris.target
        class_names = iris.target_names
    else:
        preview = np.load('validation_dataset.npy', allow_pickle=True)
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