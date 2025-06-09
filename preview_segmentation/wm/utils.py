import numpy as np
import skfuzzy as fuzz
import pickle
import matplotlib.pyplot as plt
import networkx as nx
from copy import deepcopy
import random
from tqdm import trange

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


def save_sets_and_rules(fuzzy_sets: np.ndarray, fuzzy_rules: np.ndarray, filename="preview_fuzzy_rules.pkl"):
    """
    Save fuzzy sets and rules to a file.

    Parameters:
    fuzzy_sets (np.ndarray): The fuzzy sets to save.
    fuzzy_rules (np.ndarray): The fuzzy rules to save.
    filename (str): The filename to save the data to.
    """
    data = {
        "fuzzy_sets": fuzzy_sets,
        "fuzzy_rules": fuzzy_rules
    }
    with open(filename, "wb") as f:
        pickle.dump(data, f)
    print(f"Data saved to {filename}")

def load_sets_and_rules(filename="preview_fuzzy_rules.pkl"):
    """
    Load fuzzy sets and rules from a pickle file.

    Args:
        filename (str): The name of the pickle file to load. Defaults to "preview_fuzzy_rules.pkl".

    Returns:
        tuple: A tuple containing:
            - fuzzy_sets (dict): The fuzzy sets loaded from the file.
            - fuzzy_rules (numpy.ndarray): The fuzzy rules loaded from the file, with shape (N_rules, N_features + 1).
              The last column (-1) represents the consequent.
    """
    with open(filename, "rb") as f:
        data = pickle.load(f)
    print("Model betöltve:", filename)
    fuzzy_sets = data["fuzzy_sets"]
    fuzzy_rules = data["fuzzy_rules"]  # Shape: (N_rules, N_features + 1); -1: consequent
    return fuzzy_sets, fuzzy_rules


def create_fuzzy_partitions(data):
    """
    Create fuzzy partitions for the given data.
    This function generates fuzzy sets for each feature in the input data.
    Each fuzzy set is represented by a list of intervals that define the
    membership functions for fuzzy logic.

    Parameters:
    data (numpy.ndarray): A 2D array where each column represents a feature.

    Returns:
    numpy.ndarray: A 3D array where each element is a list of intervals
                   representing the fuzzy sets for each feature.
    """

    num_features = data.shape[1]

    fuzzy_sets = np.array([
        [
            [0, 0, 0.25],
            [0, 0.25, 0.5],
            [0.25, 0.5, 0.75],
            [0.5, 0.75, 1],
            [0.75, 1, 1]
        ]
        for _ in range(num_features)
    ])

    return fuzzy_sets


def triangular_membership(x: np.ndarray | float, fuzzy_set: np.ndarray) -> np.ndarray:
    """
    Calculate the triangular membership value for a given input.
    The triangular membership function is defined by three parameters (a, b, c)
    which represent the lower limit, peak, and upper limit of the triangle, respectively.

    Parameters:
    x (np.ndarray | float): The input value(s) for which to calculate the membership value(s).
    fuzzy_set (np.ndarray): The fuzzy set parameters (a, b, c) for the triangular membership function.

    Returns:
    np.ndarray: The membership value(s) for the input value(s).
    """
    try:
        a, b, c = fuzzy_set[0], fuzzy_set[1], fuzzy_set[2]
    except ValueError:
        raise ValueError("Fuzzy set must have three values: a, b, and c.")

    if b == a and c != b:
        return np.maximum(0, (c - x) / (c - b))
    elif b == c and a != b:
        return np.maximum(0, (x - a) / (b - a))
    elif a < b < c:
        return np.maximum(0, np.minimum((x - a) / (b - a), (c - x) / (c - b)))
    else:
        raise ValueError("Invalid fuzzy set: a, b, and c must be distinct values.")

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

    memberships = np.array([
        [[triangular_membership(X[i, j], fs[j, k]) for k in range(num_sets)]
         for j in range(num_features)]
        for i in range(num_samples)
    ])  # Shape: (num_samples, num_features, num_sets)

    best_matches = np.argmax(memberships, axis=2)  # Shape: (num_samples, num_features)

    rules = np.hstack((best_matches, y.reshape(-1, 1)))  # Shape: (num_samples, num_features + 1)

    return rules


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

def classify_by_threshold(sample, mean_threshold, std_threshold):
    return int(sample[0] > mean_threshold and sample[1] < std_threshold)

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
    mask = np.zeros_like((), dtype=int)
    antecedent_matrix = rules[:, :-1]
    consequent_array = rules[:, -1]

    memberships = np.array([
        [
            triangular_membership(
                sample[..., i],
                fs[i, antecedent[i]]
            )
            for i in range(sample.shape[-1])
        ]
        for antecedent in antecedent_matrix
    ])

    new_axes = list(range(memberships.ndim))[2:] + [0, 1]  # Move the first two axes to the end
    memberships_transposed = np.transpose(memberships, new_axes)
    activations = np.prod(memberships_transposed, axis=-1)  # Shape: (sample.shape, num_rules)

    indices = np.argmax(activations, axis=-1)
    mask = consequent_array[indices]  # (1024, 512) alakú lesz

    return mask[..., np.newaxis]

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


def generate_candidate_rules(X, y, fs):
    """
    Generate candidate rules (Wang-Mendel style).
    """
    return generate_rules(X, y, fs)


def group_rules_by_antecedents(candidate_rules):
    """
    Group rules by their antecedent (input fuzzy combination).
    Returns a dict: {antecedent_tuple: [list_of_possible_consequents]}
    """
    rule_dict = {}
    for rule in candidate_rules:
        antecedent = tuple(rule[:-1])
        consequent = rule[-1]
        if antecedent not in rule_dict:
            rule_dict[antecedent] = []
        rule_dict[antecedent].append(consequent)
    return rule_dict


def initialize_rule_combination(rule_groups):
    """
    Randomly choose one consequent per antecedent group.
    """
    return {
        antecedent: random.choice(consequents)
        for antecedent, consequents in rule_groups.items()
    }


def compute_mse(X, y, fs, rule_set):
    """
    Compute the mean squared error of a rule set.
    """
    predictions = []
    for sample in X:
        pred = classify_(sample, fs, rule_set)
        predictions.append(pred)
    predictions = np.array(predictions)
    return np.mean((predictions - y) ** 2)


def generate_neighbor(rule_set, rule_groups):
    """
    Generate a neighboring rule set by randomly changing one consequent.
    """
    new_rules = deepcopy(rule_set)
    chosen_ant = random.choice(list(rule_groups.keys()))
    current_cons = new_rules[chosen_ant]
    alternatives = [c for c in rule_groups[chosen_ant] if c != current_cons]
    if alternatives:
        new_rules[chosen_ant] = random.choice(alternatives)
    return new_rules


def cor_wm(X, y, fs, max_iter=500, T_init=1.0, alpha=0.95):
    """
    COR-WM algorithm: Cooperative rule optimization based on Simulated Annealing.

    Parameters:
        X (np.ndarray): Input data.
        y (np.ndarray): Labels.
        fs (np.ndarray): Fuzzy sets.
        max_iter (int): Max number of iterations.
        T_init (float): Initial temperature.
        alpha (float): Cooling rate.

    Returns:
        dict: Optimized fuzzy rule base (antecedent tuple -> consequent).
    """
    candidate_rules = generate_candidate_rules(X, y, fs)
    rule_groups = group_rules_by_antecedents(candidate_rules)

    current_solution = initialize_rule_combination(rule_groups)
    current_cost = compute_mse(X, y, fs, current_solution)

    best_solution = deepcopy(current_solution)
    best_cost = current_cost

    T = T_init
    for iteration in trange(max_iter, desc="COR-WM Optimization"):
        # TODO: Add early stopping condition based on cost improvement
        neighbor = generate_neighbor(current_solution, rule_groups)
        neighbor_cost = compute_mse(X, y, fs, neighbor)

        if neighbor_cost < current_cost or random.random() < np.exp((current_cost - neighbor_cost) / T):
            current_solution = neighbor
            current_cost = neighbor_cost
            if current_cost < best_cost:
                best_solution = deepcopy(current_solution)
                best_cost = current_cost

        T *= alpha

    return best_solution

def classify_from_dict_rules(sample: list[float], fuzzy_sets: list[list[np.ndarray]], rules: dict[tuple[int, ...], int]) -> int:
    """
    Classify a sample using a fuzzy rule base represented as a dictionary.

    Parameters:
    sample (list of float): The input sample (normalized).
    fuzzy_sets (list of list of np.array]): Fuzzy sets for each feature.
    rules (dict): Dictionary of rules (antecedent tuple -> consequent class).

    Returns:
    int: Predicted class for the sample.
    """
    # TODO: Replace with numpy arrays for performance
    activations = []

    for antecedent, consequent in rules.items():
        activation = 1.0
        for i, feature_value in enumerate(sample):
            fs = fuzzy_sets[i][antecedent[i]]
            membership = fuzz.interp_membership(np.linspace(0, 1, len(fs)), fs, feature_value)
            activation *= membership
        activations.append((activation, consequent))

    if not activations:
        return 0  # fallback class if no rules match

    best = max(activations, key=lambda x: x[0])
    return best[1]
