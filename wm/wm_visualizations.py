import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import skfuzzy as fuzz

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
