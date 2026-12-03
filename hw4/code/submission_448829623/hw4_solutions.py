from pathlib import Path
import sys

local_packages = Path(__file__).resolve().parent / ".hw4_deps"
if local_packages.is_dir():
    sys.path.insert(0, str(local_packages))

import csv
import heapq
import json
import random
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import mmread
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from node2vec import Node2Vec

SEED = 18755
DATA = Path("HW4_export/Network Files")
FIG = Path("figures")


# BEGIN load_food
def load_graph_from_edgelist(path):
    G = nx.read_edgelist(path, delimiter=",", nodetype=str)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def load_node_names(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        return {node: name for _, name, node in rows}
# END load_food


# BEGIN summary
def graph_summary(G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    return {"N": n, "M": m, "average_degree": 2*m/n,
            "density": nx.density(G),
            "average_clustering": nx.average_clustering(G)}
# END summary


def save_plot(name):
    plt.tight_layout()
    plt.savefig(FIG / (name + ".pdf"), bbox_inches="tight")
    plt.close()


def learn_node2vec_embeddings(G, dimensions=64, walk_length=20,
                             num_walks=10, p=0.5, q=2, window=10,
                             min_count=1, workers=4):
    n2v = Node2Vec(G, dimensions=dimensions, walk_length=walk_length,
                  num_walks=num_walks, p=p, q=q, workers=workers,
                  quiet=True, seed=SEED)
    model = n2v.fit(window=window, min_count=min_count, seed=SEED)
    nodes = list(G.nodes())
    X = np.vstack([model.wv[str(node)] for node in nodes])
    return nodes, X


def cluster_embeddings_kmeans(X, n_clusters):
    Xs = StandardScaler().fit_transform(X)
    return KMeans(n_clusters=n_clusters, n_init=10,
                  random_state=SEED).fit_predict(Xs)


def plot_network_clusters(G, nodes, labels, title=None):
    from matplotlib.patches import Patch
    pos = nx.spring_layout(G, seed=SEED, k=0.3, iterations=50)
    node_labels = dict(zip(nodes, labels))
    cmap = plt.get_cmap("tab10", len(set(labels)))
    plt.figure(figsize=(8, 5))
    nx.draw_networkx_edges(G, pos, edge_color="gray", width=0.3, alpha=0.4)
    nx.draw_networkx_nodes(G, pos, node_size=14, cmap=cmap,
                           node_color=[node_labels[v] for v in G])
    plt.legend(handles=[Patch(color=cmap(i), label=str(i))
                        for i in range(len(set(labels)))], fontsize=8)
    plt.title(title)
    plt.axis("off")


# BEGIN attacks
def simulate_random_attack(G, attack_fraction):
    H = G.copy()
    n = G.number_of_nodes()
    H.remove_nodes_from(random.sample(list(G), int(n*attack_fraction)))
    largest = max(map(len, nx.connected_components(H)), default=0)
    return largest/n


def simulate_targeted_attack(G, attack_fraction):
    H = G.copy()
    n = G.number_of_nodes()
    order = sorted(G, key=G.degree, reverse=True)
    H.remove_nodes_from(order[:int(n*attack_fraction)])
    largest = max(map(len, nx.connected_components(H)), default=0)
    return largest/n
# END attacks


# BEGIN improvement
def improve_robustness(G, mod_threshold=10000):
    H = G.copy()
    rng = random.Random(SEED)
    heap = [(H.degree(v), rng.random(), v) for v in H]
    heapq.heapify(heap)
    for _ in range(min(mod_threshold, 10000)):
        du, _, u = heapq.heappop(heap)
        skipped = []
        while heap:
            item = heapq.heappop(heap)
            dv, _, v = item
            if not H.has_edge(u, v):
                break
            skipped.append(item)
        else:
            heapq.heappush(heap, (du, rng.random(), u))
            for item in skipped:
                heapq.heappush(heap, item)
            break
        H.add_edge(u, v)
        for item in skipped:
            heapq.heappush(heap, item)
        heapq.heappush(heap, (du+1, rng.random(), u))
        heapq.heappush(heap, (dv+1, rng.random(), v))
    return H
# END improvement


# BEGIN sir
def simulate_sir(n, beta, gamma):
    S, I, R = n-1, 1, 0
    history = {"s": [S/n], "x": [I/n], "r": [R/n]}
    while I:
        infection_prob = -np.expm1(I*np.log1p(-beta/(n-1)))
        new_infected = np.random.binomial(S, infection_prob)
        new_recovered = np.random.binomial(I, gamma)
        S -= new_infected
        I += new_infected-new_recovered
        R += new_recovered
        history["s"].append(S/n)
        history["x"].append(I/n)
        history["r"].append(R/n)
    return history
# END sir


def main():
    FIG.mkdir(exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    results = {}

    # BEGIN food_setup
    G = load_graph_from_edgelist(DATA / "fb-pages-food.edges")
    node_names = load_node_names(DATA / "fb-pages-food.nodes")
    print(G.number_of_nodes(), G.number_of_edges())
    print(node_names["100"], node_names["200"])
    print(graph_summary(G))
    # END food_setup
    results["food_summary"] = graph_summary(G)
    results["names"] = {v: node_names[v] for v in ["100", "200", "609", "48", "491"]}

    # BEGIN degree_plot
    degrees = np.array([d for _, d in G.degree()])
    plt.figure(figsize=(6, 3.5))
    plt.hist(degrees, bins=np.arange(degrees.max()+2)-0.5,
             density=True, edgecolor="black")
    plt.xlabel("Degree")
    plt.ylabel("Fraction of nodes")
    # END degree_plot
    save_plot("degree_distribution")

    # BEGIN highlight
    pos = nx.spring_layout(G, seed=18755, k=0.3, iterations=50)
    plt.figure(figsize=(8, 5))
    nx.draw(G, pos, node_size=20, node_color="lightblue",
            edge_color="gray", width=0.5, alpha=0.6)
    for node in ["609", "48", "491"]:
        nx.draw_networkx_nodes(G, pos, nodelist=[node],
                               node_color="red", node_size=90)
        x, y = pos[node]
        plt.text(x+0.02, y+0.02, node, fontsize=11,
                 bbox=dict(facecolor="white", alpha=0.8, pad=1))
    plt.axis("off")
    # END highlight
    save_plot("highlighted_network")

    print("Learning baseline embeddings", flush=True)
    nodes, X = learn_node2vec_embeddings(G)
    # BEGIN embedding_analysis
    print(X.shape)
    index = {v: i for i, v in enumerate(nodes)}
    pairs = [("609", "48"), ("609", "491"), ("48", "491")]
    dot_products = {f"{a},{b}": float(X[index[a]] @ X[index[b]])
                    for a, b in pairs}
    print(dot_products)
    print("Highest:", max(dot_products, key=dot_products.get))
    # END embedding_analysis
    results["dot_products"] = dot_products

    # BEGIN cluster_run
    labels = cluster_embeddings_kmeans(X, n_clusters=8)
    plot_network_clusters(G, nodes, labels, "8 Node2Vec clusters")
    # END cluster_run
    save_plot("baseline_clusters")
    # BEGIN sample_names
    samples = {}
    for c in range(8):
        members = [v for v, label in zip(nodes, labels) if label == c]
        samples[c] = [node_names[v] for v in members[:10]]
        print(c, samples[c])
    # END sample_names
    results["cluster_samples"] = samples

    # BEGIN pq_comparison
    for p, q in [(4, 4), (4, 0.25)]:
        nodes_pq, X_pq = learn_node2vec_embeddings(
            G, dimensions=64, walk_length=30, num_walks=30,
            p=p, q=q, window=10, min_count=5, workers=4)
        labels_pq = cluster_embeddings_kmeans(X_pq, n_clusters=8)
        plot_network_clusters(G, nodes_pq, labels_pq,
                              f"p={p}, q={q}")
        save_plot(f"clusters_q{q}")
    # END pq_comparison

    print("Power grid experiments", flush=True)
    grid = nx.Graph(mmread(DATA / "power-US-Grid.mtx"))
    grid = grid.subgraph(max(nx.connected_components(grid), key=len)).copy()
    results["grid_size"] = [grid.number_of_nodes(), grid.number_of_edges()]
    # BEGIN attack_experiments
    random.seed(SEED)
    fractions = np.linspace(0, 0.5, 21)
    random_sizes = [np.mean([simulate_random_attack(grid, f)
                            for _ in range(100)]) for f in fractions]
    targeted_sizes = [simulate_targeted_attack(grid, f) for f in fractions]
    plt.figure(figsize=(6, 3.5))
    plt.plot(fractions, random_sizes, "o-", label="Random (100-run mean)")
    plt.plot(fractions, targeted_sizes, "s-", label="Targeted")
    plt.xlabel("Fraction of nodes removed")
    plt.ylabel("Largest component / original nodes")
    plt.legend()
    # END attack_experiments
    save_plot("random_vs_targeted")
    results["random_sizes"] = list(map(float, random_sizes))
    results["targeted_sizes"] = targeted_sizes

    # BEGIN improvement_experiments
    improved = improve_robustness(grid)
    modifications = improved.number_of_edges()-grid.number_of_edges()
    assert modifications <= 10000
    print("Added edges:", modifications)
    fractions = np.linspace(0, 1, 51)
    original_sizes = [simulate_targeted_attack(grid, f) for f in fractions]
    improved_sizes = [simulate_targeted_attack(improved, f) for f in fractions]
    critical_original = next(f for f, s in zip(fractions, original_sizes)
                             if s < 0.01)
    critical_improved = next(f for f, s in zip(fractions, improved_sizes)
                             if s < 0.01)
    print("Critical fractions:", critical_original, critical_improved)
    plt.figure(figsize=(6, 3.5))
    plt.plot(fractions, original_sizes, label="Original")
    plt.plot(fractions, improved_sizes, label="Improved")
    plt.xlabel("Fraction of nodes removed (targeted)")
    plt.ylabel("Largest component / original nodes")
    plt.legend()
    # END improvement_experiments
    save_plot("improved_robustness")
    assert critical_improved >= 0.66
    results["modifications"] = modifications
    results["critical"] = [float(critical_original), float(critical_improved)]

    print("SIR experiments", flush=True)
    # BEGIN sir_plot
    np.random.seed(SEED)
    history = simulate_sir(1000, beta=0.5, gamma=0.1)
    plt.figure(figsize=(6, 3.5))
    for state in ["s", "x", "r"]:
        plt.plot(history[state], label=state+"(t)")
    plt.xlabel("Round t")
    plt.ylabel("Fraction of population")
    plt.legend()
    # END sir_plot
    save_plot("sir_trajectory")
    results["sir_final"] = history["r"][-1]
    # BEGIN gamma_experiments
    gamma_values = np.arange(0.05, 1.0, 0.05)
    means = [np.mean([simulate_sir(1000, 0.5, gamma)["r"][-1]
                      for _ in range(100)]) for gamma in gamma_values]
    plt.figure(figsize=(6, 3.5))
    plt.plot(gamma_values, means, "o-")
    plt.xlabel("Recovery probability gamma")
    plt.ylabel("Mean final recovered fraction (100 runs)")
    # END gamma_experiments
    save_plot("sir_gamma")
    results["gamma_means"] = list(map(float, means))
    Path("hw4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
