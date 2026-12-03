# %% [markdown]
# # Fall 2025 - Homework 4 Questions
# 
# This homework covers:
# 1. **Problem 1**: Graph Embeddings & Community Discovery with Node2Vec (Facebook Pages - Food network)
# 2. **Problem 2**: Network Robustness Analysis on US Power Grid
# 3. **Problem 3**: SIR Model over a Fully-Mixed Population
# 
# > **Note**: Edit only where you see `# === STUDENT TODO ===`.  
# > You may run the other cells as-is.
# 

# %% [markdown]
# ## Problem 1: Graph Embeddings & Community Discovery with Node2Vec (fb-pages-food)
# 
# **Goal.** In this problem, you'll work with the *Facebook Pages - Food* network and:
# 1) Load and analyze the network structure.  
# 2) Use Node2Vec to learn node embeddings from the network.  
# 3) Apply clustering to the node embeddings to discover communities.  
# 4) Visualize and interpret the discovered communities.

# %% [markdown]
# ### Imports & Global Settings

# %%
# NOTE: I changed the pip install line to match the one posted by Dr. Yagan on Piazza.
#%pip install networkx==3.2.1 node2vec==0.5.0 scikit-learn==1.5.2 matplotlib==3.10.0 umap-learn==0.5.6

import os, math, random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import csv


from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from node2vec import Node2Vec

# plotting defaults
plt.rcParams['figure.figsize'] = (10,6)
plt.rcParams['axes.grid'] = True
random.seed(18755); np.random.seed(18755)

# %% [markdown]
# ### 1.1) Data: fb-pages-food
# 
# **Use the data** from Canvas:  
# - fb-pages-food.edges : comma separated edge list (node_id,node_id)
# - fb-pages-food.nodes : comma separated node list containing facebook id, name of the page, and node id (facebook-id,name,node_id)
# 
# Make sure that the edge list file in this project folder and set its path below.

# %%
# Set the relative path to the edge list file you downloaded, e.g., "fb-pages-food.edges" or similar.
EDGE_LIST_PATH = "fb-pages-food.edges"  # change if your filename differs
NODES_LIST_PATH = "fb-pages-food.nodes"  # for node names

# Functions to load the graph and node names
def load_graph_from_edgelist(path):
    G = nx.Graph()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            u, v = line.strip().split(",")
            G.add_edge(u, v)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G

def load_node_names(path):
    node_names = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            fb_id, name, node_id = row
            node_names[node_id] = name
    return node_names

# %% [markdown]
# ### === STUDENT TODO ===
# 1) Load the graph from the edge list file using the function `load_graph_from_edgelist(path)`
# 2) Print the number of nodes and edges in the graph to check your result (|N|=620, |M|=2091)
# 3) Get the name of the facebook pages from the node list file using the function `load_node_names(path)`.
# 4) Print the names of the nodes 100 and 200

# %%
### IMPLEMENT YOUR CODE HERE

G = load_graph_from_edgelist(EDGE_LIST_PATH)

print(f"Number of nodes (|N|): {G.number_of_nodes()}")
print(f"Number of edges (|M|): {G.number_of_edges()}")

node_names = load_node_names(NODES_LIST_PATH)

print(f"Node 100 name: {node_names['100']}")
print(f"Node 200 name: {node_names['200']}")

# %% [markdown]
# ### 1.2) Preliminary Analysis: Graph Statistics & Visualization
# 
# ### === STUDENT TODO ===
# 1) Complete the `graph_summary(G)` function to obtain the number of nodes,edges in the graph, average degree, density, average clustering coefficient. Then print the summary.
# 2) Plot the degree distribution

# %%
def graph_summary(G: nx.Graph):
    n = G.number_of_nodes()
### IMPLEMENT YOUR CODE HERE
    m = G.number_of_edges()
    avg_degree = (2 * m) / n if n > 0 else 0.0
    density = nx.density(G)
    avg_clustering = nx.average_clustering(G)

    summary = {
        'N': n,
        'M': m,
        'average_degree': avg_degree,
        'density': density,
        'average_clustering': avg_clustering
    }
    return summary

# Print the summary
### IMPLEMENT YOUR CODE HERE
summary = graph_summary(G)
for key, val in summary.items():
    print(f"{key}: {val}")


# Plot the degree distribution
### IMPLEMENT YOUR CODE HERE
degrees = [d for _, d in G.degree()]

degree_counts = pd.Series(degrees).value_counts().sort_index()
k_vals = degree_counts.index.values
p_k = degree_counts.values / len(degrees)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Linear
axes[0].bar(k_vals, p_k, width=0.8)
axes[0].set_xlabel("Degree (k)")
axes[0].set_ylabel("Fraction of Nodes P(k)")
axes[0].set_title("Degree Distribution (Linear Scale)")

# Log-log
axes[1].scatter(k_vals, p_k)
axes[1].set_xscale('log')
axes[1].set_yscale('log')
axes[1].set_xlabel("Degree (k) [log scale]")
axes[1].set_ylabel("Fraction of Nodes P(k) [log scale]")
axes[1].set_title("Degree Distribution (Log-Log Scale)")

plt.suptitle("Facebook Pages - Food Network Degree Distribution")
plt.tight_layout()
plt.savefig("Q1.2.png")

# %% [markdown]
# ### 1.3) Network Visualization
# 
# ### === STUDENT TODO ===
# 1) Current visualization function below works as is but we want to highliht the nodes that are given in the `hihlight_nodes` list. Modify the function so that you will be able to see the nodes with id's 609, 48, and 491. (Hint: You can use function `nx.draw_networkx_nodes(G, pos, nodelist=[node])` for highlighting the nodes and `plt.text()` to annotate the node ids in the plot.)
# 2) Which of the two nodes among the list are likely to be in the same community? (Just give the short answer below.)
# 
# Nodes 48 (McDonald's) and 491 (McDonald's República Dominicana) are likely to be in the same community.

# %%
# Visualize the network using spring layout
# Highlight specific nodes of interest
highlight_nodes = ['609', '48', '491']

plt.figure(figsize=(14, 10))
pos = nx.spring_layout(G, seed=18755, k=0.3, iterations=50)

# Draw the entire network
nx.draw(G, pos, node_size=20, node_color='lightblue',
        edge_color='gray', width=0.5, alpha=0.6,
        with_labels=False)


# Implement the code below to highlight the nodes with id's 609, 48, and 491.
### IMPLEMENT YOUR CODE HERE
highlight_colors = ['crimson', 'darkorange', 'limegreen']

for node, color in zip(highlight_nodes, highlight_colors):
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=[node],
        node_size=220,
        node_color=color,
        edgecolors='black',
        linewidths=1.5
    )
    x, y = pos[node]
    plt.text(
        x + 0.025, y + 0.025,
        s=f"ID: {node}",
        fontsize=11,
        fontweight='bold',
        color='black',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=color, alpha=0.9)
    )

plt.title("Facebook Pages - Food Network Visualization")
plt.axis('off')
plt.tight_layout()
plt.savefig("Q1.3.png")
plt.show()

# %% [markdown]
# ### 1.4) Node2Vec Embeddings

# %%
# DO NOT MODIFY THIS CELL
# Function to learn node2vec embeddings, input is a networkx graph and output is a list of nodes and their embeddings
def learn_node2vec_embeddings(G: nx.Graph,
                              dimensions=64,
                              walk_length=20,
                              num_walks=10,
                              p=1.0, q=1.0,
                              window=10,
                              min_count=1,
                              workers=4):
    # Node2Vec from the 'node2vec' package (Gensim under the hood)
    n2v = Node2Vec(G, dimensions=dimensions, walk_length=walk_length,
                   num_walks=num_walks, p=p, q=q, workers=workers, quiet=True)
    model = n2v.fit(window=window, min_count=min_count)
    # map node -> embedding vector
    nodes = list(G.nodes())
    X = np.vstack([model.wv[str(node)] if str(node) in model.wv else model.wv[node] for node in nodes])
    return nodes, X

nodes, X = learn_node2vec_embeddings(G,dimensions=64, walk_length=20, num_walks=10, p=0.5, q=2, window=10, min_count=1, workers=4)

# %% [markdown]
# ### 1.4.1) Analyze Embeddings
# 
# 1) Print the shape of the embedding matrix X. What do the rows and columns stand for? (Just give the short answer below.)
# 
# The 620 rows correspond to the individual nodes (Facebook pages) in the network, and the 64 columns represent the 64 embedding dimensions learned for each node.
# 
# 2) Examine the embeddings of the three highlighted nodes (609, 48, 491) to understand what the embeddings capture. Compute the pairwise dot product of embeddings of the three highlighted nodes. Which pair has the highest dot product? 
# 
# Nodes 48 (McDonald's) and 491 (McDonald's República Dominicana) have the highest dot product at 9.5146 (compared to 4.6470 for (609, 48) and 4.7078 for (609, 491)).
# 
# 3) What is the reason that we see the highest dot product for this pair? Explain your reasoning in 1-2 sentences.
# 
# Because nodes 48 and 491 belong to the same local community (McDonald's), local random walks (q=2) frequently visit both together.
# 

# %%
# Print the shape of X
### IMPLEMENT YOUR CODE HERE
print(f"Shape of X: {X.shape}")

highlight_nodes = ['609', '48', '491']
# Analyze the dot product of embeddings of the three highlighted nodes, find the pair with the highest dot product.
### IMPLEMENT YOUR CODE HERE
node_to_idx = {node: idx for idx, node in enumerate(nodes)}
pairs = [('609', '48'), ('609', '491'), ('48', '491')]

dot_products = {}
for u, v in pairs:
    dot_val = np.dot(X[node_to_idx[u]], X[node_to_idx[v]])
    dot_products[(u, v)] = dot_val
    print(f"Dot product ({u} [{node_names[u]}], {v} [{node_names[v]}]): {dot_val:.4f}")

best_pair = max(dot_products, key=dot_products.get)
print(f"\nPair with highest dot product: {best_pair} ({dot_products[best_pair]:.4f})")

# %% [markdown]
# ### 1.5) Clustering the Embeddings

# %%
# DO NOT MODIFY THIS CELL


# Function to cluster the embeddings using k-means.
# Inputs are a matrix of embeddings and the number of clusters.
# Output is a list of cluster assignments for each node.
def cluster_embeddings_kmeans(X, n_clusters):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=18755)
    labels = km.fit_predict(Xs)
    return labels

# Function to visualize the network with nodes colored by cluster assignments.
# Inputs are the graph, the list of nodes, the list of cluster assignments, and the title of the plot.
# Output is a plot of the network with nodes colored by cluster assignments.
def plot_network_clusters(G, nodes, labels, title=None, figsize=(14, 10)):
    import matplotlib.cm as cm
    from matplotlib.patches import Patch
    
    num_clusters = len(set(labels))
    plt.figure(figsize=figsize)
    pos = nx.spring_layout(G, seed=18755, k=0.3, iterations=50)
    
    # Map nodes to labels
    node_to_label = {nodes[i]: labels[i] for i in range(len(nodes))}
    node_colors = [node_to_label.get(node, 0) for node in G.nodes()]
    cmap = cm.get_cmap('tab10', num_clusters)
    
    nx.draw(G, pos, node_size=30, node_color=node_colors, 
            edge_color='gray', width=0.3, alpha=0.6, 
            with_labels=False, cmap=cmap)
    
    if title is None:
        title = f"Network Colored by {num_clusters}-means Clusters"
    plt.title(title)
    
    # Add legend
    legend_elements = [Patch(facecolor=cmap(i), label=f'Cluster {i}') for i in range(num_clusters)]
    plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1))
    
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ### 1.5.1) Visualize Network with Cluster Assignments
# 
# ### === STUDENT TODO ===
# 1) Use the `cluster_embeddings_kmeans` function to obtain the clustering for the node embeddings for 8 clusters. 
# 
# 2) Visualize the network while clusters are colored in different colors using the `plot_network_clusters` function. 

# %%
# Use the function cluster_embeddings_kmeans to obtain the clustering for the node embeddings for 8 clusters make sure to use random state.
# IMPLEMENT YOUR CODE HERE
labels = cluster_embeddings_kmeans(X, n_clusters=8)

print("Cluster sizes:", pd.Series(labels).value_counts().sort_index().to_dict())

# Use the function plot_network_clusters to visualize the network while clusters are colored in different colors.
# IMPLEMENT YOUR CODE HERE
plot_network_clusters(G, nodes, labels, title="Facebook Pages - Food Network (8-means Clusters)")

# %% [markdown]
# ### 1.5.2) Interpret Clusters by Names
# 
# ### === STUDENT TODO ===
# 1) Print 10 sample names from each cluster. Is there pattern in some of the clusters? (Give 1-2 sentence explanation.) 
# 
#     Answer: Yes. Major fast-food chains group pages by brand (KFC in Cluster 0, Domino's Pizza in Cluster 3, McDonald's in Cluster 5), while restaurants and chefs cluster by language, region, or company (Italian chefs in Cluster 1, Spanish/Latin American chefs in Cluster 2, and Landry's brands in Cluster 4).

# %%
# Examine a few sample nodes from each cluster by name
# This helps understand what the clusters represent
# IMPLEMENT YOUR CODE HERE
rng = random.Random(18755)

for cluster_id in range(8):
    cluster_nodes = [nodes[i] for i in range(len(nodes)) if labels[i] == cluster_id]
    sample_size = min(10, len(cluster_nodes))
    sampled_nodes = rng.sample(cluster_nodes, sample_size)
    sample_names = [node_names.get(n, f"Unknown ({n})") for n in sampled_nodes]

    print(f"=== Cluster {cluster_id} (Total nodes: {len(cluster_nodes)}) ===")
    for name in sample_names:
        print(f"  - {name}")
    print()

# %% [markdown]
# ### 1.6) Effect of p,q Parameters on Community Discovery
# 
# Recall that Node2Vec uses two parameters $p$ and $q$ to control the random walk behavior:
# 
# - **Parameter $p$ (return parameter)**: Controls the likelihood of immediately revisiting a node. A low value ($p < 1$) encourages returning to previously visited nodes (backtracking), while a high value ($p > 1$) discourages backtracking.
# 
# - **Parameter $q$ (in-out parameter)**: Controls whether the walk explores outward or stays local. A low value ($q < 1$) encourages exploring nodes far from the starting node (DFS-like, exploration), while a high value ($q > 1$) encourages staying close to the starting node (BFS-like, staying local).
# 
# ### === STUDENT TODO ===
# 
# 1. **Generate embeddings with different p,q settings**:(For the other paramaters use: dimensions=64, walk_length=30, num_walks=30,window=10,min_count=5,workers=4)
#    - Setting 1: $p=4, q=4$ 
#    - Setting 2: $p=4, q=0.25$ 
# 
# 2. Use `plot_network_clusters` to visualize the cluster assignments for both settings.
# 
# 3. **Compare the results**: Do you see any differences in the cluster assignments? Comment what each setting might be representing in 1-2 sentences.
# 
#     Answer: Yes. High values of q assign nodes with similar local communities/brands to the same clusters, while low values of q tend to group nodes by structural equivalence (topological roles such as hubs, bridges, or peripheral nodes across different regions of the graph).
# 
# 

# %%
# Compare different p,q settings - Network visualization analysis

# IMPLEMENT YOUR CODE HERE
nodes_s1, X_s1 = learn_node2vec_embeddings(
    G, dimensions=64, walk_length=30, num_walks=30,
    p=4, q=4, window=10, min_count=5, workers=4
)
labels_s1 = cluster_embeddings_kmeans(X_s1, n_clusters=8)

nodes_s2, X_s2 = learn_node2vec_embeddings(
    G, dimensions=64, walk_length=30, num_walks=30,
    p=4, q=0.25, window=10, min_count=5, workers=4
)
labels_s2 = cluster_embeddings_kmeans(X_s2, n_clusters=8)

plot_network_clusters(
    G, nodes_s1, labels_s1,
    title="Facebook Pages - Food (8-means Clusters, p=4, q=4)"
)
plot_network_clusters(
    G, nodes_s2, labels_s2,
    title="Facebook Pages - Food (8-means Clusters, p=4, q=0.25)"
)

# %% [markdown]
# ## Problem 2: Network Robustness Analysis on US Power Grid
# 
# **Goal.** In this homework, you'll work with the *US Power Grid* network and:
# 1) Load the network from a MatrixMarket format file.  
# 2) Implement a robustness analysis function that simulates random and targeted node attacks.  
# 3) Analyze the critical transition point where the network fragments.  
# 4) Compare random vs. targeted attacks and implement improvement strategies.
# 
# > **Edit only where you see `# === STUDENT TODO ===`.**  
# > You may run the other cells as-is.
# 

# %% [markdown]
# ### Imports & Global Settings
# 

# %%
import os, math, random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.io import mmread

# plotting defaults
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.grid'] = True
random.seed(18755)
np.random.seed(18755)

# Load the US Power Grid network
MATRIX_FILE = "power-US-Grid.mtx"

def load_graph_from_mm(path):
    """Load graph from MatrixMarket format file."""
    # Read the sparse matrix
    mat = mmread(path)
    
    # Convert to NetworkX graph
    G = nx.Graph(mat)
    
    # Keep only the largest connected component
    largest_cc = max(nx.connected_components(G), key=len)
    return G.subgraph(largest_cc).copy()

# Load the graph
G = load_graph_from_mm(MATRIX_FILE)
print(f"Loaded graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

# %% [markdown]
# ### 2.1) Implement Random and Targeted Attack Function
# 
# In this section, you'll implement two function to simulate node attacks. The attack size will be specified as a **fraction** of the total network (e.g., 0.1 means 10% of nodes removed).
# 
# ### === STUDENT TODO ===
# 1. Implement a function that simulate ***random*** node attacks. Thus the function should take the input graph and the attack fraction, and it should return the final system size as a fraction of the original size. The attacked nodes are selected uniformly random among all nodes.
# 
# 2. Implement a function that simulate ***targeted*** node attacks. Different from the case above, the targeted attack selects the top-n nodes with highest degree.
# 

# %%
# Implement a function that simulates random node attacks
# The attack_size is a FRACTION (e.g., 0.1 = remove 10% of nodes)

def simulate_random_attack(G, attack_fraction):
    # Make a copy to avoid modifying the original graph
    G_attacked = G.copy()

    # IMPLEMENT YOUR CODE HERE
    n = G.number_of_nodes()
    if n == 0:
        return 0.0

    num_to_remove = int(attack_fraction * n)
    if num_to_remove > 0:
        nodes_to_remove = random.sample(list(G_attacked.nodes()), min(num_to_remove, n))
        G_attacked.remove_nodes_from(nodes_to_remove)

    if G_attacked.number_of_nodes() == 0:
        largest_cc_size = 0
    else:
        largest_cc_size = len(max(nx.connected_components(G_attacked), key=len))

    # Return fractional size relative to original
    return largest_cc_size / G.number_of_nodes()

# %%
# Implement a function that simulates targeted attack on highest-degree nodes
# The attack_fraction is a FRACTION (e.g., 0.1 = remove top 10% by degree)

def simulate_targeted_attack(G, attack_fraction):
    # Make a copy to avoid modifying the original graph
    G_attacked = G.copy()

    # IMPLEMENT YOUR CODE HERE
    n = G.number_of_nodes()
    if n == 0:
        return 0.0

    num_to_remove = int(attack_fraction * n)
    if num_to_remove > 0:
        sorted_nodes = [
            node for node, _ in sorted(G_attacked.degree(), key=lambda item: item[1], reverse=True)
        ]
        G_attacked.remove_nodes_from(sorted_nodes[:min(num_to_remove, n)])

    if G_attacked.number_of_nodes() == 0:
        largest_cc_size = 0
    else:
        largest_cc_size = len(max(nx.connected_components(G_attacked), key=len))

    # Return fractional size relative to original
    return largest_cc_size / G.number_of_nodes()

# %% [markdown]
# ### 2.2) Compare Random vs. Targeted Attacks
# 
# ### === STUDENT TODO ===
# Now you'll run repeated experiments to compare the robustness of the network under random and targeted attacks. Varying attack size from 0.0 to 0.5 in 21 increments, run the functions that you implemented and record the final system size. For random attacks, since the final system size is probabilistic, run 100 experiments and record the mean of 100 replications. Plot the results in a single plot with an apropriate legend.
# 
# 
# 

# %%
# Run experiments for attack fractions from 0.0 to 0.5
# For random attacks: repeat 100 times for each fraction and average
# For targeted attacks: single run (deterministic)

# IMPLEMENT YOUR CODE HERE
attack_fractions = np.linspace(0.0, 0.5, 21)
n_replications = 100

random_attack_means = []
targeted_attack_sizes = []

for frac in attack_fractions:
    # 100 replications
    rep_sizes = [simulate_random_attack(G, frac) for _ in range(n_replications)]
    random_attack_means.append(np.mean(rep_sizes))

    # Single run for degree-based attack
    targeted_attack_sizes.append(simulate_targeted_attack(G, frac))

random_attack_means = np.array(random_attack_means)
targeted_attack_sizes = np.array(targeted_attack_sizes)

# Plot results
plt.figure(figsize=(10, 6))
plt.plot(attack_fractions, random_attack_means, marker='o', linewidth=2, 
    label='Random Attack (Mean of 100 replications)')
plt.plot(attack_fractions, targeted_attack_sizes, marker='s', linewidth=2,
    label='Targeted Attack (Highest-Degree Nodes)')

plt.xlabel("Attack Fraction (Fraction of Nodes Removed)")
plt.ylabel("Fractional Giant Component Size")
plt.title("US Power Grid Robustness: Random vs. Targeted Node Attacks")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Q2.2.png")
plt.show()

# %% [markdown]
# ### 2.3) Interpret the Results
# 
# ### === STUDENT TODO ===
# 
# Observe the transitions in your plot. How do random and targeted attacks differ? Is the US power grid more vulnerable to random failures or targeted attacks? 
# 
# Answer: Random attacks remove random nodes, while the targeted attacks remove the highest-degree nodes first. Based on the results, the US power grid is more vulnerable to targeted attacks, as the size of the giant components falls off far more rapidly when subjected to targeted attacks.

# %% [markdown]
# ### 2.4) Improve the network robustness
# 
# Propose an improvement strategy that will increase the robustness of the network to targeted attacks. You can use one of the following strategies or a hybrid strategy that incorporates both:
# 
# - **Edge Augmentation**: Pick two nodes and add an additional edge between them.
# - **Edge Rewiring**: Pick an edge and change one of the endpoints of that edge.
# 
# You are free to come up with a strategy on how to pick the modified nodes or edges (or how to pick the nodes that will receive new edges either by augmentation or rewiring). However, the total number of modifications (number of added edges + number of rewired edges) should not exceed $10000$.
# 
# **An example strategy**: For each node (up to the modification threshold), select another random node from the network, and add an edge between these two nodes (if it doesn't already exist). This process repeats until the threshold is reached. (You cannot use this strategy for your answer.)
# 
# ### === STUDENT TODO ===
# 
# 1. Implement your strategy in a function called `improve_robustness(G, mod_threshold=10000)` which takes the original network as input and returns an improved network. You are expected to limit the number of modifications to $10000$.
# 
# 2. Plot how the final system size changes for the original network vs. the improved one by changing the attack fraction from 0 to 1 in 0.02 increments. 
# 
# 3. We define the smallest attack size for which we see a final system size less than 0.01 as the ***critical attack size***. Report the critical attack size for both original and improved network by experimenting with the attack fractions from 0 to 1 in 0.02 increments. 
# 
#     (For the example strategy mentioned above, the critical attack size is 0.66. To obtain full grade, your proposed strategy should achieve or exceed this critical attack size. In other words, for the improved network, the minimum attack size that results in a final system size < 0.01 should be larger than or equal to 0.66.) 
# 

# %%
# Implement improve_robustness function
import heapq

def improve_robustness(G, mod_threshold=10000):
    G_improved = G.copy()

    # IMPLEMENT YOUR CODE HERE
    rng = random.Random(18755)
    heap = [(deg, rng.random(), node) for node, deg in G_improved.degree()]
    heapq.heapify(heap)

    modifications = 0
    while modifications < mod_threshold and len(heap) >= 2:
        deg_u, _, u = heapq.heappop(heap)
        if deg_u != G_improved.degree(u):
            continue

        skipped = []
        partner_found = False
        while heap:
            deg_v, tb_v, v = heapq.heappop(heap)
            if deg_v != G_improved.degree(v):
                continue
            if v != u and not G_improved.has_edge(u, v):
                G_improved.add_edge(u, v)
                modifications += 1
                heapq.heappush(heap, (G_improved.degree(u), rng.random(), u))
                heapq.heappush(heap, (G_improved.degree(v), rng.random(), v))
                partner_found = True
                break
            else:
                skipped.append((deg_v, tb_v, v))

        for item in skipped:
            heapq.heappush(heap, item)

        if not partner_found:
            break

    return G_improved

# Verify that the number of modifications is within the limit
# IMPLEMENT YOUR CODE HERE
G_improved = improve_robustness(G, mod_threshold=10000)

orig_edges = {tuple(sorted(e)) for e in G.edges()}
impr_edges = {tuple(sorted(e)) for e in G_improved.edges()}
added_edges = len(impr_edges - orig_edges)
removed_edges = len(orig_edges - impr_edges)
total_modifications = added_edges + removed_edges

print(f"Original edges: {len(orig_edges)} | Improved edges: {len(impr_edges)}")
print(f"Added edges: {added_edges}, Removed/rewired edges: {removed_edges}, Total modifications: {total_modifications}")

# %%
# Compare original vs improved network robustness
# Test attack fractions from 0 to 1 in 0.02 increments
attack_fractions = np.linspace(0.0, 1.0, 51)

# IMPLEMENT YOUR CODE HERE
orig_targeted_sizes = np.array([simulate_targeted_attack(G, f) for f in attack_fractions])
impr_targeted_sizes = np.array([simulate_targeted_attack(G_improved, f) for f in attack_fractions])

# Plot results
# Find critical attack size
# IMPLEMENT YOUR CODE HERE
crit_orig = next(f for f, s in zip(attack_fractions, orig_targeted_sizes) if s < 0.01)
crit_impr = next(f for f, s in zip(attack_fractions, impr_targeted_sizes) if s < 0.01)

print(f"Critical attack size (Original Network): {crit_orig:.2f}")
print(f"Critical attack size (Improved Network): {crit_impr:.2f}")

plt.figure(figsize=(10, 6))
plt.plot(attack_fractions, orig_targeted_sizes, marker='o', markersize=4, linewidth=2,
         label=f'Original Network (Critical Attack Size = {crit_orig:.2f})')
plt.plot(attack_fractions, impr_targeted_sizes, marker='s', markersize=4, linewidth=2,
         label=f'Improved Network - Min-Degree Augmentation (Critical Attack Size = {crit_impr:.2f})')
plt.axhline(0.01, linestyle='--', linewidth=1.2, label='Fragmentation Threshold (System Size = 0.01)')

plt.xlabel("Targeted Attack Fraction")
plt.ylabel("Fractional Giant Component Size")
plt.title("US Power Grid Targeted Attack Robustness: Original vs. Improved Network")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Q2.4.png")
plt.show()

# %% [markdown]
# ## Q3: SIR model over a fully-mixed population
# 
# Consider a population of $n=1,000$ individuals that form a fully-connected network, i.e., any individual can transfer a piece of information to any other. Recall from the lectures the notions of interaction rate, denoted by $\beta$, and recovery rate, denoted by $\gamma$. Here, we will use them with the following understanding. Consider discrete time-intervals, e.g., rounds $t= 0, 1, \ldots$. In each round, any pair of nodes has a probability $\frac{\beta}{n-1}$ of *contacting* each other, independently from all other pairs. If a contact takes place between a susceptible individual and an infectious one, then the susceptible node will turn infectious at the end of this round. Also, each infectious node will turn recovered with probability $\gamma$ by the end of a given round.
# 
# We will simulate such a spreading process and analyze the effect of changing some parameters. 
# 
# > **Edit only where you see `# === STUDENT TODO ===`.**  
# > You may run the other cells as-is.
# 

# %% [markdown]
# ### Imports & Global Settings
# 

# %%
import numpy as np
import matplotlib.pyplot as plt
import random

# plotting defaults
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.grid'] = True
random.seed(18755)
np.random.seed(18755)

# Constants
N = 1000  # Population size


# %% [markdown]
# ### 3.1) Implement SIR Simulation Function
# 
# Write a computer program that simulates the SIR process in this population for any given parameters $\beta$ and $\gamma$. The process starts at time $t=0$ by one randomly selected node being infectious and all others being susceptible. At each round, check:
# 
# - (i) Which individuals the infectious nodes get into contact with, thereby turning them infectious.
# - (ii) Whether infectious nodes turn into recovered state.
# 
# **Important:** Newly infectious nodes in item (i) above should not turn recovered in the exact same round that they become infectious.
# 
# The program should run until no infectious node remains, i.e., each node is either susceptible or recovered.
# 
# ### === STUDENT TODO ===
# 
# 1. Complete the `simulate_sir(n, beta, gamma)` function to simulate the process with given size, beta, and gamma.
# 2. Set $\beta= 0.5 $ and $\gamma=0.1$, and run your program by recording the fraction of nodes in each state in all rounds $t$, namely $s(t), x(t)$, and $r(t)$. Plot these on the same graph (e.g., using Matplotlib library in Python) as a function of $t$. In 2-4 sentences, explain what the resulting graph shows.
# 
#     Answer: The infection initially spreads exponentially, causing the susceptible fraction s(t) to drop sharply while the infectious fraction x(t) rises to a peak. Once s(t) falls low enough that new infections no longer outpace recoveries, x(t) decays back toward zero as the epidemic dies out. The recovered fraction r(t) increases sigmoidally, plataeuing near 1.0, showing that most of the population eventually contracts and recovers from the infection.
# 

# %%
# Implement the SIR simulation function

def simulate_sir(n, beta, gamma):
    # Track fractions over time
    s_history = []
    x_history = []
    r_history = []

    #IMPLEMENT YOUR CODE HERE
    # Initial state at t = 0: 1 infectious node, n - 1 susceptible, 0 recovered
    S = n - 1
    I = 1
    R = 0

    s_history.append(S / n)
    x_history.append(I / n)
    r_history.append(R / n)

    p_contact = min(max(beta / (n - 1), 0.0), 1.0)

    while I > 0:
        # (i) Each susceptible node contacts at least one of the I infectious nodes
        p_infect = 1.0 - ((1.0 - p_contact) ** I)
        new_infections = np.random.binomial(S, p_infect)

        # (ii) Each previously infectious node recovers with probability gamma
        new_recoveries = np.random.binomial(I, gamma)

        # Update counts at the end of the round
        S -= new_infections
        I = I - new_recoveries + new_infections
        R += new_recoveries

        s_history.append(S / n)
        x_history.append(I / n)
        r_history.append(R / n)

    return {'s': s_history, 'x': x_history, 'r': r_history}

# Run simulation with beta=0.5, gamma=0.1 and plot s(t), x(t), r(t)
# In 2-4 sentences, explain what the resulting graph shows in the above cell.

beta = 0.5
gamma = 0.1
results = simulate_sir(N, beta, gamma)


# IMPLEMENT YOUR CODE HERE
s_arr = np.array(results['s'])
x_arr = np.array(results['x'])
r_arr = np.array(results['r'])
rounds = np.arange(len(s_arr))

plt.figure(figsize=(10, 6))
plt.plot(rounds, s_arr, linewidth=2, color='steelblue', label='Susceptible s(t)')
plt.plot(rounds, x_arr, linewidth=2, color='crimson', label='Infectious x(t)')
plt.plot(rounds, r_arr, linewidth=2, color='seagreen', label='Recovered r(t)')

plt.xlabel("Round (t)")
plt.ylabel("Fraction of Population")
plt.title(f"Discrete-Time SIR Simulation over Fully-Mixed Population (N={N}, β={beta}, γ={gamma})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Q3.1.png")
plt.show()

# %% [markdown]
# ### 3.2) Vary Recovery Rate $\gamma$
# 
# Using the same $\beta$, now vary $\gamma$ from 0.05 to 0.95 in 0.05 increments. For each $\gamma$ value in this range, run your simulation 100 times and record the final fraction of recovered nodes, i.e., $\lim_{t \to \infty}r(t)$.
# 
# 
# ### === STUDENT TODO ===
# 
# 1.  Explain how you would expect the final fraction of recovered nodes to change based on the value of $\beta / \gamma$. If there is a threshold where you would expect the outcome of the spreading process to change, state and explain the threshold value for $\beta / \gamma$.
# 
# Answer: In a mixed population, an infectious node infects expected $\beta$ others per round and remains infectious for an average of $\frac{1}{\gamma}$ rounds, yielding $R_0 = \frac{\beta}{\gamma}$. The critical threshold occurs at $\frac{\beta}{\gamma} = 1$ ($\gamma = 0.5$); for $\gamma \ge 0.5$, the infection dies out rapidly, while for $\gamma < 0.5$ ($\beta/\gamma > 1$), macroscopic outbreaks occur.
# 
# 2. Plot the average $r(t)$ as a function of $\gamma$.
# 
# 3. Comment on what you observe and whether it aligns with your expectations explained in 1.
# 
# Answer: The simulation results match the theoretical expectation; 
# 
# 

# %%
# Part (3.2.2): Plot the average r(∞) as a function of γ
# Vary gamma from 0.05 to 0.95 in 0.05 increments
# Run 100 simulations for each gamma and record final recovered fraction

beta = 0.5
gamma_values = np.arange(0.05, 1.0, 0.05)
n_runs = 100


# IMPLEMENT YOUR CODE HERE
avg_final_r = []

for g in gamma_values:
    final_r_runs = [simulate_sir(N, beta, g)['r'][-1] for _ in range(n_runs)]
    avg_final_r.append(np.mean(final_r_runs))

avg_final_r = np.array(avg_final_r)

for g, r_inf in zip(gamma_values, avg_final_r):
    print(f"gamma = {g:.2f} (beta/gamma = {beta/g:.2f}) | Average final r(∞) = {r_inf:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(gamma_values, avg_final_r, marker='o', linewidth=2, color='seagreen',
         label=f'Mean Final Recovered Fraction (100 runs per γ, β={beta})')
plt.axvline(beta, color='crimson', linestyle='--', linewidth=1.5,
            label=f'Epidemic Threshold (γ = β = {beta}, β/γ = 1)')

plt.xlabel("Recovery Rate (γ)")
plt.ylabel("Average Final Recovered Fraction, lim_{t→∞} r(t)")
plt.title(f"SIR Final Outbreak Size vs. Recovery Rate γ (N={N}, β={beta})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Q3.2.png")
plt.show()

# %% [markdown]
# AI Use Disclosure:
# 
# LLM tools were used to format some of the matplotlib graphs, but were not used to generate network/calculation-related code or written answers.


