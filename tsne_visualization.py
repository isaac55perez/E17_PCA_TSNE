"""
t-SNE Visualization with hyperparameter analysis and performance benchmarking.
Explores the impact of different hyperparameters on runtime and visualization quality.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
import time
from dataset import get_all_data


def load_embeddings():
    """Load 110 sentences and generate embeddings using sentence-transformers."""
    print("Loading dataset...")
    data = get_all_data()

    print("Generating embeddings with 'all-MiniLM-L6-v2' model...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    embeddings = model.encode(data['sentence'].tolist(), show_progress_bar=True)

    return embeddings, data


def analyze_hyperparameters(embeddings):
    """
    Test different t-SNE hyperparameter combinations and measure runtime.
    """
    print("\n" + "="*70)
    print("t-SNE HYPERPARAMETER ANALYSIS")
    print("="*70)

    perplexity_values = [5, 15, 30, 50]
    n_iter_values = [500, 1000, 2000]
    learning_rates = [10, 200, 1000]

    results = []

    print("\nTesting different hyperparameter combinations...")
    print("(This may take a few minutes)\n")

    # Test perplexity impact
    print("1. Testing PERPLEXITY impact (max_iter=1000, lr=200):")
    print("-" * 70)
    for perplexity in perplexity_values:
        start_time = time.time()
        tsne = TSNE(n_components=3, perplexity=perplexity, max_iter=1000,
                   learning_rate=200, random_state=42, verbose=0)
        tsne.fit_transform(embeddings)
        elapsed = time.time() - start_time
        print(f"  Perplexity={perplexity:2d}: {elapsed:.2f}s")
        results.append({
            "parameter": "perplexity",
            "value": perplexity,
            "fixed_params": "max_iter=1000, lr=200",
            "time": elapsed
        })

    # Test max_iter impact
    print("\n2. Testing MAX_ITER impact (perplexity=30, lr=200):")
    print("-" * 70)
    for n_iter in n_iter_values:
        start_time = time.time()
        tsne = TSNE(n_components=3, perplexity=30, max_iter=n_iter,
                   learning_rate=200, random_state=42, verbose=0)
        tsne.fit_transform(embeddings)
        elapsed = time.time() - start_time
        print(f"  max_iter={n_iter:4d}: {elapsed:.2f}s")
        results.append({
            "parameter": "max_iter",
            "value": n_iter,
            "fixed_params": "perplexity=30, lr=200",
            "time": elapsed
        })

    # Test learning_rate impact
    print("\n3. Testing LEARNING_RATE impact (perplexity=30, max_iter=1000):")
    print("-" * 70)
    for lr in learning_rates:
        start_time = time.time()
        tsne = TSNE(n_components=3, perplexity=30, max_iter=1000,
                   learning_rate=lr, random_state=42, verbose=0)
        tsne.fit_transform(embeddings)
        elapsed = time.time() - start_time
        print(f"  learning_rate={lr:4d}: {elapsed:.2f}s")
        results.append({
            "parameter": "learning_rate",
            "value": lr,
            "fixed_params": "perplexity=30, max_iter=1000",
            "time": elapsed
        })

    return pd.DataFrame(results)


def tsne_reduction(embeddings, perplexity=30, max_iter=1000, learning_rate=200):
    """
    Apply t-SNE to reduce 384-dim embeddings to 3D.
    """
    print("\n" + "="*70)
    print("APPLYING t-SNE FOR VISUALIZATION")
    print("="*70)
    print(f"\nHyperparameters:")
    print(f"  - perplexity: {perplexity}")
    print(f"    └─ Description: Balance between local and global structure")
    print(f"    └─ Lower values (5-15): Focus on local clusters")
    print(f"    └─ Higher values (30-50): Preserve global structure")
    print(f"  - max_iter: {max_iter}")
    print(f"    └─ Description: Number of optimization iterations")
    print(f"    └─ Minimum: 250, Recommended: 1000+")
    print(f"    └─ Higher values produce better results but take longer")
    print(f"  - learning_rate: {learning_rate}")
    print(f"    └─ Description: Step size for gradient descent optimization")
    print(f"    └─ Typical range: 10-1000")
    print(f"  - early_exaggeration: 12.0 (default)")
    print(f"    └─ How tightly natural clusters are formed")
    print(f"  - metric: 'euclidean'")
    print(f"    └─ Distance metric for similarity computation")

    print(f"\nApplying t-SNE with selected hyperparameters...")
    start_time = time.time()
    tsne = TSNE(n_components=3, perplexity=perplexity, max_iter=max_iter,
               learning_rate=learning_rate, random_state=42, verbose=1)
    X_tsne = tsne.fit_transform(embeddings)
    elapsed = time.time() - start_time

    print(f"\nt-SNE reduction completed in {elapsed:.2f} seconds")
    print(f"Output shape: {X_tsne.shape}")

    return X_tsne, elapsed


def visualize_tsne(X_tsne, groups, elapsed_time, hyperparams):
    """Create 3D scatter plot of t-SNE-reduced data."""
    print("\n" + "="*70)
    print("Creating 3D t-SNE Visualization")
    print("="*70)

    # Create color map for groups
    color_map = {"S": "blue", "I": "green", "A": "red"}
    group_labels = {"S": "Sports", "I": "Science & Innovation", "A": "Animals & Pets"}

    # Create figure
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot each group with different color
    for group in ["S", "I", "A"]:
        mask = groups == group
        ax.scatter(
            X_tsne[mask, 0],
            X_tsne[mask, 1],
            X_tsne[mask, 2],
            c=color_map[group],
            label=group_labels[group],
            s=100,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5
        )

    ax.set_xlabel('t-SNE Dimension 1', fontsize=12, fontweight='bold')
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12, fontweight='bold')
    ax.set_zlabel('t-SNE Dimension 3', fontsize=12, fontweight='bold')

    title = (f't-SNE 3D Visualization of Sentence Embeddings\n'
             f'(perplexity={hyperparams["perplexity"]}, max_iter={hyperparams["max_iter"]}, '
             f'lr={hyperparams["learning_rate"]})\n'
             f'Runtime: {elapsed_time:.2f} seconds')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=20)

    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)

    # Adjust viewing angle
    ax.view_init(elev=20, azim=45)

    plt.tight_layout()
    plt.savefig('/mnt/e/projects/AI/E17_PCA_TSNE/tsne_plot.png', dpi=300, bbox_inches='tight')
    print("t-SNE plot saved as 'tsne_plot.png'")
    plt.close()


def main():
    print("\n" + "#"*70)
    print("# t-SNE VISUALIZATION WITH HYPERPARAMETER ANALYSIS")
    print("#"*70)

    # Load embeddings
    embeddings, data = load_embeddings()
    print(f"\nEmbeddings loaded: {embeddings.shape}")

    # Analyze hyperparameters
    hp_results = analyze_hyperparameters(embeddings)

    # Apply t-SNE with optimal hyperparameters
    hyperparams = {
        "perplexity": 30,
        "max_iter": 1000,
        "learning_rate": 200
    }
    X_tsne, elapsed_time = tsne_reduction(
        embeddings,
        perplexity=hyperparams["perplexity"],
        max_iter=hyperparams["max_iter"],
        learning_rate=hyperparams["learning_rate"]
    )

    # Create visualization
    groups = data['group'].values
    visualize_tsne(X_tsne, groups, elapsed_time, hyperparams)

    print(f"\n{'='*70}")
    print("Hyperparameter Analysis Summary:")
    print(f"{'='*70}")
    print(hp_results.to_string(index=False))

    return X_tsne, hp_results, data


if __name__ == "__main__":
    X_tsne, hp_results, data = main()
