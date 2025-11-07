"""
PCA Visualization - Manual implementation using NumPy only.
Demonstrates all steps of the PCA algorithm from scratch:
1. Center the data (subtract mean)
2. Compute covariance matrix
3. Compute eigenvalues and eigenvectors
4. Sort by importance and project onto top 3 principal components
5. Display explained variance ratio and preserved information
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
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


def pca_from_scratch(X, n_components=3):
    """
    Manual PCA implementation using NumPy.
    Returns projected data, explained variance, eigenvectors, eigenvalues, and means.
    """
    print("\n" + "="*70)
    print("PCA ALGORITHM - Step-by-Step Implementation")
    print("="*70)

    # Step 1: Compute mean
    print("\nStep 1: Computing mean of embeddings...")
    start_time = time.time()
    mean = np.mean(X, axis=0)
    step1_time = time.time() - start_time
    print(f"  - Mean computed in {step1_time:.6f} seconds")
    print(f"  - Mean shape: {mean.shape}")

    # Step 2: Center the data
    print("\nStep 2: Centering data (X - mean)...")
    start_time = time.time()
    X_centered = X - mean
    step2_time = time.time() - start_time
    print(f"  - Data centered in {step2_time:.6f} seconds")
    print(f"  - Centered data shape: {X_centered.shape}")

    # Step 3: Compute covariance matrix
    print("\nStep 3: Computing covariance matrix...")
    start_time = time.time()
    n_samples = X.shape[0]
    cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)
    step3_time = time.time() - start_time
    print(f"  - Covariance matrix computed in {step3_time:.6f} seconds")
    print(f"  - Covariance matrix shape: {cov_matrix.shape}")
    print(f"  - Matrix is symmetric: {np.allclose(cov_matrix, cov_matrix.T)}")

    # Step 4: Compute eigenvalues and eigenvectors
    print("\nStep 4: Computing eigenvalues and eigenvectors...")
    start_time = time.time()
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    step4_time = time.time() - start_time
    print(f"  - Eigendecomposition computed in {step4_time:.6f} seconds")
    print(f"  - Number of eigenvalues: {len(eigenvalues)}")

    # Step 5: Sort by eigenvalue magnitude (descending)
    print("\nStep 5: Sorting eigenvalues and eigenvectors by importance...")
    start_time = time.time()
    idx = np.argsort(eigenvalues)[::-1]  # Descending order
    eigenvalues_sorted = eigenvalues[idx]
    eigenvectors_sorted = eigenvectors[:, idx]
    step5_time = time.time() - start_time
    print(f"  - Sorting completed in {step5_time:.6f} seconds")

    # Step 6: Show top eigenvalues and explained variance
    print("\nStep 6: Computing explained variance...")
    total_variance = np.sum(eigenvalues_sorted)
    explained_variance = eigenvalues_sorted / total_variance
    cumulative_variance = np.cumsum(explained_variance)

    print(f"\n  Top 10 eigenvalues:")
    for i in range(min(10, len(eigenvalues_sorted))):
        print(f"    λ{i+1}: {eigenvalues_sorted[i]:.6f} "
              f"(Explained variance: {explained_variance[i]:.4f}, "
              f"Cumulative: {cumulative_variance[i]:.4f})")

    print(f"\n  Important information about preserved variance:")
    print(f"    PC1 explained variance: {explained_variance[0]:.4f} ({explained_variance[0]*100:.2f}%)")
    print(f"    PC2 explained variance: {explained_variance[1]:.4f} ({explained_variance[1]*100:.2f}%)")
    print(f"    PC3 explained variance: {explained_variance[2]:.4f} ({explained_variance[2]*100:.2f}%)")
    print(f"    Total (PC1+PC2+PC3): {cumulative_variance[2]:.4f} ({cumulative_variance[2]*100:.2f}%)")

    # Step 7: Project onto top 3 principal components
    print("\nStep 7: Projecting data onto top 3 principal components...")
    start_time = time.time()
    principal_components = eigenvectors_sorted[:, :n_components]
    X_projected = X_centered @ principal_components
    step7_time = time.time() - start_time
    print(f"  - Projection computed in {step7_time:.6f} seconds")
    print(f"  - Projected data shape: {X_projected.shape}")

    # Total time
    total_time = step1_time + step2_time + step3_time + step4_time + step5_time + step7_time
    print(f"\nTotal PCA computation time: {total_time:.6f} seconds")

    return {
        "X_projected": X_projected,
        "eigenvalues": eigenvalues_sorted,
        "explained_variance": explained_variance,
        "cumulative_variance": cumulative_variance,
        "eigenvectors": eigenvectors_sorted,
        "principal_components": principal_components,
        "mean": mean,
        "total_time": total_time,
        "X_centered": X_centered
    }


def visualize_pca(X_projected, groups, pca_results):
    """Create 3D scatter plot of PCA-reduced data."""
    print("\n" + "="*70)
    print("Creating 3D PCA Visualization")
    print("="*70)

    # Create color map for groups
    color_map = {"S": "blue", "I": "green", "A": "red"}
    colors = [color_map[g] for g in groups]
    group_labels = {"S": "Sports", "I": "Science & Innovation", "A": "Animals & Pets"}

    # Create figure
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot each group with different color
    for group in ["S", "I", "A"]:
        mask = groups == group
        ax.scatter(
            X_projected[mask, 0],
            X_projected[mask, 1],
            X_projected[mask, 2],
            c=color_map[group],
            label=group_labels[group],
            s=100,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5
        )

    ax.set_xlabel(f'PC1 ({pca_results["explained_variance"][0]*100:.2f}%)', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'PC2 ({pca_results["explained_variance"][1]*100:.2f}%)', fontsize=12, fontweight='bold')
    ax.set_zlabel(f'PC3 ({pca_results["explained_variance"][2]*100:.2f}%)', fontsize=12, fontweight='bold')

    title = (f'PCA 3D Visualization of Sentence Embeddings\n'
             f'Preserved Information: {pca_results["cumulative_variance"][2]*100:.2f}%')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)

    # Adjust viewing angle
    ax.view_init(elev=20, azim=45)

    plt.tight_layout()
    plt.savefig('/mnt/e/projects/AI/E17_PCA_TSNE/pca_plot.png', dpi=300, bbox_inches='tight')
    print("PCA plot saved as 'pca_plot.png'")
    plt.close()


def main():
    print("\n" + "#"*70)
    print("# PCA VISUALIZATION - Manual NumPy Implementation")
    print("#"*70)

    # Load embeddings
    start_total = time.time()
    embeddings, data = load_embeddings()
    print(f"\nEmbeddings loaded: {embeddings.shape}")

    # Apply PCA from scratch
    pca_results = pca_from_scratch(embeddings, n_components=3)

    # Create visualization
    groups = data['group'].values
    visualize_pca(pca_results["X_projected"], groups, pca_results)

    total_time = time.time() - start_total
    print(f"\n{'='*70}")
    print(f"Total execution time (including embedding generation): {total_time:.2f} seconds")
    print(f"PCA algorithm only: {pca_results['total_time']:.6f} seconds")
    print(f"{'='*70}\n")

    return pca_results, data


if __name__ == "__main__":
    pca_results, data = main()
