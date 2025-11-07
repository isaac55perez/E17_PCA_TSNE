# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**E17_PCA_TSNE** is a dimensionality reduction and visualization project that demonstrates two fundamental machine learning algorithms:

1. **PCA (Principal Component Analysis)** - Implemented completely from scratch using NumPy
2. **t-SNE (t-Distributed Stochastic Neighbor Embedding)** - Using scikit-learn

The project visualizes 110 sentence embeddings (384-dimensional vectors) in 3D space, using sentences from the E16_KNN project organized into three categories:
- **S (Sports)**: 40 sports-related sentences
- **I (Science & Innovation)**: 40 science/technology sentences
- **A (Animals & Pets)**: 30 animal-related sentences

## Quick Start

### Installation
```bash
cd /mnt/e/projects/AI/E17_PCA_TSNE
uv sync
```

### Run PCA Visualization
```bash
uv run python pca_visualization.py
```
**Output**:
- Console output showing all 7 PCA algorithm steps
- `pca_plot.png` - 3D scatter plot
- Eigenvalues and explained variance ratios

### Run t-SNE Visualization
```bash
uv run python tsne_visualization.py
```
**Output**:
- Hyperparameter analysis table
- `tsne_plot.png` - 3D scatter plot
- Runtime comparisons for different hyperparameters

### Run Interactive t-SNE Explorer
```bash
uv run python interactive_tsne.py
```
**Features**:
- Menu-driven interface for real-time hyperparameter testing
- Test different perplexity values (local vs global focus)
- Test different max_iter values (convergence quality)
- Test different learning_rate values (step size)
- Run custom configurations
- Batch test multiple predefined setups

### Run Automated Demo
```bash
uv run python demo_tsne.py
```
**Features**:
- Automatically demonstrates all t-SNE capabilities
- Compares perplexity, max_iter, and learning_rate impacts
- Shows timing and quality metrics
- Generates optimized visualization
- Provides recommendations for different use cases

## Project Architecture

### Data Flow
```
../E16_KNN/knn_classifier.py (110 sentences)
         ↓
   dataset.py (Extract & organize)
         ↓
   Embeddings (384-dim vectors via all-MiniLM-L6-v2)
         ↓
   ├─→ pca_visualization.py (Manual NumPy implementation)
   │    └─→ pca_plot.png (3D visualization)
   │
   └─→ tsne_visualization.py (Scikit-learn implementation)
        └─→ tsne_plot.png (3D visualization)
```

### File Structure
```
E17_PCA_TSNE/
├── dataset.py                   # Data extraction from E16_KNN (110 sentences)
├── pca_visualization.py         # Manual PCA implementation + 3D plot
├── tsne_visualization.py        # t-SNE with hyperparameter testing
├── interactive_tsne.py          # Interactive menu for hyperparameter exploration
├── demo_tsne.py                 # Automated demonstration of all features
├── pyproject.toml              # Project config with dependencies
├── uv.lock                     # Locked dependency versions
├── pca_plot.png                # Output: PCA 3D visualization
├── tsne_plot.png               # Output: t-SNE 3D visualization
├── README.md                   # User guide with results and analysis
├── prd.md                      # Product requirements document
├── plan.md                     # Implementation plan
├── tasks.md                    # Task checklist
└── CLAUDE.md                   # This file
```

## Key Technical Details

### PCA Implementation (pca_visualization.py)

**IMPORTANT**: Uses ONLY NumPy - NO sklearn allowed.

**Algorithm Steps** (all displayed in console output):

1. **Compute Mean**
   ```python
   mean = np.mean(X, axis=0)
   ```
   Calculates the mean vector of all embeddings

2. **Center Data**
   ```python
   X_centered = X - mean
   ```
   Subtracts mean to center data at origin

3. **Compute Covariance Matrix**
   ```python
   cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)
   ```
   Creates 384×384 symmetric matrix representing variable relationships

4. **Eigendecomposition**
   ```python
   eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
   ```
   Finds eigenvalues (importance) and eigenvectors (directions)

5. **Sort by Importance**
   ```python
   idx = np.argsort(eigenvalues)[::-1]
   eigenvalues_sorted = eigenvalues[idx]
   ```
   Orders by descending eigenvalue magnitude

6. **Calculate Explained Variance**
   ```python
   explained_variance = eigenvalues_sorted / np.sum(eigenvalues_sorted)
   ```
   Shows what % of variance each PC explains

7. **Project onto Top 3 PCs**
   ```python
   principal_components = eigenvectors_sorted[:, :3]
   X_projected = X_centered @ principal_components
   ```
   Maps 384-dim data down to 3-dim space using top 3 principal components

**Output Metrics**:
- PC1 explained variance (%)
- PC2 explained variance (%)
- PC3 explained variance (%)
- Total preserved information (PC1+PC2+PC3) (%)
- Total runtime (seconds)

### t-SNE Implementation (tsne_visualization.py)

**Hyperparameter Testing**: Tests various configurations and measures runtime

**Hyperparameters Explained**:

- **perplexity** (typical: 5-50)
  - Balances focus on local vs global structure
  - Lower values (5-15): Emphasizes local neighborhoods, tight clusters
  - Higher values (30-50): Preserves more global structure
  - Rule of thumb: perplexity ~ num_samples / 30-50

- **max_iter** (minimum: 250, recommended: 1000+)
  - Number of optimization iterations
  - More iterations = better quality but slower
  - Computational cost: ~O(max_iter)

- **learning_rate** (typical: 10-1000, default: 200)
  - Step size for gradient descent optimization
  - Too high: May diverge
  - Too low: Slow convergence
  - Auto-scheduling available

- **early_exaggeration** (default: 12.0)
  - Magnifies attractive forces between nearby points
  - Creates tighter clusters initially
  - Automatically reduced after early iterations

- **metric** (default: 'euclidean')
  - Distance metric for similarity computation
  - Other options: 'manhattan', 'cosine', etc.

**Performance Characteristics**:

| Parameter | Impact on Runtime | Quality Impact |
|-----------|------------------|-----------------|
| Perplexity | Low (~10% variation) | High (affects clustering) |
| max_iter | High (~linear scaling) | High (more iterations better) |
| learning_rate | Low (~5% variation) | Medium (affects convergence) |

**Computational Cost**:
- Time complexity: O(n² log n) → O(n²) depending on optimization
- Much slower than PCA for large datasets
- Runtime scales quadratically with sample count
- Perplexity and n_iter are main runtime drivers

### Visualization Consistency

Both `pca_plot.png` and `tsne_plot.png` use:
- **3D scatter plots** with matplotlib Axes3D
- **Color scheme**:
  - Blue: Sports (S)
  - Green: Science & Innovation (I)
  - Red: Animals & Pets (A)
- **Grid and legend** for clarity
- **DPI 300** for high quality output

## Algorithm Comparison

### PCA Advantages
- ✓ **Very Fast**: Linear algebra operations, O(n·d²)
- ✓ **Deterministic**: Same results every run
- ✓ **Interpretable**: Each PC has explained variance %
- ✓ **Global Structure**: Preserves overall data geometry
- ✓ **No Tuning**: No hyperparameters to optimize
- ✓ **Scalable**: Works well on high-dimensional data

### PCA Disadvantages
- ✗ **Linear Only**: Misses non-linear relationships
- ✗ **Variance-Based**: May not optimize for separation
- ✗ **Limited Variance**: Top 3 PCs might not capture optimal structure
- ✗ **Projection Artifacts**: Assumes linear combinations sufficient

### t-SNE Advantages
- ✓ **Non-Linear**: Captures complex relationships
- ✓ **Visual Quality**: Produces very clear cluster separation
- ✓ **Local Structure**: Excellent at revealing neighborhoods
- ✓ **Exploratory**: Great for data understanding

### t-SNE Disadvantages
- ✗ **Slow**: O(n²) complexity, can be very slow on large datasets
- ✗ **Non-Deterministic**: Different results with different seeds
- ✗ **Hyperparameter Sensitive**: Results vary with perplexity, n_iter
- ✗ **No Global Structure**: May distort long-range relationships
- ✗ **Not Interpretable**: Dimensions don't have meaning
- ✗ **Misleading**: Can create false clusters/structure

## When to Use Each

**Use PCA when:**
- You need **speed** (real-time applications)
- You want **interpretability** (understand variance contribution)
- You have **many features** (scales better than t-SNE)
- You need **reproducibility** (deterministic results)
- You want **global structure** preservation

**Use t-SNE when:**
- You need **visualization quality** for exploration
- You have **small to medium datasets** (<100k samples)
- You can **afford computation time**
- You want to **find local clusters**
- You're doing **EDA** (exploratory data analysis)

## Dependencies

**Direct Dependencies** (from pyproject.toml):
- `sentence-transformers` - Embedding generation
- `pandas` - Data manipulation
- `numpy` - Numerical computing (PCA)
- `matplotlib` - Visualization
- `scikit-learn` - t-SNE implementation

**Note**: Do NOT use sklearn for PCA - implement manually with numpy only

## Key Code Patterns

### PCA Workflow
```python
# Load embeddings
embeddings, data = load_embeddings()

# Apply PCA
pca_results = pca_from_scratch(embeddings, n_components=3)

# Access results
X_projected = pca_results["X_projected"]
explained_var = pca_results["explained_variance"]
eigenvalues = pca_results["eigenvalues"]
```

### t-SNE Workflow
```python
# Load embeddings
embeddings, data = load_embeddings()

# Analyze hyperparameters
hp_results = analyze_hyperparameters(embeddings)

# Apply t-SNE with best params
X_tsne, elapsed_time = tsne_reduction(embeddings, perplexity=30, max_iter=1000, learning_rate=200)
```

## Common Development Tasks

### View PCA Algorithm Steps
```bash
uv run python pca_visualization.py
```
Look for "Step 1", "Step 2", etc. in console output

### Compare Different t-SNE Hyperparameters
Edit `tsne_visualization.py` and modify lists:
```python
perplexity_values = [5, 15, 30, 50]  # Change these
n_iter_values = [500, 1000, 2000]     # Or these
```

### Use Interactive t-SNE Explorer
```bash
uv run python interactive_tsne.py
```
Then select from menu:
1. Test different perplexity values
2. Test different max_iter values
3. Test different learning_rate values
4. Run custom configuration
5. Batch test configurations

### Run Automated Demo
```bash
uv run python demo_tsne.py
```
Shows all features automatically with recommendations

### Extract Just Metrics Without Visualization
Modify `pca_visualization.py` to return only `pca_results` dict without calling `visualize_pca()`

### Test on Different Dataset
Replace `get_all_data()` call with different data, keeping same format (sentence, group columns)

## Testing & Validation

**Verify PCA**:
- All 7 steps are displayed
- Explained variance sums to ~100% for all PCs
- Projection output shape is (110, 3)
- Eigenvalues are positive (covariance matrix property)

**Verify t-SNE**:
- Hyperparameter table has all combinations
- Runtimes increase with n_iter
- Final output shape is (110, 3)
- Color coding matches PCA plot

**Verify Visualizations**:
- Both PNG files created in project root
- Both plots show 3 distinct color groups
- Both have readable titles and legends
- Both are high quality (300 DPI)

## Troubleshooting

**Issue**: "numpy not found" or import errors
- Run `uv sync` to ensure all dependencies installed

**Issue**: Sentence transformer model fails to download
- Requires internet connection for first run
- Model caches after first download
- Can specify offline mode if needed

**Issue**: t-SNE takes very long
- Perplexity=30, n_iter=1000 is recommended
- For testing: reduce n_iter to 500
- For final: increase to 2000 if time permits

**Issue**: Visualization doesn't display
- Ensure matplotlib backend is set
- Plots are saved as PNG files regardless
- Check current directory for `pca_plot.png` and `tsne_plot.png`

## References

**PCA**:
- Wikipedia: Principal Component Analysis
- 3Blue1Brown: Essence of Linear Algebra

**t-SNE**:
- Original paper: "t-Distributed Stochastic Neighbor Embedding"
- scikit-learn documentation: sklearn.manifold.TSNE

