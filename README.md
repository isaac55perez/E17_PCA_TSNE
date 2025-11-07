# E17_PCA_TSNE: 3D Dimensionality Reduction & Visualization

A comprehensive comparison of **PCA (Principal Component Analysis)** and **t-SNE (t-Distributed Stochastic Neighbor Embedding)** for visualizing high-dimensional sentence embeddings in 3D space.

## Project Overview

This project demonstrates:

1. **PCA from Scratch**: Manual implementation using NumPy (no sklearn)
   - Shows all 7 algorithm steps
   - Calculates eigenvalues and explained variance
   - Visualizes in 3D with interpretable axes

2. **t-SNE Analysis**: Comprehensive hyperparameter testing
   - Tests 10 different configurations
   - Measures computational cost
   - Creates highly informative 3D visualization

3. **Comparative Analysis**: Quality and performance metrics
   - Visual cluster separation comparison
   - Runtime and computational complexity
   - Advantages and disadvantages of each method

## Quick Start

### Installation

```bash
python -m pip install sentence-transformers pandas numpy matplotlib scikit-learn
```

### Run PCA Visualization

```bash
python pca_visualization.py
```

**Output:**
- `pca_plot.png` - 3D scatter plot
- Console output showing all PCA algorithm steps

### Run t-SNE Visualization

```bash
python tsne_visualization.py
```

**Output:**
- `tsne_plot.png` - 3D scatter plot
- Hyperparameter analysis table
- Runtime comparisons for different configurations

### Run Interactive Explorer

```bash
python interactive_tsne.py
```

**Menu Options:**
1. Test different PERPLEXITY values (local vs global focus)
2. Test different MAX_ITER values (convergence quality)
3. Test different LEARNING_RATE values (step size)
4. Run custom configuration
5. Batch test configurations
6. Exit

### Run Automated Demo

```bash
python demo_tsne.py
```

Automatically tests all features and shows recommendations.

## Dataset

**Source**: 110 sentences extracted from E16_KNN project

**Composition**:
- **90 Training sentences**: 30 per category
  - 30 Sports (S): Basketball, soccer, tennis, etc.
  - 30 Science & Innovation (I): Research, technology, discovery
  - 30 Animals & Pets (A): Dogs, cats, wildlife, veterinary care
- **20 Test sentences**: Mixed categories

**Embedding Model**: `all-MiniLM-L6-v2`
- Dimension: 384-dimensional dense vectors
- Pre-trained on semantic similarity tasks
- Fast and efficient for sentence embedding

## Results

### PCA Results

#### Algorithm Performance

```
Step 1: Compute mean                        0.000059 seconds
Step 2: Center data                         0.000026 seconds
Step 3: Compute covariance matrix           0.000564 seconds
Step 4: Eigendecomposition                  0.048630 seconds
Step 5: Sort eigenvalues                    0.000221 seconds
Step 7: Project to 3D                       0.000027 seconds
─────────────────────────────────────────────────────
Total PCA computation time                  0.049527 seconds
```

**Total execution time (with embedding generation)**: 2.91 seconds

#### Explained Variance

| Component | Variance | Cumulative |
|-----------|----------|------------|
| PC1 | 9.50% | 9.50% |
| PC2 | 6.88% | 16.38% |
| PC3 | 4.48% | **20.86%** |

**Key Finding**: Only the first 3 principal components preserve ~21% of the 384-dimensional data. This means 79% of information is lost when reducing to 3D.

#### Top 10 Eigenvalues

```
λ1: 0.084181 (Explained variance: 9.50%)
λ2: 0.060967 (Explained variance: 6.88%)
λ3: 0.039648 (Explained variance: 4.48%)
λ4: 0.030689 (Explained variance: 3.46%)
λ5: 0.027464 (Explained variance: 3.10%)
λ6: 0.026749 (Explained variance: 3.02%)
λ7: 0.024477 (Explained variance: 2.76%)
λ8: 0.023544 (Explained variance: 2.66%)
λ9: 0.021472 (Explained variance: 2.42%)
λ10: 0.020626 (Explained variance: 2.33%)
```

#### PCA 3D Visualization

![PCA 3D Plot](pca_plot.png)

**Observations**:
- Groups are mixed and overlap significantly
- No clear separation between categories
- Slight color clustering visible but not distinct
- Red (Animals) somewhat separated on left side
- Blue (Sports) and Green (Science) heavily overlap

### t-SNE Results

#### Hyperparameter Analysis

**1. Perplexity Impact** (balance of local/global structure):

| Perplexity | Runtime | Impact |
|-----------|---------|--------|
| 5 | 0.25s | Very local, tight clusters |
| 15 | 0.15s | Local focus |
| **30** | 0.17s | **✓ Best Balance** |
| 50 | 0.19s | More global structure |

**Finding**: Perplexity has minimal runtime impact (~0.10s variation). Perplexity=30 provides optimal balance.

**2. Max Iterations Impact** (optimization quality):

| Max Iter | Runtime | Quality |
|----------|---------|---------|
| 500 | 0.10s | Fast but less optimized |
| **1000** | 0.16s | **✓ Good Quality** |
| 2000 | 0.31s | Better but 2x slower |

**Finding**: Runtime scales roughly linearly with iterations. 1000 iterations (~0.16s) is sweet spot.

**3. Learning Rate Impact** (gradient descent step size):

| Learning Rate | Runtime |
|--------------|---------|
| 10 | 0.15s |
| **200** | 0.18s |
| 1000 | 0.18s |

**Finding**: Learning rate has minimal impact. Values 10-1000 all converge well.

#### Final t-SNE Configuration

```
Perplexity:     30
Max Iterations: 1000
Learning Rate:  200
Random State:   42
Metric:         euclidean
```

**Runtime**: 0.23 seconds total

#### t-SNE 3D Visualization

![t-SNE 3D Plot](tsne_plot.png)

**Observations**:
- **Excellent cluster separation**: Clear spatial separation of all 3 categories
- **Blue (Sports)** dominates left-top region
- **Green (Science)** concentrated in central-top area
- **Red (Animals)** spread along bottom-right region
- **Minimal overlap**: Very few points cross category boundaries
- **Visual quality**: Much better than PCA for exploratory analysis

## Understanding the Visualizations

### How to Interpret the PCA Plot

**What you see:**
- **Three axes**: PC1 (9.50%), PC2 (6.88%), PC3 (4.48%)
- **Heavy overlap**: Blue, green, and red dots mix throughout
- **Subtle separation**: Red dots slightly more on left side
- **Mixed clusters**: Sports and Science heavily overlap

**What it means:**
- The 3 most important variance directions only capture 20.86% of information
- 79% of distinguishing features are lost in the reduction
- Linear projection misses non-linear semantic relationships
- Categories are not well separated by variance alone

**Key insight**: *"PCA shows where variance is highest, not where meaningful patterns are."*

### How to Interpret the t-SNE Plot

**What you see:**
- **Three distinct regions**: Each color has a concentrated area
- **Green cluster (center-bottom)**: Science & Innovation sentences tightly grouped
- **Blue scattered (center-left)**: Sports sentences spread due to vocabulary variety
- **Red cluster (right)**: Animals & Pets sentences grouped together
- **Some overlap**: Expected! Shows semantic relationships

**What it means:**
- Similar sentences stay close together (local neighborhood preservation)
- Different topics are pushed apart
- Overlap indicates semantic similarity between categories
  - E.g., "veterinarian" (Animal) appears with medical/science vocabulary
  - "runner" (Sports) appears with "horse" (Animal) - both involve movement

**Key insight**: *"t-SNE shows which sentences are semantically similar, clustering by meaning rather than variance."*

### Side-by-Side Comparison

| Aspect | PCA | t-SNE |
|--------|-----|-------|
| **Visual Clarity** | ❌ Mixed | ✅ Clear clusters |
| **Topic Separation** | Minimal | Excellent |
| **Local Relationships** | Ignored | Preserved |
| **Information Preserved** | 20.86% | Not quantifiable |
| **Interpretability** | High (variance) | Low (non-linear) |
| **Speed** | 49.5 ms | 230 ms |
| **Best For** | Explaining variance | Exploring patterns |

---

## Comparative Analysis

### Quality Comparison

| Aspect | PCA | t-SNE |
|--------|-----|-------|
| **Visual Separation** | ❌ Poor | ✅ **Excellent** |
| **Cluster Cohesion** | Low (groups mixed) | **High (well-grouped)** |
| **Cluster Separation** | Low (overlapping) | **High (distinct regions)** |
| **Interpretability** | ✅ Explained variance shown | ❌ Dimensions meaningless |
| **Information Content** | 20.86% preserved | Not quantifiable |

### Performance Comparison

| Metric | PCA | t-SNE |
|--------|-----|-------|
| **Algorithm Time** | 49.5 ms | 230 ms |
| **Total Time** (with embeddings) | 2.91 s | 3.13 s |
| **Embedding Time** | 2.86 s | 2.90 s |
| **Pure Reduction** | 49.5 ms | 230 ms |
| **Speedup** | **1x (baseline)** | **0.22x (4.6x slower)** |

### Computational Complexity

| Algorithm | Time Complexity | Space Complexity | Scalability |
|-----------|-----------------|-----------------|-------------|
| **PCA** | O(n·d² + d³) | O(d²) | Excellent for high-d |
| **t-SNE** | O(n² log n) | O(n²) | Poor for large n |

**Key Insight**: For this dataset (n=110), t-SNE is only 4.6x slower. But for n=10,000 samples, t-SNE would be ~1000x slower!

## Advantages & Disadvantages

### PCA Advantages
✅ **Very fast** - Linear algebra operations (49.5 ms)
✅ **Deterministic** - Same result every time
✅ **Interpretable** - Explained variance ratios shown
✅ **Global structure** - Preserves overall data geometry
✅ **No tuning** - No hyperparameters to optimize
✅ **Scalable** - Works well on high-dimensional data
✅ **Theoretical foundation** - Well-understood mathematics

### PCA Disadvantages
❌ **Linear only** - Assumes linear relationships
❌ **Assumes variance = importance** - May miss meaningful patterns
❌ **Limited by dimensionality** - Top 3 PCs only capture 21% of data
❌ **Poor for visualization** - Heavy overlap in 3D projection
❌ **Projection artifacts** - Linear combinations may not be optimal

### t-SNE Advantages
✅ **Non-linear** - Captures complex relationships
✅ **Visual quality** - Excellent cluster separation
✅ **Local structure** - Great for exploratory analysis
✅ **Reveals patterns** - Better at finding meaningful groups
✅ **Flexible** - Works with any distance metric

### t-SNE Disadvantages
❌ **Slow** - 4.6x slower than PCA (0.23s vs 0.05s)
❌ **Scales poorly** - O(n²) complexity, unusable for large datasets
❌ **Non-deterministic** - Different results with different seeds
❌ **Hyperparameter sensitive** - Results vary with perplexity, n_iter
❌ **No interpretation** - Dimensions have no meaning
❌ **Can mislead** - Creates false clusters/patterns
❌ **Not for projection** - Can't reduce new data easily

## When to Use Each Method

### Use PCA When:
- You need **speed** (real-time applications)
- You have **large datasets** (1M+ samples)
- You want **reproducible results**
- You need to **understand variance contribution**
- You want **mathematical interpretability**
- You need to **project new data** easily
- You have **high-dimensional input** (1000+ features)

### Use t-SNE When:
- You're doing **exploratory data analysis**
- You have **small-medium datasets** (<100k samples)
- You can **afford computation time** (seconds to minutes)
- You need **visualization quality** for presentations
- You want to **find local clusters** and patterns
- You need **publication-ready plots**
- You're looking for **non-linear relationships**

## Implementation Details

### PCA Implementation (NumPy Only)

The PCA implementation in `pca_visualization.py` shows all 7 steps:

```python
1. Compute mean              → np.mean(X, axis=0)
2. Center data              → X - mean
3. Covariance matrix        → X_centered.T @ X_centered / (n-1)
4. Eigendecomposition       → np.linalg.eig(cov_matrix)
5. Sort by eigenvalues      → np.argsort(eigenvalues)[::-1]
6. Calculate explained var. → eigenvalues / sum(eigenvalues)
7. Project to 3D            → X_centered @ eigenvectors[:, :3]
```

**Key Feature**: Uses ONLY NumPy - no sklearn imports!

### t-SNE Implementation (scikit-learn)

Uses `sklearn.manifold.TSNE` with tested hyperparameters:

```python
from sklearn.manifold import TSNE

tsne = TSNE(
    n_components=3,
    perplexity=30,
    max_iter=1000,
    learning_rate=200,
    random_state=42
)
X_reduced = tsne.fit_transform(embeddings)
```

**Hyperparameter meanings**:
- `perplexity`: Size of local neighborhoods (5-50)
- `max_iter`: Number of optimization steps (≥250)
- `learning_rate`: Gradient descent step size (10-1000)
- `random_state`: Reproducibility seed

## Project Structure

```
E17_PCA_TSNE/
├── dataset.py                 # 110 sentences extracted from E16_KNN
├── pca_visualization.py       # Manual PCA implementation + 3D plot
├── tsne_visualization.py      # t-SNE with hyperparameter analysis
├── interactive_tsne.py        # Interactive menu for experimenting
├── demo_tsne.py               # Automated demo with all tests
├── pca_plot.png              # PCA 3D visualization output
├── tsne_plot.png             # t-SNE 3D visualization output
├── pyproject.toml            # Project configuration
├── uv.lock                   # Locked dependencies
├── README.md                 # This file (comprehensive guide)
├── prd.md                    # Product requirements document
├── plan.md                   # Implementation plan
├── tasks.md                  # Task checklist
└── CLAUDE.md                 # Context for Claude Code instances
```

## Key Takeaways

1. **PCA is for reduction, t-SNE is for visualization**
   - PCA: General-purpose dimensionality reduction
   - t-SNE: Specialized for 2D/3D visualization

2. **Information vs Interpretability tradeoff**
   - PCA preserves 20.86% of variance but it's spread evenly
   - t-SNE doesn't preserve variance but creates meaningful clusters

3. **Speed vs Quality tradeoff**
   - PCA: 49.5 ms, moderate visualization
   - t-SNE: 230 ms, excellent visualization

4. **Scalability matters**
   - PCA: O(n·d²) - scales well with data size
   - t-SNE: O(n²) - unusable for large datasets

5. **Both algorithms complementary**
   - Use PCA for initial analysis and new data projection
   - Use t-SNE for final visualization and exploration

## Technical Stack

- **Language**: Python 3.8+
- **Embeddings**: `sentence-transformers` (all-MiniLM-L6-v2)
- **NumPy**: Linear algebra and PCA
- **pandas**: Data manipulation
- **matplotlib**: 3D visualization
- **scikit-learn**: t-SNE only (NOT used for PCA)

## License & References

This project is educational, demonstrating:
- PCA algorithm from first principles
- t-SNE hyperparameter tuning
- Dimensionality reduction techniques
- Data visualization best practices

### References
- **PCA**: Principal Component Analysis - standard linear algebra
- **t-SNE**: "t-Distributed Stochastic Neighbor Embedding" - van der Maaten & Hinton (2008)
- **Embeddings**: sentence-transformers documentation
- **sklearn**: scikit-learn TSNE implementation

---

**Generated with Claude Code** | Project completed successfully ✓

