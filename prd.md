# Product Requirements Document (PRD)
## E17_PCA_TSNE: 3D Dimensionality Reduction & Visualization

### 1. Project Overview

This project demonstrates and compares two popular dimensionality reduction techniques for visualizing high-dimensional sentence embeddings in 3D space:

1. **PCA (Principal Component Analysis)** - Implemented from scratch using NumPy
2. **t-SNE (t-Distributed Stochastic Neighbor Embedding)** - Using scikit-learn

The project uses 110 sentences (90 training + 20 test) across 3 categories:
- **S (Sports)**: Sports-related sentences
- **I (Science & Innovation)**: Technology and research sentences
- **A (Animals & Pets)**: Animal-related sentences

### 2. Project Goals

1. Implement PCA algorithm completely from scratch using NumPy
   - Demonstrate each step of the algorithm
   - Show eigenvalues and explained variance
   - Visualize results in 3D space

2. Apply t-SNE for dimensionality reduction
   - Test different hyperparameters (perplexity, n_iter, learning_rate)
   - Measure computational costs
   - Compare with PCA results

3. Provide comprehensive analysis
   - Compare visualization quality between methods
   - Document performance metrics (runtime, memory)
   - Explain advantages and disadvantages of each method

### 3. Technical Requirements

#### Dataset
- 110 sentences total (from E16_KNN project)
- 90 training sentences (30 per category)
- 20 test sentences
- Source: Extracted from `../E16_KNN/knn_classifier.py`

#### Embeddings
- Model: `all-MiniLM-L6-v2`
- Dimension: 384-dimensional vectors
- Generation: Using sentence-transformers library

#### PCA Implementation
- **Requirement**: Use ONLY NumPy (NO sklearn)
- **Steps to implement and show**:
  1. Compute mean of embeddings
  2. Center data (subtract mean)
  3. Compute covariance matrix
  4. Compute eigenvalues and eigenvectors
  5. Sort eigenvalues by importance
  6. Calculate explained variance for each component
  7. Project data onto top 3 principal components
  8. Visualize with explained variance ratios

#### t-SNE Implementation
- Use `sklearn.manifold.TSNE`
- Test hyperparameter combinations:
  - perplexity: [5, 15, 30, 50]
  - n_iter: [500, 1000, 2000]
  - learning_rate: [10, 200, 1000]
- Measure runtime for each combination
- Use best hyperparameters for final visualization

#### Visualization
- 3D scatter plots for both methods
- Color coding by original group (S/I/A):
  - Blue: Sports
  - Green: Science & Innovation
  - Red: Animals & Pets
- Display relevant metrics in plot titles

### 4. Deliverables

#### Code Files
1. `dataset.py` - Data extraction and loading
2. `pca_visualization.py` - PCA implementation and visualization
3. `tsne_visualization.py` - t-SNE analysis and visualization

#### Documentation Files
1. `README.md` - User guide with results and analysis
2. `prd.md` - This file (requirements)
3. `plan.md` - Implementation plan
4. `tasks.md` - Task checklist
5. `CLAUDE.md` - Context for future Claude Code instances

#### Output Files
1. `pca_plot.png` - 3D PCA visualization
2. `tsne_plot.png` - 3D t-SNE visualization

#### Configuration Files
1. `pyproject.toml` - Project metadata and dependencies
2. `uv.lock` - Locked dependency versions

### 5. Success Metrics

1. **PCA Implementation**
   - ✓ Manual implementation using only NumPy
   - ✓ All 7 steps clearly implemented and displayed
   - ✓ Eigenvalues and explained variance shown
   - ✓ Cumulative variance preserved calculated
   - ✓ 3D visualization created with color coding

2. **t-SNE Analysis**
   - ✓ Hyperparameter testing completed
   - ✓ Runtime comparisons documented
   - ✓ Best hyperparameters identified
   - ✓ 3D visualization created with color coding

3. **Comparative Analysis**
   - ✓ Quality assessment (visual separation, cluster clarity)
   - ✓ Performance comparison (runtime, memory)
   - ✓ Advantages and disadvantages documented
   - ✓ Recommendations for method selection provided

4. **Documentation**
   - ✓ Clear instructions for running both visualizations
   - ✓ Results and analysis included in README
   - ✓ All mathematical steps explained
   - ✓ Hyperparameter explanations provided

### 6. Project Dependencies

**Required Libraries:**
- `sentence-transformers` - For embedding generation
- `numpy` - For PCA implementation
- `pandas` - For data manipulation
- `matplotlib` - For 3D visualization
- `scikit-learn` - For t-SNE only

**Package Manager:**
- `uv` - For dependency management

### 7. Project Timeline

1. **Phase 1**: Setup & Dataset Creation
   - Create pyproject.toml
   - Extract dataset from E16_KNN
   - Set up uv environment

2. **Phase 2**: PCA Implementation
   - Implement PCA algorithm from scratch
   - Create visualization
   - Document all steps

3. **Phase 3**: t-SNE Analysis
   - Implement hyperparameter testing
   - Create visualization
   - Document findings

4. **Phase 4**: Documentation & Analysis
   - Create comprehensive README
   - Document comparative analysis
   - Explain advantages/disadvantages
   - Create CLAUDE.md context file

### 8. Output Examples

**PCA Results:**
- Explained variance (PC1, PC2, PC3): [X%, Y%, Z%]
- Total preserved information: [X+Y+Z]%
- Runtime: [X] seconds

**t-SNE Results:**
- Hyperparameter test results table
- Optimal perplexity: 30
- Optimal n_iter: 1000
- Optimal learning_rate: 200
- Runtime: [X] seconds

**Comparison:**
- PCA Advantages: Fast, deterministic, interpretable
- PCA Disadvantages: Assumes linearity, may miss complex patterns
- t-SNE Advantages: Reveals non-linear patterns, visually clear clusters
- t-SNE Disadvantages: Slow, non-deterministic, hard to interpret

