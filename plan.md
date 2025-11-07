# Implementation Plan
## E17_PCA_TSNE: 3D Dimensionality Reduction & Visualization

### Phase 1: Project Setup & Dataset Creation

**Objective**: Initialize project structure and prepare data

#### Tasks:
1. Create `pyproject.toml`
   - Define project metadata
   - List dependencies: sentence-transformers, pandas, numpy, matplotlib, scikit-learn
   - Set Python version requirement (>=3.8)

2. Extract dataset from E16_KNN
   - Create `dataset.py`
   - Extract 90 training sentences (30 per category: S, I, A)
   - Extract 20 test sentences
   - Create helper functions: `get_training_data()`, `get_test_data()`, `get_all_data()`
   - Test data loading

3. Set up uv environment
   - Run `uv sync` to create virtual environment
   - Install all dependencies
   - Generate `uv.lock` file

---

### Phase 2: PCA Implementation (NumPy Only)

**Objective**: Implement PCA completely from scratch using NumPy

#### Create `pca_visualization.py` with the following components:

**2.1 Load Embeddings Function**
- Load 110 sentences from dataset.py
- Generate 384-dimensional embeddings using `all-MiniLM-L6-v2` model
- Return embeddings array and data DataFrame

**2.2 Manual PCA Implementation Function**
Implement 7 steps with detailed output:

1. **Compute Mean**
   - Calculate mean of embeddings across all samples
   - Display mean shape

2. **Center Data**
   - Subtract mean from each embedding vector
   - Verify centering by checking mean is near zero

3. **Compute Covariance Matrix**
   - Formula: C = (X_centered.T @ X_centered) / (n-1)
   - Display covariance matrix shape and properties

4. **Compute Eigenvalues & Eigenvectors**
   - Use `np.linalg.eig()` on covariance matrix
   - Verify symmetric eigendecomposition

5. **Sort by Importance**
   - Sort eigenvalues in descending order
   - Reorder eigenvectors accordingly
   - Show top 10 eigenvalues

6. **Calculate Explained Variance**
   - Total variance: sum of all eigenvalues
   - Explained variance ratio: eigenvalues / total variance
   - Cumulative variance: cumsum of explained variance
   - Display variance for PC1, PC2, PC3 and total

7. **Project onto Top 3 PCs**
   - Select top 3 eigenvectors (principal components)
   - Project centered data: X_projected = X_centered @ principal_components
   - Verify output shape is (110, 3)

**2.3 Visualization Function**
- Create 3D scatter plot
- Color by groups (S=blue, I=green, A=red)
- Display explained variance percentages on axes
- Show cumulative preserved information in title
- Save as `pca_plot.png`

**2.4 Main Execution**
- Load embeddings
- Apply PCA algorithm
- Create visualization
- Display timing information
- Show all mathematical steps

---

### Phase 3: t-SNE Implementation & Hyperparameter Analysis

**Objective**: Apply t-SNE and analyze computational costs

#### Create `tsne_visualization.py` with the following components:

**3.1 Load Embeddings Function**
- Load same 110 embeddings as PCA
- Return embeddings and data

**3.2 Hyperparameter Analysis Function**
Test different parameter combinations and measure runtime:

1. **Perplexity Testing**
   - Test values: [5, 15, 30, 50]
   - Keep n_iter=1000, learning_rate=200 fixed
   - Measure runtime for each
   - Display results in table

2. **n_iter Testing**
   - Test values: [500, 1000, 2000]
   - Keep perplexity=30, learning_rate=200 fixed
   - Measure runtime for each
   - Display results in table

3. **Learning Rate Testing**
   - Test values: [10, 200, 1000]
   - Keep perplexity=30, n_iter=1000 fixed
   - Measure runtime for each
   - Display results in table

**3.3 Document Hyperparameters**
For each hyperparameter, explain:
- **Perplexity**: Balance between local/global structure (5-50 range)
- **n_iter**: Number of optimization iterations (min 250, recommended 1000+)
- **learning_rate**: Gradient descent step size (typical 10-1000)
- **early_exaggeration**: Cluster tightness (default 12.0)
- **metric**: Distance metric (euclidean)

**3.4 Apply t-SNE with Optimal Hyperparameters**
- Use best configuration from analysis
- Recommended: perplexity=30, n_iter=1000, learning_rate=200
- Measure total runtime

**3.5 Visualization Function**
- Create 3D scatter plot with same color scheme as PCA
- Display hyperparameters in title
- Display runtime in title
- Save as `tsne_plot.png`

**3.6 Main Execution**
- Load embeddings
- Analyze hyperparameters
- Apply optimal t-SNE
- Create visualization
- Display hyperparameter analysis table

---

### Phase 4: Documentation & Comparative Analysis

**Objective**: Create comprehensive documentation and analysis

#### 4.1 Create README.md
- Project overview
- Installation instructions (`uv sync`)
- How to run PCA visualization
- How to run t-SNE visualization
- PCA Results section with:
  - Explained variance percentages
  - Top eigenvalues
  - Runtime information
  - Visualization (embedded image)
- t-SNE Results section with:
  - Hyperparameter analysis table
  - Best configuration
  - Runtime information
  - Visualization (embedded image)
- Comparative Analysis:
  - Quality comparison (visual separation, cluster cohesion)
  - Performance comparison (runtime, memory)
  - PCA advantages/disadvantages
  - t-SNE advantages/disadvantages
  - Recommendations for when to use each method

#### 4.2 Comparative Analysis Details

**Quality Metrics:**
- Visual cluster separation (how well groups are separated)
- Within-group distances (cluster cohesion)
- Between-group distances (cluster separation)
- Interpretability of dimensions

**Performance Metrics:**
- Total runtime (seconds)
- Computational complexity (O notation)
- Memory usage implications
- Scalability to larger datasets

**PCA Analysis:**
- **Pros**:
  - Very fast (O(n*d²) with d << n)
  - Deterministic and reproducible
  - Interpretable components (explained variance)
  - Good at preserving global structure
  - No hyperparameter tuning needed
  - Linear transformation, mathematically simple

- **Cons**:
  - Assumes linear relationships
  - May miss complex non-linear patterns
  - Only uses variance as measure of importance
  - Top 3 PCs might not capture optimal separation

**t-SNE Analysis:**
- **Pros**:
  - Excellent at revealing non-linear relationships
  - Often produces visually clear, well-separated clusters
  - Great for exploratory data analysis
  - Captures local structure well

- **Cons**:
  - Much slower computation (especially for large datasets)
  - Non-deterministic (depends on random initialization)
  - Very sensitive to hyperparameters
  - Can create misleading patterns/clusters
  - Doesn't preserve global structure reliably
  - Explained variance not available
  - Difficult to interpret what dimensions mean

#### 4.3 Create Other Documentation
- `prd.md` - Product requirements (already included)
- `plan.md` - This implementation plan
- `tasks.md` - Task checklist with completion status
- `CLAUDE.md` - Context file for future Claude Code instances

#### 4.4 Generate uv.lock File
- Run `uv sync` to create lock file
- Include all transitive dependencies
- Ensure reproducibility across environments

---

### Phase 5: Project Finalization

**Objective**: Complete project and ensure everything works

#### Tasks:
1. Verify all scripts run without errors
2. Generate both 3D visualizations
3. Collect all metrics and results
4. Update README with actual results
5. Create uv.lock file
6. Verify CLAUDE.md has all necessary context
7. Final project structure check

---

### Key Implementation Details

#### NumPy PCA Without sklearn
```
Important: Do NOT use sklearn.decomposition.PCA
Use ONLY numpy operations:
- np.mean() for mean computation
- Matrix subtraction for centering
- @ operator for matrix multiplication (covariance)
- np.linalg.eig() for eigendecomposition
- np.argsort() for sorting eigenvalues
- @ operator again for projection
```

#### Visualization Consistency
- Both PCA and t-SNE plots use same color scheme:
  - S (Sports) = Blue
  - I (Science & Innovation) = Green
  - A (Animals & Pets) = Red
- Both are 3D scatter plots
- Both show legends and grid

#### Performance Measurement
- Use `time.time()` to measure execution time
- Measure from start to finish of algorithm
- Also measure total time including embedding generation
- Display both in results

---

### Success Criteria

✓ PCA implemented completely from scratch using NumPy
✓ All 7 PCA steps shown and explained
✓ Eigenvalues and explained variance displayed
✓ Both 3D visualizations created and saved
✓ Hyperparameter analysis table generated
✓ Performance metrics collected
✓ Comprehensive README with results and analysis
✓ Clear advantages/disadvantages documented
✓ uv.lock file created
✓ All code is well-documented

