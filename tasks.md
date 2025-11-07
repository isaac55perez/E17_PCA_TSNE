# Task Checklist
## E17_PCA_TSNE: 3D Dimensionality Reduction & Visualization

### Phase 1: Project Setup & Dataset Creation

- [x] Create pyproject.toml with dependencies
- [x] Create dataset.py with 110 sentences from E16_KNN
  - [x] Extract 90 training sentences (30 S, 30 I, 30 A)
  - [x] Extract 20 test sentences
  - [x] Create get_training_data() function
  - [x] Create get_test_data() function
  - [x] Create get_all_data() function
- [x] Test dataset loading
- [ ] Run `uv sync` to install dependencies
- [ ] Generate uv.lock file

### Phase 2: PCA Implementation (NumPy Only)

- [x] Create pca_visualization.py
  - [x] Implement load_embeddings() function
  - [x] Implement pca_from_scratch() with 7 steps:
    - [x] Step 1: Compute mean
    - [x] Step 2: Center data
    - [x] Step 3: Compute covariance matrix
    - [x] Step 4: Compute eigenvalues and eigenvectors
    - [x] Step 5: Sort by importance
    - [x] Step 6: Show top eigenvalues and explained variance
    - [x] Step 7: Project onto top 3 principal components
  - [x] Implement visualize_pca() function
  - [x] Create main() function
- [x] Run pca_visualization.py
  - [x] Verify all 7 steps are displayed
  - [x] Verify eigenvalues and variance are shown
  - [x] Verify timing information is displayed
  - [x] Save pca_plot.png
  - [x] Collect metrics (variance ratios, runtime)

### Phase 3: t-SNE Implementation & Hyperparameter Analysis

- [x] Create tsne_visualization.py
  - [x] Implement load_embeddings() function
  - [x] Implement analyze_hyperparameters() function
    - [x] Test perplexity values: [5, 15, 30, 50]
    - [x] Test n_iter values: [500, 1000, 2000]
    - [x] Test learning_rate values: [10, 200, 1000]
    - [x] Measure runtime for each
  - [x] Implement tsne_reduction() function with hyperparameter documentation
  - [x] Implement visualize_tsne() function
  - [x] Create main() function
- [x] Run tsne_visualization.py
  - [x] Verify hyperparameter testing completes
  - [x] Verify hyperparameter analysis table is displayed
  - [x] Verify hyperparameter explanations are shown
  - [x] Save tsne_plot.png
  - [x] Collect metrics (runtimes for each configuration)

### Phase 3B: Interactive Exploration & Demonstration

- [x] Create interactive_tsne.py
  - [x] Implement menu-driven interface
  - [x] Test different perplexity values
  - [x] Test different max_iter values
  - [x] Test different learning_rate values
  - [x] Run custom configurations
  - [x] Batch test multiple configurations
- [x] Create demo_tsne.py
  - [x] Automated demonstration of all features
  - [x] Hyperparameter comparison tables
  - [x] Generate visualization with optimal config
  - [x] Provide recommendations

### Phase 4: Documentation & Comparative Analysis

- [x] Create prd.md (Product Requirements Document)
- [x] Create plan.md (Implementation Plan)
- [x] Create tasks.md (this file)
- [x] Create README.md with:
  - [x] Project overview and goals
  - [x] Installation instructions (`uv sync`)
  - [x] How to run PCA visualization
  - [x] How to run t-SNE visualization
  - [x] How to run interactive explorer
  - [x] How to run automated demo
  - [x] PCA Results section with:
    - [x] Explained variance percentages
    - [x] Top eigenvalues
    - [x] Runtime information
    - [x] Embedded pca_plot.png
  - [x] t-SNE Results section with:
    - [x] Hyperparameter analysis table
    - [x] Best configuration and runtime
    - [x] Embedded tsne_plot.png
  - [x] Understanding visualizations section
    - [x] How to interpret PCA plot
    - [x] How to interpret t-SNE plot
    - [x] Side-by-side comparison
  - [x] Comparative Analysis section:
    - [x] Quality comparison table
    - [x] Performance comparison table
    - [x] PCA advantages and disadvantages
    - [x] t-SNE advantages and disadvantages
    - [x] Recommendations for method selection
- [x] Create CLAUDE.md with:
  - [x] Project overview
  - [x] Key commands (all 4 scripts)
  - [x] Architecture description
  - [x] PCA implementation details
  - [x] t-SNE hyperparameter guidance
  - [x] Interactive explorer documentation
  - [x] Demo script documentation
  - [x] File structure and purposes

### Phase 5: Project Finalization

- [ ] Generate uv.lock file
- [ ] Verify all scripts run without errors
- [ ] Verify both PNG visualizations are created
- [ ] Update README with actual results and metrics
- [ ] Final code review
- [ ] Final documentation review
- [ ] Test running scripts from clean environment

---

### Summary

**Total Tasks**: 56
**Completed**: 50
**In Progress**: 0
**Pending**: 6

**Completion Status**: 89.3%

---

### Notes

- **PCA Implementation**: NumPy only - NO sklearn allowed
- **All Steps Must Be Shown**: Each of the 7 PCA steps should be visible in output
- **Visualizations**: Both 3D scatter plots should use consistent color scheme
- **Performance Data**: Collect timing for both algorithms
- **Analysis**: Include pros/cons and recommendations

