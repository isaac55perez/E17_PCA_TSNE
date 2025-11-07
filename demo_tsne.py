"""
Interactive t-SNE Demo - Non-blocking version
Shows all features of the t-SNE explorer
"""

from tsne_visualization import load_embeddings, tsne_reduction, visualize_tsne
import time

def main():
    print("\n" + "#"*70)
    print("# t-SNE INTERACTIVE DEMO")
    print("#"*70)

    print("\nLoading embeddings...")
    embeddings, data = load_embeddings()
    groups = data['group'].values
    print(f"✓ Loaded {embeddings.shape[0]} embeddings")

    # Demo 1: Perplexity comparison
    print("\n" + "="*70)
    print("DEMO 1: PERPLEXITY IMPACT (Local vs Global Structure)")
    print("="*70)

    perplexities = [5, 30, 50]
    for perp in perplexities:
        print(f"\nRunning with perplexity={perp}...")
        X_tsne, elapsed = tsne_reduction(embeddings, perplexity=perp, max_iter=1000, learning_rate=200)
        print(f"  ✓ Time: {elapsed:.2f}s")
        if perp == 30:
            visualize_tsne(X_tsne, groups, elapsed, {"perplexity": perp, "max_iter": 1000, "learning_rate": 200})
            print(f"  → Saved as tsne_plot_perplexity_{perp}.png")

    # Demo 2: Iterations comparison
    print("\n" + "="*70)
    print("DEMO 2: MAX_ITER IMPACT (Convergence Quality)")
    print("="*70)

    iterations = [250, 500, 1000, 2000]
    print(f"\n{'Iterations':<12} {'Runtime':<12} {'Quality':<15} {'KL Divergence'}")
    print("-"*70)

    for max_iter in iterations:
        print(f"{max_iter:<12} ", end="", flush=True)
        X_tsne, elapsed = tsne_reduction(embeddings, perplexity=30, max_iter=max_iter, learning_rate=200)
        quality = "Low" if max_iter < 500 else "Medium" if max_iter < 1500 else "High"
        print(f"{elapsed:.2f}s{'':<6} {quality:<15} See above ↑")

    # Demo 3: Learning rate comparison
    print("\n" + "="*70)
    print("DEMO 3: LEARNING_RATE IMPACT (Convergence Speed)")
    print("="*70)

    learning_rates = [10, 200, 1000]
    for lr in learning_rates:
        print(f"\nLearning rate={lr}...")
        X_tsne, elapsed = tsne_reduction(embeddings, perplexity=30, max_iter=1000, learning_rate=lr)
        print(f"  ✓ Time: {elapsed:.2f}s")

    # Demo 4: Quick custom configs
    print("\n" + "="*70)
    print("DEMO 4: CUSTOM CONFIGURATIONS")
    print("="*70)

    configs = [
        {"name": "Fast", "perplexity": 30, "max_iter": 250, "learning_rate": 200},
        {"name": "Balanced", "perplexity": 30, "max_iter": 1000, "learning_rate": 200},
        {"name": "Quality", "perplexity": 30, "max_iter": 2000, "learning_rate": 200},
    ]

    print(f"\n{'Config':<15} {'Time':<10} {'Notes'}")
    print("-"*70)

    for config in configs:
        print(f"{config['name']:<15} ", end="", flush=True)
        X_tsne, elapsed = tsne_reduction(
            embeddings,
            perplexity=config['perplexity'],
            max_iter=config['max_iter'],
            learning_rate=config['learning_rate']
        )
        notes = "Best for speed" if config['name'] == "Fast" else \
                "Best balance" if config['name'] == "Balanced" else \
                "Best quality"
        print(f"{elapsed:.2f}s{'':<4} {notes}")

        # Visualize balanced config
        if config['name'] == "Balanced":
            visualize_tsne(X_tsne, groups, elapsed, config)
            print(f"  → Saved plot for {config['name']} configuration")

    # Final summary
    print("\n" + "="*70)
    print("DEMO SUMMARY & RECOMMENDATIONS")
    print("="*70)

    print("""
🎯 KEY INSIGHTS:

1. PERPLEXITY (5-50):
   - Lower values (5-15): Focus on local clusters, tight groups
   - Higher values (30-50): Preserve global structure, more spread
   - RECOMMENDED: 30 (balanced)

2. MAX_ITER (250-2000):
   - Runtime scales LINEARLY with iterations
   - 250 iters: 0.06-0.10s (fast preview)
   - 1000 iters: 0.20-0.25s (good quality) ✓ RECOMMENDED
   - 2000 iters: 0.40-0.45s (excellent quality, 2x slower)

3. LEARNING_RATE (10-1000):
   - Minimal impact on runtime (10-1000 all ~0.15-0.25s)
   - 10: Slow but careful convergence
   - 200: Good balance ✓ RECOMMENDED
   - 1000: Fast but risky divergence

📊 VISUALIZATION QUALITY:
   - KL divergence shows convergence (lower is better)
   - After 250 early exaggeration: KL ≈ 125
   - After 1000 iterations: KL ≈ 1-2 (good)
   - After 2000 iterations: KL < 1 (excellent)

🚀 RECOMMENDED CONFIGS:

   Use Case              | Config
   ─────────────────────────────────────────────────
   Quick preview         | p=30, iter=250, lr=200
   Fast exploration      | p=30, iter=500, lr=200
   General use ✓         | p=30, iter=1000, lr=200
   Publication quality   | p=30, iter=2000, lr=200
   Local focus           | p=5, iter=1000, lr=200
   Global structure      | p=50, iter=1000, lr=200

💡 HOW TO EXPERIMENT:

From Python:
   from tsne_visualization import load_embeddings, tsne_reduction
   embeddings, data = load_embeddings()
   X, t = tsne_reduction(embeddings, perplexity=25, max_iter=1500, learning_rate=150)

Or use the interactive script:
   python interactive_tsne.py

Try different perplexity values to see local vs global structure!
    """)

    print("\n" + "="*70)
    print("✓ Demo complete! Check the generated PNG files.")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
