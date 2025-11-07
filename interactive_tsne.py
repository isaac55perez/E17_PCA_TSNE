"""
Interactive t-SNE Explorer
Experiment with different hyperparameters in real-time
"""

from tsne_visualization import load_embeddings, tsne_reduction, visualize_tsne
import time

def print_menu():
    """Display interactive menu"""
    print("\n" + "="*70)
    print("t-SNE INTERACTIVE EXPLORER")
    print("="*70)
    print("\n1. Test different PERPLEXITY values (local vs global)")
    print("2. Test different MAX_ITER values (convergence quality)")
    print("3. Test different LEARNING_RATE values (step size)")
    print("4. Run custom configuration")
    print("5. Batch test configurations")
    print("6. Exit")
    print("\n" + "="*70)

def test_perplexity(embeddings, data):
    """Test different perplexity values"""
    print("\nTesting PERPLEXITY impact...")
    print("-" * 70)

    perplexity_values = [5, 10, 15, 20, 30, 40, 50]
    results = []

    for perp in perplexity_values:
        print(f"\nPerplexity={perp}...")
        start = time.time()
        X_tsne, elapsed = tsne_reduction(embeddings, perplexity=perp, max_iter=1000, learning_rate=200)

        results.append({
            'perplexity': perp,
            'time': elapsed,
            'X_tsne': X_tsne
        })
        print(f"  ✓ Completed in {elapsed:.2f}s")

    # Show summary
    print("\n" + "-"*70)
    print("SUMMARY:")
    print(f"{'Perplexity':<12} {'Time (s)':<12} {'Notes'}")
    print("-"*70)
    for r in results:
        note = ""
        if r['perplexity'] <= 15:
            note = "← Local focus (tight clusters)"
        elif r['perplexity'] == 30:
            note = "← RECOMMENDED (balanced)"
        elif r['perplexity'] >= 40:
            note = "← Global focus (spread out)"

        print(f"{r['perplexity']:<12} {r['time']:<12.3f} {note}")

    return results

def test_max_iter(embeddings, data):
    """Test different max_iter values"""
    print("\nTesting MAX_ITER impact...")
    print("-" * 70)

    max_iter_values = [250, 500, 750, 1000, 1500, 2000]
    results = []

    for max_iter in max_iter_values:
        print(f"\nMax_iter={max_iter}...")
        start = time.time()
        X_tsne, elapsed = tsne_reduction(embeddings, perplexity=30, max_iter=max_iter, learning_rate=200)

        results.append({
            'max_iter': max_iter,
            'time': elapsed,
            'X_tsne': X_tsne
        })
        print(f"  ✓ Completed in {elapsed:.2f}s")

    # Show summary
    print("\n" + "-"*70)
    print("SUMMARY:")
    print(f"{'Max Iter':<12} {'Time (s)':<12} {'Quality':<15} {'Notes'}")
    print("-"*70)
    for i, r in enumerate(results):
        quality = "Low" if r['max_iter'] < 500 else "Medium" if r['max_iter'] < 1500 else "High"
        note = ""
        if r['max_iter'] == 1000:
            note = "← RECOMMENDED"

        print(f"{r['max_iter']:<12} {r['time']:<12.3f} {quality:<15} {note}")

    return results

def test_learning_rate(embeddings, data):
    """Test different learning_rate values"""
    print("\nTesting LEARNING_RATE impact...")
    print("-" * 70)

    lr_values = [10, 50, 100, 200, 500, 1000]
    results = []

    for lr in lr_values:
        print(f"\nLearning_rate={lr}...")
        start = time.time()
        X_tsne, elapsed = tsne_reduction(embeddings, perplexity=30, max_iter=1000, learning_rate=lr)

        results.append({
            'learning_rate': lr,
            'time': elapsed,
            'X_tsne': X_tsne
        })
        print(f"  ✓ Completed in {elapsed:.2f}s")

    # Show summary
    print("\n" + "-"*70)
    print("SUMMARY:")
    print(f"{'Learning Rate':<15} {'Time (s)':<12} {'Notes'}")
    print("-"*70)
    for r in results:
        note = ""
        if r['learning_rate'] < 100:
            note = "← Slow convergence"
        elif r['learning_rate'] == 200:
            note = "← RECOMMENDED (optimal)"
        else:
            note = "← Fast but risky"

        print(f"{r['learning_rate']:<15} {r['time']:<12.3f} {note}")

    return results

def custom_config(embeddings, data):
    """Run custom configuration"""
    print("\nCUSTOM CONFIGURATION")
    print("-" * 70)

    try:
        perplexity = int(input("Perplexity (5-50, default 30): ") or "30")
        max_iter = int(input("Max iterations (250-2000, default 1000): ") or "1000")
        learning_rate = int(input("Learning rate (10-1000, default 200): ") or "200")

        # Validate inputs
        perplexity = max(5, min(50, perplexity))
        max_iter = max(250, min(2000, max_iter))
        learning_rate = max(10, min(1000, learning_rate))

        print(f"\nRunning t-SNE with:")
        print(f"  - Perplexity: {perplexity}")
        print(f"  - Max iterations: {max_iter}")
        print(f"  - Learning rate: {learning_rate}")

        X_tsne, elapsed = tsne_reduction(embeddings, perplexity=perplexity,
                                        max_iter=max_iter, learning_rate=learning_rate)

        print(f"\n✓ Completed in {elapsed:.2f}s")

        groups = data['group'].values
        hyperparams = {
            'perplexity': perplexity,
            'max_iter': max_iter,
            'learning_rate': learning_rate
        }
        visualize_tsne(X_tsne, groups, elapsed, hyperparams)
        print("Plot saved as 'custom_tsne_plot.png'")

    except ValueError:
        print("Invalid input! Please enter numbers.")

def batch_test(embeddings, data):
    """Test multiple configurations"""
    print("\nBATCH TESTING CONFIGURATIONS")
    print("-" * 70)

    configs = [
        {"perplexity": 5, "max_iter": 500, "learning_rate": 200, "name": "Local clusters"},
        {"perplexity": 30, "max_iter": 500, "learning_rate": 200, "name": "Fast run"},
        {"perplexity": 30, "max_iter": 1000, "learning_rate": 200, "name": "Balanced"},
        {"perplexity": 30, "max_iter": 2000, "learning_rate": 200, "name": "High quality"},
        {"perplexity": 50, "max_iter": 1000, "learning_rate": 200, "name": "Global view"},
    ]

    results = []

    for i, config in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}] Testing: {config['name']}")
        print(f"  Config: perp={config['perplexity']}, iter={config['max_iter']}, lr={config['learning_rate']}")

        start = time.time()
        X_tsne, elapsed = tsne_reduction(embeddings, perplexity=config['perplexity'],
                                        max_iter=config['max_iter'],
                                        learning_rate=config['learning_rate'])

        results.append({
            'name': config['name'],
            'perplexity': config['perplexity'],
            'max_iter': config['max_iter'],
            'learning_rate': config['learning_rate'],
            'time': elapsed,
            'X_tsne': X_tsne
        })
        print(f"  ✓ Time: {elapsed:.2f}s")

    # Summary
    print("\n" + "="*70)
    print("BATCH SUMMARY:")
    print("="*70)
    print(f"{'Configuration':<25} {'Params':<40} {'Time'}")
    print("-"*70)
    for r in results:
        params = f"p={r['perplexity']}, i={r['max_iter']}, lr={r['learning_rate']}"
        print(f"{r['name']:<25} {params:<40} {r['time']:.2f}s")

    return results

def main():
    """Main interactive loop"""
    print("\n" + "#"*70)
    print("# LOADING DATA...")
    print("#"*70)

    embeddings, data = load_embeddings()
    print(f"✓ Loaded {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]}")

    while True:
        print_menu()
        choice = input("\nSelect option (1-6): ").strip()

        if choice == "1":
            results = test_perplexity(embeddings, data)
            save = input("\nVisualize best result? (y/n): ").lower() == 'y'
            if save:
                best = min(results, key=lambda x: abs(x['perplexity'] - 30))
                groups = data['group'].values
                hyperparams = {'perplexity': best['perplexity'], 'max_iter': 1000, 'learning_rate': 200}
                visualize_tsne(best['X_tsne'], groups, 0, hyperparams)

        elif choice == "2":
            results = test_max_iter(embeddings, data)
            save = input("\nVisualize best result? (y/n): ").lower() == 'y'
            if save:
                best = results[2]  # 1000 iterations
                groups = data['group'].values
                hyperparams = {'perplexity': 30, 'max_iter': best['max_iter'], 'learning_rate': 200}
                visualize_tsne(best['X_tsne'], groups, 0, hyperparams)

        elif choice == "3":
            results = test_learning_rate(embeddings, data)
            save = input("\nVisualize best result? (y/n): ").lower() == 'y'
            if save:
                best = min(results, key=lambda x: abs(x['learning_rate'] - 200))
                groups = data['group'].values
                hyperparams = {'perplexity': 30, 'max_iter': 1000, 'learning_rate': best['learning_rate']}
                visualize_tsne(best['X_tsne'], groups, 0, hyperparams)

        elif choice == "4":
            custom_config(embeddings, data)

        elif choice == "5":
            results = batch_test(embeddings, data)

        elif choice == "6":
            print("\nGoodbye! 👋\n")
            break

        else:
            print("Invalid choice! Please select 1-6.")

if __name__ == "__main__":
    main()
