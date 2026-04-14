"""
Compare training results across methods.

Usage:
    python tools/compare_results.py
"""

import json
from pathlib import Path


def load_results(run_dir):
    results_path = Path(run_dir) / "results.json"
    if not results_path.exists():
        return None
    with open(results_path) as f:
        return json.load(f)


def main():
    runs = {
        "Ours (human demo)": "./logs/cross_embodiment_v1",
        "No demo (random z_task)": "./logs/baseline_no_demo",
        "Zero goal": "./logs/baseline_zero_goal",
        "Robot demo (upper bound)": "./logs/baseline_robot_demo",
    }

    print("=" * 80)
    print("COMPARISON: Cross-Embodiment Policy Learning from Human Video")
    print("=" * 80)
    print(f"\n{'Method':<30} {'Train Loss':<15} {'Val Loss':<15} {'Best Val':<15}")
    print("-" * 75)

    for name, run_dir in runs.items():
        results = load_results(run_dir)
        if results is None:
            print(f"{name:<30} {'(not available)'}")
            continue

        final = results[-1]
        best = min(results, key=lambda x: x['val_loss'])
        print(f"{name:<30} {final['train_loss']:<15.4f} {final['val_loss']:<15.4f} {best['val_loss']:<15.4f}")

    # Also check eval results
    print("\n\nEvaluation Results:")
    print("-" * 75)
    for name, run_dir in runs.items():
        eval_path = Path(run_dir) / "eval_results.json"
        if eval_path.exists():
            with open(eval_path) as f:
                eval_data = json.load(f)
            if "overall_mse" in eval_data:
                print(f"{name:<30} MSE={eval_data['overall_mse']:.4f}")
            elif "overall" in eval_data:
                print(f"{name:<30} Success={eval_data['overall']['rate']:.1%}")


if __name__ == "__main__":
    main()
