import pandas as pd

def save_results(results, filepath="results/metrics_summary.csv"):
    df = pd.DataFrame(results).T
    df.to_csv(filepath, index=True)
    print(f"Results saved to {filepath}")

def print_results(results):
    for model, metrics in results.items():
        print(f"{model}: R2={metrics['avg_r2']:.4f}, MSE={metrics['avg_mse']:.4f}")
