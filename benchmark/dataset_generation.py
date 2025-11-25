import numpy as np
from scipy.special import expit
import os
import pandas as pd


def topological_order_from_B(B):
    # topological ordering: processes nodes without dependencies first
    d = B.shape[0]
    indeg = (np.abs(B) > 0).sum(axis=0)  # in-degree of each node
    order = []
    S = [i for i in range(d) if indeg[i] == 0]  # nodes without dependencies
    while S:
        n = S.pop(0)
        order.append(n)
        # removes edges from n and adds nodes that are now without dependencies
        for m in range(d):
            if B[n, m] != 0:
                indeg[m] -= 1
                if indeg[m] == 0:
                    S.append(m)
    if len(order) != d:
        raise ValueError("Graph is not acyclic for data generation.")
    return order


def simulate_sem(
    B_true,
    var_types,
    n=3000,
    intercepts=None,
    noise_scale=1.0,
    snr=2.0,
):
    d = B_true.shape[0]
    if intercepts is None:
        intercepts = np.zeros(d)

    order = topological_order_from_B(B_true)
    X = np.zeros((n, d))

    for i in order:
        parents = np.where(B_true[:, i] != 0)[0]
        lin = intercepts[i]
        if len(parents) > 0:
            lin = lin + X[:, parents] @ B_true[parents, i]
        if var_types[i] == "C":
            # adjusts noise to maintain desired SNR
            signal_var = np.var(lin)
            if signal_var < 1e-10:
                noise_scale_laplace = noise_scale
            else:
                noise_var = signal_var / snr
                # Laplace
                noise_scale_laplace = np.sqrt(noise_var / 2.0)
            noise = np.random.laplace(loc=0.0, scale=noise_scale_laplace, size=n)
            X[:, i] = lin + noise
        elif var_types[i] == "D":
            # binary: uses sigmoid for probability
            p = expit(lin)
            X[:, i] = (np.random.rand(n) < p).astype(float)
        else:
            raise ValueError("var_types must contain only 'C' or 'D'.")
    return X, intercepts


def make_synthetic_numeric():
    var_types = ["C", "C", "C", "C", "C", "C"]
    d = 6
    B = np.zeros((d, d))
    B[0, 1] = 1.2
    B[0, 2] = -0.8
    B[1, 2] = 1.3
    B[1, 3] = -1.0
    B[2, 4] = 1.1
    B[3, 4] = -0.7
    B[4, 5] = 0.9
    return {"B": B, "var_types": var_types, "intercepts": np.zeros(d)}


def make_synthetic_categorical():
    var_types = ["D", "D", "D", "D", "D", "D"]
    d = 6
    B = np.zeros((d, d))
    B[0, 1] = 2.0
    B[0, 2] = -1.5
    B[1, 3] = 1.7
    B[2, 3] = -1.8
    B[3, 4] = 1.6
    B[4, 5] = 1.4
    return {"B": B, "var_types": var_types, "intercepts": np.zeros(d)}


def make_synthetic_mixed():
    var_types = ["C", "C", "D", "C", "D", "D"]
    d = 6
    B = np.zeros((d, d))
    B[0, 1] = 1.0
    B[0, 2] = 2.0
    B[1, 3] = -0.9
    B[2, 3] = 1.2
    B[2, 4] = 1.3
    B[3, 5] = -1.1
    B[1, 5] = 0.8
    return {"B": B, "var_types": var_types, "intercepts": np.zeros(d)}


def _generate_sem_dataset(
    scenario,
    n,
    seed,
    simulate_kwargs=None,
):
    if simulate_kwargs is None:
        simulate_kwargs = {}

    if seed is not None:
        np.random.seed(seed)

    X, intercepts = simulate_sem(
        scenario["B"],
        scenario["var_types"],
        n=n,
        intercepts=scenario.get("intercepts"),
        **simulate_kwargs,
    )

    return {
        "B": scenario["B"],
        "var_types": scenario["var_types"],
        "intercepts": intercepts,
        "X": X,
        "n": n,
        "seed": seed,
    }


def generate_numeric_data(n=3000, seed=None, noise_scale=1.0, snr=2.0):
    scenario = make_synthetic_numeric()
    simulate_kwargs = {"noise_scale": noise_scale, "snr": snr}
    return _generate_sem_dataset(
        scenario,
        n=n,
        seed=seed,
        simulate_kwargs=simulate_kwargs,
    )


def generate_categorical_data(n=3000, seed=None, noise_scale=1.0, snr=2.0):
    scenario = make_synthetic_categorical()
    simulate_kwargs = {"noise_scale": noise_scale, "snr": snr}
    return _generate_sem_dataset(
        scenario,
        n=n,
        seed=seed,
        simulate_kwargs=simulate_kwargs,
    )


def generate_mixed_data(n=3000, seed=None, noise_scale=1.0, snr=2.0):
    scenario = make_synthetic_mixed()
    simulate_kwargs = {"noise_scale": noise_scale, "snr": snr}
    return _generate_sem_dataset(
        scenario,
        n=n,
        seed=seed,
        simulate_kwargs=simulate_kwargs,
    )


def save_all_datasets(output_dir="datasets", n=5000, seed=3, noise_scale=1.0, snr=2.0):
    # Generates and saves all three dataset types (numeric, categorical, mixed) as CSV files
    os.makedirs(output_dir, exist_ok=True)
    
    datasets = [
        ("numeric", generate_numeric_data),
        ("categorical", generate_categorical_data),
        ("mixed", generate_mixed_data),
    ]
    
    for name, generator in datasets:
        print(f"\nGenerating {name} dataset...")
        dataset = generator(n=n, seed=seed, noise_scale=noise_scale, snr=snr)
        
        csv_path = os.path.join(output_dir, f"{name}_n{n}_seed{seed}.csv")
        df = pd.DataFrame(dataset["X"])
        df.columns = [f"X{i}" for i in range(df.shape[1])]
        df.to_csv(csv_path, index=False)
        
        print(f"Dataset saved: {csv_path}")


if __name__ == "__main__":
    save_all_datasets(output_dir="datasets", n=5000, seed=3)
