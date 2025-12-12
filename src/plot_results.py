import json
import os
import numpy as np
import matplotlib.pyplot as plt
from landscape import fitness, L, AA_SIZE

RAW_DIR = "../results/raw"
FIG_DIR = "../results/figures"

os.makedirs(FIG_DIR, exist_ok=True)


def load_runs():
    runs = []
    for fname in sorted(os.listdir(RAW_DIR)):
        if fname.endswith(".json"):
            with open(os.path.join(RAW_DIR, fname)) as f:
                runs.append(json.load(f))
    return runs


def plot_convergence(runs):
    methods = ["greedy", "ga", "bandit"]
    labels = {"greedy": "Greedy", "ga": "Genetic Algorithm", "bandit": "Bandit (UCB)"}

    plt.figure(figsize=(6, 4))

    for m in methods:
        # collect trajectories
        xs = []
        ys = []

        for r in runs:
            xs.append(r[m]["evals"])
            ys.append(r[m]["best_so_far"])

        # align by min length
        min_len = min(len(y) for y in ys)
        ys = np.array([y[:min_len] for y in ys])
        x = xs[0][:min_len]

        mean = ys.mean(axis=0)
        std = ys.std(axis=0)

        plt.plot(x, mean, label=labels[m])
        plt.fill_between(x, mean - std, mean + std, alpha=0.2)

    plt.xlabel("Fitness evaluations")
    plt.ylabel("Best-so-far fitness")
    plt.yscale("log")   # <-- ADD THIS
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "convergence.pdf"))
    plt.close()


def plot_final_scatter(runs):
    methods = ["greedy", "ga", "bandit"]
    labels = ["Greedy", "GA", "Bandit"]

    finals = {
        "greedy": [r["greedy"]["final"] for r in runs],
        "ga": [r["ga"]["final"] for r in runs],
        "bandit": [r["bandit"]["final"] for r in runs],
    }

    plt.figure(figsize=(5, 4))

    for i, m in enumerate(methods):
        y = finals[m]
        x = np.random.normal(i + 1, 0.04, size=len(y))  # jitter
        plt.scatter(x, y, alpha=0.7)

        mean = np.mean(y)
        plt.hlines(mean, i + 0.85, i + 1.15, linewidth=2)

    plt.xticks([1, 2, 3], labels)
    plt.ylabel("Final best fitness")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "final_fitness_scatter.pdf"))
    plt.close()

def plot_local_neighbourhood(
    n_reference_peptides=5,
):
    """
    Plot distribution of fitness changes from all single-point mutations
    around randomly sampled reference peptides.
    """

    rng = np.random.default_rng(0)
    deltas = []

    for _ in range(n_reference_peptides):
        ref = rng.integers(0, AA_SIZE, size=L)
        ref_fitness = fitness(ref)

        for i in range(L):
            for aa in range(AA_SIZE):
                if aa == ref[i]:
                    continue


                mutant = ref.copy()
                mutant[i] = aa
                delta = fitness(mutant) - ref_fitness
                deltas.append(delta)

    plt.figure(figsize=(6, 4))
    plt.hist(deltas, bins=50)
    plt.axvline(0, linestyle="--")
    plt.xlabel("Fitness change from single mutation")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "local_neighbourhood_fitness_changes.pdf"))
    plt.close()


if __name__ == "__main__":
    runs = load_runs()
    plot_convergence(runs)
    plot_final_scatter(runs)
    plot_local_neighbourhood()
    print("Saved figures to results/figures/")
