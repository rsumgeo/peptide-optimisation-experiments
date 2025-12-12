import json
import os
import numpy as np

from greedy_search import greedy_search
from genetic_algorithm import genetic_algorithm
from bandit_search import bandit_search
from landscape import L, AA_SIZE


RESULTS_DIR = "../results/raw"
N_RUNS = 20
BASE_SEED = 0


def run_experiments():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    greedy_finals = []
    ga_finals = []
    bandit_finals = []

    for run in range(N_RUNS):
        seed = BASE_SEED + run
        np.random.seed(seed)

        # random starting peptide
        start_seq = np.random.randint(0, AA_SIZE, size=L)

        # run methods
        g_best, _, g_x, g_y = greedy_search(start_seq.copy())
        ga_best, _, ga_x, ga_y = genetic_algorithm()
        b_best, _, b_x, b_y = bandit_search(start_seq.copy())

        greedy_finals.append(float(g_best))
        ga_finals.append(float(ga_best))
        bandit_finals.append(float(b_best))

        run_data = {
            "seed": seed,
            "greedy": {
                "final": float(g_best),
                "evals": g_x,
                "best_so_far": g_y,
            },
            "ga": {
                "final": float(ga_best),
                "evals": ga_x,
                "best_so_far": ga_y,
            },
            "bandit": {
                "final": float(b_best),
                "evals": b_x,
                "best_so_far": b_y,
            },
        }

        out_path = os.path.join(RESULTS_DIR, f"run_{run:03d}.json")
        with open(out_path, "w") as f:
            json.dump(run_data, f, indent=2)

        print(f"Saved {out_path}")

    print("\nSummary (mean final fitness):")
    print(f"Greedy: {np.mean(greedy_finals):.2f}")
    print(f"GA:     {np.mean(ga_finals):.2f}")
    print(f"Bandit: {np.mean(bandit_finals):.2f}")


if __name__ == "__main__":
    run_experiments()
