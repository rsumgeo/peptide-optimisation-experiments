import numpy as np
from landscape import L, AA_SIZE, fitness, synergy_info


def genetic_algorithm(
    pop_size=400,
    generations=500,
    mutation_rate=0.35,
    debug=False
):
    """
    Mutation-only evolutionary algorithm.
    No crossover (biologically implausible & destroys synergy progress).
    Preserves gradual multi-step mutation accumulation.
    """

    # -------------------------
    # Initialise population
    # -------------------------
    pop = np.random.randint(0, AA_SIZE, size=(pop_size, L))

    # ---- NEW: tracking ----
    eval_count = 0
    evals = []
    best_so_far = []
    best_global = -np.inf
    best_ind_global = None
    # ----------------------

    for gen in range(generations):

        # -------------------------
        # Evaluate fitness
        # -------------------------
        fit_vals = np.array([fitness(ind) for ind in pop])
        eval_count += pop_size

        # Select top 50%
        survivors_idx = np.argsort(fit_vals)[-pop_size // 2:]
        survivors = pop[survivors_idx]

        # Elitism: keep best
        best_ind = survivors[-1]
        best_score = fitness(best_ind)
        eval_count += 1

        # ---- NEW: best-so-far ----
        if best_score > best_global:
            best_global = best_score
            best_ind_global = best_ind.copy()

        evals.append(eval_count)
        best_so_far.append(best_global)
        # --------------------------

        # -------------------------
        # Reproduce survivors
        # -------------------------
        new_pop = []
        for _ in range(pop_size):
            parent = survivors[np.random.randint(len(survivors))].copy()

            # mutation-only evolution
            for pos in range(L):
                if np.random.rand() < mutation_rate:
                    parent[pos] = np.random.randint(0, AA_SIZE)

            new_pop.append(parent)

        pop = np.array(new_pop)

        # Debug: detect synergy discovery
        if debug:
            pair_hit, triple_hit = synergy_info(best_ind)
            if triple_hit:
                print(
                    f"[GA][GEN {gen}] TRIPLE synergy found! "
                    f"Score={best_score}, seq={best_ind}"
                )
            elif pair_hit:
                print(
                    f"[GA][GEN {gen}] Pair synergy found! "
                    f"Score={best_score}, seq={best_ind}"
                )

    # -------------------------
    # Final evaluation
    # -------------------------
    final_scores = np.array([fitness(ind) for ind in pop])
    eval_count += pop_size

    best_idx = np.argmax(final_scores)
    best_ind = pop[best_idx]
    best_score = final_scores[best_idx]

    if best_score > best_global:
        best_global = best_score
        best_ind_global = best_ind.copy()

    evals.append(eval_count)
    best_so_far.append(best_global)

    if debug:
        ph, th = synergy_info(best_ind)
        print(
            f"[GA][Final] Score={best_score}, "
            f"synergy={ph, th}, seq={best_ind}"
        )

    return best_global, best_ind_global, evals, best_so_far

