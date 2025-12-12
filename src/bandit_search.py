import numpy as np
from landscape import fitness, synergy_info, L, AA_SIZE, AA


def bandit_search(seq, steps=200, alpha=1.2, debug=False):
    seq = seq.copy()
    current_score = fitness(seq)

    # ---- NEW: tracking ----
    eval_count = 1
    evals = [eval_count]
    best = current_score
    best_so_far = [best]
    # -----------------------

    # Each position is an arm
    k = L
    counts = np.zeros(k) + 1e-6
    rewards = np.zeros(k)

    for step in range(steps):

        # Compute UCB index
        ucb = rewards / counts + alpha * np.sqrt(
            np.log(step + 1 + 1e-9) / counts
        )
        position = np.argmax(ucb)

        # Mutate at chosen position
        new_seq = seq.copy()
        new_seq[position] = np.random.randint(0, AA_SIZE)
        new_score = fitness(new_seq)

        # ---- NEW: eval counting ----
        eval_count += 1
        # ---------------------------

        delta = new_score - current_score

        # Always accept (Option C)
        seq = new_seq
        current_score = new_score

        # Reward shaping to avoid all-zero collapse
        reward = max(0, delta + 0.5)

        # Update bandit statistics
        counts[position] += 1
        rewards[position] += reward

        # ---- NEW: best-so-far tracking ----
        best = max(best, current_score)
        evals.append(eval_count)
        best_so_far.append(best)
        # ----------------------------------

        # Debug: detect synergy
        if debug:
            pair, triple = synergy_info(seq)
            if pair or triple:
                print(
                    f"[Bandit][Step {step}] Synergy hit: "
                    f"score={current_score}, seq={seq}, synergy=({pair},{triple})"
                )

        # Debug: periodic UCB prints
        if debug and step % 10 == 0:
            print(
                f"[Bandit][Step {step}] UCB={ucb}, "
                f"seq={seq}, score={current_score}"
            )

    return best, seq, evals, best_so_far

