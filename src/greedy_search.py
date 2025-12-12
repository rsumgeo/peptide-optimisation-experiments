from landscape import fitness, synergy_info, L, AA, AA_SIZE


def greedy_search(seq, max_steps=30, debug=False):
    current = seq.copy()
    current_score = fitness(current)

    # ---- NEW: tracking ----
    eval_count = 1
    evals = [eval_count]
    best = current_score
    best_so_far = [best]
    # ----------------------

    for step in range(max_steps):

        best_improvement = 0
        best_seq = current
        best_candidate_score = current_score

        for i in range(L):
            for aa in AA:
                if aa == current[i]:
                    continue

                new_seq = current.copy()
                new_seq[i] = aa
                new_score = fitness(new_seq)

                # ---- NEW: eval counting ----
                eval_count += 1
                # ---------------------------

                improvement = new_score - current_score

                if improvement > best_improvement:
                    best_improvement = improvement
                    best_seq = new_seq
                    best_candidate_score = new_score

                    # Detect synergy for debugging
                    pair_hit, triple_hit = synergy_info(new_seq)
                    if debug and (pair_hit or triple_hit):
                        print(
                            f"[Greedy] Synergy hit at step {step}: "
                            f"seq={new_seq}, score={new_score}"
                        )

        # Move to the best neighbour if improvement exists
        if best_improvement > 0:
            current = best_seq
            current_score = best_candidate_score
            best = max(best, current_score)

            evals.append(eval_count)
            best_so_far.append(best)
        else:
            break

    return best, current, evals, best_so_far

