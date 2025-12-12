import numpy as np

# ------------------------------------------------------
# Reproducibility
# ------------------------------------------------------
np.random.seed(1)

# ------------------------------------------------------
# Landscape parameters
# ------------------------------------------------------
L = 9               # peptide length
AA_SIZE = 20        # amino-acid alphabet
AA = list(range(AA_SIZE))

# ------------------------------------------------------
# Base additive landscape
# ------------------------------------------------------
# Shallow hill: greedy can climb it but it is not globally useful.
preferred = np.random.randint(0, AA_SIZE, size=L)

# ------------------------------------------------------
# Offset helper
# ------------------------------------------------------
def offset(x, d):
    """Return amino-acid index offset by d, wrapped 0..AA_SIZE-1."""
    return (x + d) % AA_SIZE

# ------------------------------------------------------
# Synergy clusters: placed FAR from local additive hill,
# so greedy cannot stumble into them.
#
# GA (or any multi-step optimiser) *can* reach them.
# ------------------------------------------------------

# Coordinated pair synergy (requires 2+ correct mutations)
synergy_pairs = [(2, 7), (1, 5)]
synergy_targets = [
    (offset(preferred[2], 7), offset(preferred[7], 11)),
    (offset(preferred[1], 9), offset(preferred[5], 13)),
]

SYNERGY_BONUS = 20

# Triple synergy (global optimum; should require deeper exploration)
synergy_triples = [(2, 7, 4)]
synergy_triple_targets = [
    (
        offset(preferred[2], 11),
        offset(preferred[7], 5),
        offset(preferred[4], 7),
    )
]

TRIPLE_BONUS = 60


# ------------------------------------------------------
# Fitness function
# ------------------------------------------------------
def fitness(seq):
    """
    Synthetic rugged peptide landscape:
      • shallow additive gradient around 'preferred'
      • synergy clusters far away in sequence space
      • greedy gets stuck; GA can escape and find synergy
    """
    seq = np.array(seq)
    score = 0.0

    # Weak additive hill
    score += 0.2 * np.sum(seq == preferred)

    # Pair synergy reward
    for (i, j), (ti, tj) in zip(synergy_pairs, synergy_targets):
        if seq[i] == ti and seq[j] == tj:
            score += SYNERGY_BONUS

    # Triple synergy reward
    for (i, j, k), (ti, tj, tk) in zip(synergy_triples, synergy_triple_targets):
        if seq[i] == ti and seq[j] == tj and seq[k] == tk:
            score += TRIPLE_BONUS

    # Local trap: being *too close* to preferred yields a misleading bonus
    if np.sum(seq == preferred) >= L - 2:
        score += 2

    return float(score)


# ------------------------------------------------------
# Synergy checker for debugging
# ------------------------------------------------------
def synergy_info(seq):
    seq = np.array(seq)

    pair_hit = any(
        seq[i] == ti and seq[j] == tj
        for (i, j), (ti, tj) in zip(synergy_pairs, synergy_targets)
    )

    triple_hit = any(
        seq[i] == ti and seq[j] == tj and seq[k] == tk
        for (i, j, k), (ti, tj, tk) in zip(synergy_triples, synergy_triple_targets)
    )

    return pair_hit, triple_hit

