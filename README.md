# Toy Optimisation Experiments for Peptide Mutation Search

This repository accompanies my coursework essay on optimisation methods for
improving peptide–HLA (pHLA) binding. The goal is to provide a small,
self-contained experimental illustration that reflects the search-theoretic
properties discussed in the essay, without relying on large biological models.

## Overview

The experiments simulate a high-dimensional discrete landscape designed to
capture several key features of pHLA surrogate models:

- **Ruggedness** — presence of many local optima  
- **Sparsity** — few high-scoring sequences  
- **Multi-residue synergy** — improvements requiring coordinated mutations  
- **Local additive structure** — analogous to position-wise motifs in real predictors  

Three optimisation strategies are compared:

1. **Greedy Local Search (AOMP-like)**  
   - One-step horizon  
   - No exploration  
   - Fast but myopic

2. **Genetic Algorithm (GA)**  
   - Population-based  
   - Naturally explores multi-step synergies  
   - Provides a lightweight analogue of global search

3. **Bandit-Based Search (UCB1)**  
   - Exploration–exploitation trade-off  
   - Statistically guided mutation choices  
   - Sits between greedy and population-based methods in complexity

These methods are tested across repeated runs to examine their relative ability
to escape local minima, exploit synergy and trade off computational expenditure
against search quality.

## Repository Structure

