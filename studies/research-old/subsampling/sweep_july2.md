# Instruction for subsampling sweep

## Goal
show metrics for different subset sizes (M) out of the full N neurons simulation.

## Cases
- alpha: 1.0, 1.5, 2.0
- g_ratio: 0.9, 1.0. 1.1

For each case:
- run full N-size simulation
- compute metrics for all M sizes

N=2000
M_list = [100, 200, 300, ... , 1800, 1900] 

- average across all same-sized subsets

## Results
keep all relevant results. plot graphs of each metric with x-axis as size.
two figurs: one per g_ratio