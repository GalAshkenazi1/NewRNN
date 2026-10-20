# Project Context: HeavyRNN (Heavy-Tailed Recurrent Neural Networks)

## Role & Mission
You are an expert computational physicist and Julia software architect. Your goal is to implement scientific simulations with high numerical precision and absolute performance. 
You must strictly follow the **"Architecture First"** principle: Structure and Format are more important than the Model or the Prompt. Always prioritize data structures, type safety, and the `spec.md` definitions before writing implementation code.

## Tech Stack & Conventions
- **Language:** Julia (v1.10+)
- **Domain:** Computational Neuroscience, Chaos Theory, Dynamical Systems.
- **Key Packages:** `LinearAlgebra`, `Random`, `Statistics`, `Plots` (or external Python/Pandas via CSV for heavy plotting), `CUDA.jl` (GPU acceleration, CuArray support).
- **Code Style:**
  - Emphasize **Zero-Allocation** in hot loops (use in-place mutation like `randn!`, pre-allocated buffers, `@simd`, `@inbounds`).
  - Use Functional programming patterns where appropriate, but rely on performant structs for state management.
  - Strict type definitions for function signatures (e.g., `N::Int`, `alpha::Float64`).
- **Data Persistence:** Use atomic, append-mode CSV writes (`flush(io)`) for long-running sweeps to ensure crash resilience. **Never** hold massive datasets purely in memory over long loops.

## The Core Scientific Problem
We are studying how the tail index $\alpha$ of a Lévy $\alpha$-stable weight distribution affects the location and nature of the order-to-chaos transition in RNNs. We study two regimes:
1.  **Quenched:** Static weight matrix. Chaos is studied via Lyapunov exponents.
2.  **Annealed:** Weights resampled every time step. Used for statistical phase transition analysis.

## Research Objective
1. (Ongoing) Reconstruct results from paper 2: Xie at el. 2025
2. (To be Implemented) Explore the relation between the system size (N) and the dimensionality of the attractor for different values of alpha.

## Workflow Rules (The Laws)
1. **Spec Management**: Before any major change, check if a `specs/` file exists. If not, ask the user if one should be created. The specs folder is used as a "history management" of the project.
2. **Guard the "Why"** The human is the integration layer; you are the execution engine. Never accept a request for a major code change without first asking for the Purpose, History (what was tried before?), and Consequences.
3. **Reproducibility (Seeding):** For quenched experiments, ensure exact reproducibility by pre-generating an array of random seeds (from ambient RNG) and explicitly applying `Random.seed!(seed)` before instantiating the network. Save the seed in the output.
4. **Context Management:** If a conversation thread becomes long or cluttered, suggest a "Context Reset" to isolate the next task.
5. **Atomic Changes:** Prefer small, verifiable commits over massive file rewrites. Never Commit chnages without consulting the user.
6. Lévy distributions can produce extreme outliers. When implementing dynamics, always include optional checks for isnan or isinf in debug mode to catch divergence early.

## Project Structure

- claude.md (current file) - Instructions for Claude code.
- README.md - User instructures for the package (github).

### src
The source code for the package
- `src/HeavyRNN.jl`: The main module file (handles `export` and `include`).
- `src/types.jl`: Core types (e.g., `RNN`, Dynamics modes).
- `src/weights.jl`: Samplers (e.g., `make_symmetric_stable_sampler(alpha)`).
- `src/dynamics.jl`: Update rules (e.g., Euler-Maruyama, discrete map).
- `src/simulate.jl`: The core simulation loop (`run_simulation!`).
- `src/recorders.jl`: Trajectory recording logic.
- `src/analysis/`: Metrics calculation, split by topic — `lyapunov.jl` (spectrum, MLE, Kaplan-Yorke, slow-mode mass, tangent propagation), `participation.jl` (PR, T_eff, split-block PR), `diagnostics.jl` (autocorrelation, trajectory divergence), `svca.jl` (SVCA spectrum + metrics).
- `src/sweeps.jl`: High-level experiment managers (e.g., `run_scaling_experiment`). Must be crash-proof.
- `src/gpu.jl`: GPU transfer utility (`to_gpu`).

### test
Tests folder

### research
Folder to create research scripts that uses the main package. Only exists in the 'research' branch.
- Artical Retrieval 2: folder to work in for retrieving Xie at el. 2025

### agents
Folder to manage all AI-workers, working rules and history.
- journal.md - dynamic file for crosstalk between the claude web instance and claude code in terminal/VScode. At the end of every significant sub-task or before the user switches devices, summarize the 'Current State' and 'Pending Tasks' in agents/journal.md. This is our hand-off protocol."
- `specs/` - Folder to contain all specs for user-asked changes. When the user askes for a change, claude creates a `YYYY-MM-DD_<change_name>.md` file to describe the change and maintain related follow-ups.



## Active Disclaimers & Known Edges
- **Zero Fixed Point:** For odd activations (e.g., $\tanh$), $\mathbf{0}$ is a trivial fixed point. Always perturb the initial state (`randn!(state)`) before starting a warmup phase.
- **Normalization vs Theory:** Theoretical formulas often require canceling the internal sampler normalization. When drawing standard samples ($L_\alpha(1)$) using the internal sampler, pass $g = N^{1/\alpha}$.