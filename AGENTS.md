# GridTwin Project Conventions

## Agent workflow

- At the end of each user-requested task, commit the changes made for that task. During longer tasks, create additional commits at meaningful checkpoints of your choosing.
- Before staging or committing in a shared worktree, inspect `git status` and stage only files you changed for the current task. Never include another agent's or the user's changes, and do not amend or rewrite existing commits unless explicitly requested.
- Use `python3`; do not assume a `python` executable exists. Create and use the project virtual environment with `python3 -m venv .venv`, `.venv/bin/python`, and `.venv/bin/pip`. Do not install project packages into the externally managed system Python.
- After a mistake reveals a durable repository or environment pitfall, add a concise lesson and its prevention to the Lessons learned section below. Check existing lessons before repeating a potentially affected workflow; omit transient failures and sensitive information.

## Lessons learned

- This environment may not provide a `python` command, and system Python may reject global pip installs under PEP 668. Use `.venv` and its explicit executable paths.
- This repository uses a `src/` layout. Install it editable (`.venv/bin/pip install -e '.[dev]'`) before running package-importing tests.
- Run the CLI through `.venv/bin/gridtwin`; the package does not provide `python -m gridtwin`.
- Anchor generated-output ignore patterns at the repository root (for example, `/results/`) so they do not hide the source package `src/gridtwin/results/`.
- In a shared worktree, concurrent files can be untracked and concurrent edits can exist in files touched by this task. Review status and stage explicit owned paths only.

## Architecture

- Keep the package boundaries in `src/gridtwin/`: shared contracts and records in `core/`, component models in `components/`, dispatch simulation in `simulation/`, AC network models in `network/`, optimization problems and algorithms in `optimization/`, dispatch policies in `ems/`, orchestration in `experiments/`, metrics in `evaluation/`, and exports/plots in `reporting/`.
- Establish or update interfaces before implementing algorithm or simulator internals.
- An optimizer receives an `OptimizationProblem` and returns an `OptimizationResult`. It must not import or mutate simulator state.
- Simulator implementations consume explicit input records and return result records. Do not expose mutable simulator internals through optimization interfaces.
- Keep optional/heavy numerical backends out of CLI and interface imports; import them inside implementations that need them.
- Keep experiment configuration serializable and record the random seed and configuration with every result.

## Units and conventions

- Use SI-derived units with units in names: power in kW, energy in kWh, voltage in kV or per-unit where explicitly stated, current in A, time step in hours or minutes as named, and SOC as a fraction in `[0, 1]`.
- Document any conversion at the boundary where it occurs. Do not mix kW and MW or kWh and MWh implicitly.
- Use immutable input/result records where practical. Validate component ratings and operating limits at construction.
- Use NumPy's `Generator` seeded from the experiment seed; do not use module-global random state.

## Scientific validation

- State equations, assumptions, sign conventions, and units next to each implemented model or in its module documentation.
- Check energy balance, bounds, and network constraints independently of optimizer success status.
- Keep deterministic tests for mathematical identities and boundary conditions, plus integration tests for each simulation environment.
- Compare IEEE 33-bus results against a documented reference case and record pandapower version, base quantities, and solver settings before making research claims.
- Report objective values, feasibility/constraint violations, runtime, seed, and configuration. Use repeated independent seeds for stochastic algorithm comparisons and report uncertainty, not only the best run.
- Do not describe a placeholder interface as a validated physical model or a benchmark result.
