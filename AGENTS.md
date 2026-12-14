# GridTwin Project Conventions

## Architecture

- Keep the package boundaries in `src/gridtwin/`: component models, simulation, energy management, optimization, algorithms, network models, experiments, evaluation, statistics, and results.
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
