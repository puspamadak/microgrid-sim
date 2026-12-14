# GridTwin

GridTwin is a Python research framework for renewable microgrid energy management and distributed-energy-resource studies on the IEEE 33-bus network. It includes a steady-state AC power-flow simulator backed by pandapower's standard `case33bw` network.

## Install

Requires Python 3.12 or newer.

```bash
python -m pip install -e ".[dev]"
gridtwin --help
gridtwin validate-config examples/standalone.yaml
```

The installation declares NumPy, SciPy, Pandas, pandapower, Pyomo, HiGHS, pymoo, Matplotlib, Pydantic, PyYAML, and pytest (development extra). Solver/network backends are intentionally not imported by the interface or CLI path.

## Initial scope

The package separates component data, energy management, optimization, network simulation, experiments, statistics, and results. The standalone energy-balance simulator remains an interface contract; the IEEE 33-bus module performs steady-state AC power flow.

## Model conventions

Power and energy are represented in kW and kWh; time-series step sizes are in hours internally; SOC is a fraction. The baseline storage balance is

`E[t+1] = E[t] + (eta_charge * P_charge[t] - P_discharge[t] / eta_discharge) * delta_t`

where charge/discharge powers are nonnegative kW, energy is kWh, efficiencies are fractions, and `delta_t` is hours. This equation tracks energy over time; it does not solve an electrical network. AC power flow instead solves bus voltage magnitudes and angles, branch flows, and losses for each snapshot, subject to the supplied network and injection data. The IEEE 33-bus implementation does not model transient or dynamic stability.

## IEEE 33-Bus AC Power Flow

Network settings and DER profiles are external YAML files. `examples/ieee33-base.yaml` runs the unmodified benchmark. `examples/ieee33-network.yaml` shows time-varying load scaling, PV, wind, battery dispatch, fixed-Q STATCOM injections, and a per-line thermal-rating overlay. Load a file with `load_ieee33_config(path)` and run it with `PandapowerIEEE33Simulator().simulate(NetworkInput(), config)`. Bus identifiers and configured line identifiers are 1-based; powers are kW/kvar. PV and wind values are nonnegative generation. Battery `injection_kw` is positive when discharging into the network and negative when charging. STATCOM `q_injection_kvar` is positive for reactive injection; the simplified representation is a fixed-Q generator, not a voltage-regulating or dynamic device. A singleton profile value is held constant across all time steps.

The base reference below was reproduced with pandapower 3.5.6, the standard `case33bw` network (10 MVA, 12.66 kV), Newton-Raphson, flat start, 20 iterations maximum, and a $10^{-8}$ MVA tolerance. Voltage angles are in degrees; losses are summed from pandapower line results.

| Quantity | Base-case result |
| --- | ---: |
| Benchmark load | 3,715 kW + 2,300 kvar |
| Active line losses | 202.6771 kW |
| Reactive line losses | 135.1410 kvar |
| Minimum voltage | 0.913090 pu at bus 18, -0.495063 degrees |
| Maximum voltage | 1.000000 pu at bus 1, 0 degrees |
| Bus angle range | -0.495063 to +0.495586 degrees |
| Branch records | 37 total; 32 in service and 5 normally open |
| Maximum reported line loading | 0.0002104% on line 1-2 |

The benchmark supplies `max_i_ka = 99999` for its lines, so its reported loading percentages are not meaningful thermal ratings. The base file preserves those values. A study may provide `line_ratings_ka` overrides in YAML; these are applied only to the fresh simulation copy, never written back to `case33bw`. The modified example intentionally assigns line 1 a 0.20 kA rating to exercise thermal-overload reporting. Voltage and thermal violations are returned in each snapshot; a nonconvergent snapshot raises `PowerFlowConvergenceError` with its step index. Battery profiles here are AC power setpoints: storage SOC is not advanced between snapshots, and no energy-balance or transient model is implied.

## Configuration and checks

See `examples/standalone.yaml`. Validate configuration with `gridtwin validate-config PATH`. Run the initial tests with `python -m pytest`.
