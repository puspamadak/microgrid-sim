# Synthetic IEEE-33 Benchmark Scenarios

The benchmark configuration defines **10 scenarios**, each evaluated across
rule-based EMS and six optimizer-labelled controllers, with STATCOM on and off.
Each scenario uses 60 one-minute steps. Seeded source-availability, load-switching,
and initial battery-SOC inputs are frozen across the controller comparisons.

| Scenario | Representation and model | Saved AC result |
|---|---|---|
| **Normal** | Baseline active/reactive demand, seeded time-varying PV/wind availability, frozen load switching, and an available grid. | No unserved energy; minimum voltage was about 0.980 p.u. |
| **High demand** | Active demand is 1.15× baseline for steps 0–4 and 1.25× for steps 5–59; reactive demand is 1.15× for steps 5–59. Renewable inputs remain at baseline. | Grid import peaked around 1,036 kW; no unserved energy or voltage-limit violation. |
| **Excess renewable** | Demand is 0.85× baseline; all four PV/wind sources are made highly available, about 98% of nameplate. Surplus can charge batteries or be exported. | Peak export was about 332 kW; no unserved energy. |
| **Battery depletion** | Initial SOC is 0.38 and 0.34 for the two batteries; demand is 1.08× baseline. From step 35, PV availability falls to 45% and wind to 55% of baseline. | A battery reached its 20% minimum SOC, but grid imports supplied demand; no unserved energy. |
| **Grid cap** | Demand is 1.16× baseline, with the grid import limit set to 700 kW. | Maximum import was about 390 kW, so the cap did not bind. |
| **Grid outage / islanding** | Grid import is unavailable for steps 20–39 (20 minutes). Baseline renewable inputs leave batteries and load shedding to balance supply. | No grid import during the outage. AC reconciliation increased battery-2 discharge in 56 dispatch steps and shed low-priority load in 28; unserved energy was about 1.454 kWh per case. |
| **Network-voltage constraints** | For steps 5–8, active demand is 1.28× and reactive demand 1.6× baseline; otherwise the scenario uses baseline demand. | Voltage remained within the configured 0.95–1.05 p.u. limits; minimum was about 0.967 p.u. |
| **Line overload** | Active demand is 1.35× baseline for steps 5–8 and 1.05× otherwise; branch loading is compared with the dataset's assumed ratings. | Peak loading was about 80.12%; no overload occurred. Ratings are synthetic assumptions, not IEEE reference ratings. |
| **Reactive shortage** | Reactive demand is 1.8× baseline while active demand remains nominal. | A shortage was not demonstrated: utility reactive exchange is unconstrained, and device reactive capability is unvalidated. |
| **Load restoration** | Renewable availability ramps from 35% to 98% of nameplate over the hour. Load switching follows the frozen input profile; there is no separate staged load-pickup schedule in this case. | No unserved energy; minimum final battery SOC was about 25.8%. |

These are synthetic input scenarios with steady-state AC power-flow results, not
dynamic or frequency-stability simulations. The grid-cap, line-overload, and
voltage-stress cases describe intended stresses; the saved AC results did not
actually violate those limits. Optimizer-labelled cases use synthetic optimizer
traces; the optimizers were not executed.
