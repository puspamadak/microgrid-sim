# GridTwin: Technical Description for Reporting

GridTwin is a simulation and analysis framework for low-voltage microgrids and distribution networks. It supports three related but separately validated modelling layers:

1. **Quasi-static time-series microgrid simulation** with energy management, battery storage, renewables, loads, grid exchange, and an EMS controller.
2. **Steady-state AC power-flow simulation** using `pandapower`, including the IEEE 33-bus benchmark and custom reconfigurable networks.
3. **Reduced-order dynamic frequency simulation** driven by aggregate swing dynamics, inertia, droop, secondary control, disturbances, and under-frequency load shedding.

All powers are in kW or kvar, apparent power in kVA, energy in kWh, time internally in hours for the quasi-static model, and SOC as a fraction in $[0,1]$. The battery sign convention is **positive = discharging** and **negative = charging**. Components and results are represented as validated, mostly immutable records. Configuration is serializable and validated with Pydantic models; YAML is used for scenario configuration.

---

## 1. Software Stack and Libraries

| Library | Purpose in GridTwin |
|---|---|
| **NumPy** | Numerical arrays, decision vectors, random number generation through seeded `numpy.random.Generator`, and population-based optimization implementations. |
| **SciPy** | Used for paired statistical testing, specifically `scipy.stats.wilcoxon` in benchmark comparisons. |
| **pandas** | Tabular result handling and data export; used by `pandapower` and reporting/export workflows. |
| **pyarrow** | Parquet export support through pandas. |
| **pandapower** | Steady-state AC Newton-Raphson power flow on the IEEE 33-bus network and custom networks, including voltage, branch current, loss, and loading calculations. |
| **pymoo** | Constrained NSGA-II implementation used for multi-objective EMS optimization. |
| **matplotlib** | Plot generation for convergence, algorithm comparisons, voltage profiles, losses, dispatch, Pareto fronts, and benchmark summaries. |
| **pydantic** | Validation and serialization of simulation, component, dynamic-frequency, and benchmark configuration records. |
| **PyYAML** | Loading YAML configuration files for scenarios and dynamic simulations. |
| **pytest** | Test framework listed as a development dependency. |
| **Pyomo / HiGHS** | Declared as project dependencies, but no currently implemented module imports or uses them; there is no implemented LP/MILP reference optimizer in the current codebase. |

Randomness is always seeded explicitly; module-global random state is avoided. Optimization results record the seed, configuration, runtime, objective values, constraints, and convergence history.

---

## 2. Component and Resource Models

### 2.1 Battery Storage

A battery is defined by capacity, charge/discharge power limits, charge/discharge efficiencies, SOC limits, initial SOC, self-discharge rate, degradation cost, optional ramp limits, and optional inverter capability.

Let $E_{\min} = \mathrm{SOC}_{\min} \cdot C$ and $E_{\max} = \mathrm{SOC}_{\max} \cdot C$ with capacity $C$ in kWh. For an interval of $\Delta t$ hours and requested power $P_t$ (positive discharge, negative charge), the self-discharge step protects the minimum-SOC reserve:

$$
E_{sd} = E_{\min} + (E_t - E_{\min})(1-r_{sd})^{\Delta t}
$$

Discharging ($P_t \ge 0$):

$$
E_{t+1} = E_{sd} - \frac{P_t\,\Delta t}{\eta_d}
$$

Charging ($P_t < 0$):

$$
E_{t+1} = E_{sd} + \eta_c |P_t|\,\Delta t
$$

Feasible power bounds are derived from these equations:

$$
P_{\max,\mathrm{SOC}} =
\frac{(E_{sd}-E_{\min})\eta_d}{\Delta t}
$$

$$
P_{\min,\mathrm{SOC}} =
-\frac{(E_{\max}-E_{sd})}{\eta_c\,\Delta t}
$$

Rated limits are then applied:

$$
P_{\max} = \min\left(P_{\max,\mathrm{rated}},\; P_{\max,\mathrm{SOC}}\right), \qquad
P_{\min} = -\min\left(P_{\max,\mathrm{charge}},\; -P_{\min,\mathrm{SOC}}\right)
$$

When ramp constraints are configured, for previous power $P_{\mathrm{prev}}$:

$$
P_{\max} \leftarrow \min\left(P_{\max},\; P_{\mathrm{prev}} + R_{\mathrm{discharge}}\Delta t\right)
$$

$$
P_{\min} \leftarrow \max\left(P_{\min},\; P_{\mathrm{prev}} - R_{\mathrm{charge}}\Delta t\right)
$$

The time-series simulator can either clip or reject requested battery power outside these limits, recording battery interventions when clipping occurs. Degradation is represented as a throughput proxy cost:

$$
C_{\mathrm{deg}} = |P_t|\,\Delta t \cdot c_{\mathrm{deg}}
$$

It is not a physics-based electrochemical ageing model.

### 2.2 Inverter Capability

An inverter model relates active and reactive power limits. The apparent-power limit is:

$$
P^2 + Q^2 \le S_{\mathrm{rated}}^2
$$

A minimum power factor imposes:

$$
|Q| \le |P|\tan\left(\arccos(\mathrm{PF}_{\min})\right)
$$

The implementation supports active- or reactive-power priority modes, explicit reactive-power bounds, and configurations in which nonzero reactive power requires nonzero active power. In the AC model, reactive bounds are re-evaluated against realized active power and the power flow is re-solved when those bounds change.

### 2.3 Solar PV

PV generation uses a deterministic clear-sky model. Solar declination is:

$$
\delta = -23.44^\circ \cos\left(\frac{2\pi(\mathrm{day}+10)}{365}\right)
$$

The solar elevation sine is computed from latitude, declination, and hour angle and clipped to $[0, 1]$. Available PV output is:

$$
P_{\mathrm{PV}} = P_{\mathrm{capacity}} \cdot \max(0,\sin\alpha) \cdot \eta_{\mathrm{panel}}
$$

Named devices or loads can override profiles with explicit time-series data. Forecast and actual profiles remain distinct inputs; dispatch is clipped to available generation.

### 2.4 Wind Generation

Two deterministic wind models are supported.

**Deterministic diurnal speed profile:**

$$
v(h) = \bar v \cdot \max\left(0,\;
0.75 + 0.20\sin\left(\frac{2\pi(h-6)}{24}\right)
+ 0.05\sin\left(\frac{4\pi h}{24}\right)\right)
$$

Power follows a turbine curve: zero below cut-in and above cut-out speed, cubic interpolation between cut-in and rated speed, and rated power above rated speed, multiplied by turbine efficiency.

**Weibull-style normalized model:**

$$
z = \left(\frac{v}{v_{\mathrm{rated}}}\right)^{1.5}, \qquad
f = \frac{z}{1+z}
$$

$$
P_{\mathrm{wind}} = P_{\mathrm{capacity}} \cdot f \cdot \eta_{\mathrm{turbine}}
$$

Both models are deterministic for fixed inputs; wind generation is not a stochastic time-series process inside the component model.

### 2.5 Electrical Loads, Priority, and Demand Response

A load is a balanced three-phase demand at a network bus, specified by nonnegative active power $P_i$ (kW) and reactive power $Q_i$ (kvar); positive values consume power. The model distinguishes requested demand, demand after scheduled demand response, and served demand. Unserved demand is tracked separately rather than being treated as negative generation.

#### 2.5.1 Demand Profiles and Reactive Power

For a horizon of $T$ steps of duration $\Delta t_h$ hours ($\Delta t_h=\Delta t_{\min}/60$), step $t=0,\ldots,T-1$ represents the midpoint clock hour

$$
h_t = \left(h_0 + \left(t+\tfrac{1}{2}\right)\Delta t_h\right) \bmod 24,
$$

where $h_0$ is the configured start hour.

Each named priority load $i$ has rated active power $P_i^{\mathrm{rated}}>0$ kW. Its requested active-power profile is

$$
p_i(t)=
\begin{cases}
P_i^{\mathrm{profile}}(t), & \text{if active_power_profile_kw is configured},\\
P_i^{\mathrm{rated}}, & \text{otherwise},
\end{cases}
$$

where a one-value profile is broadcast over the horizon. An optional availability indicator $a_i(t)\in\{0,1\}$ gates the load:

$$
P_i^{0}(t)=a_i(t)\,p_i(t).
$$

Thus an unavailable load has zero active and reactive demand. The reactive rating is

$$
Q_i^{\mathrm{nom}} =
\begin{cases}
Q_i^{\mathrm{configured}}, & \text{if reactive_power_kvar is set},\\
P_i^{\mathrm{rated}}\tan\!\left(\arccos(\mathrm{pf}_i)\right), & \text{otherwise},
\end{cases}
$$

where the default $\mathrm{pf}_i=1$ gives $Q_i^{\mathrm{nom}}=0$. Defining the constant ratio

$$
\kappa_i = \frac{Q_i^{\mathrm{nom}}}{P_i^{\mathrm{rated}}},
$$

the requested reactive demand at every step is

$$
Q_i^{0}(t) = \kappa_i P_i^{0}(t).
$$

This is a constant-power-factor model, $Q_i/P_i=\kappa_i$ and $\mathrm{pf}=\cos(\arctan\kappa_i)$, evaluated at the load's demand level; it is not a voltage-dependent ZIP model at the quasi-static demand layer. When `reactive_power_kvar` is supplied it takes precedence over `power_factor`.

When no named loads are configured, aggregate synthetic demand is generated from one of five normalized daily shape models. Define the Gaussian bump

$$
G(h;c,w)=\exp\!\left[-\frac{(h-c)^2}{2w^2}\right].
$$

For clock hour $h\in[0,24)$, the unnormalized shape factors are:

- constant: $\tilde f_{\mathrm{const}}(h)=1$;
- residential:
  $\tilde f_{\mathrm{res}}(h)=0.55+0.25\,G(h;7,1.5)+0.55\,G(h;19,2.5)+0.10\,G(h;13,3.0)$;
- commercial:
  $\tilde f_{\mathrm{com}}(h)=0.25+\dfrac{0.75}{1+\exp(-1.5(h-8))}\left(1-\dfrac{1}{1+\exp(-1.5(h-18))}\right)$;
- industrial:
  $\tilde f_{\mathrm{ind}}(h)=0.78+0.12\left(1+\dfrac{h\bmod 8}{8}\right)+0.05\,G(h;12,1.0)$;
- agricultural:
  $\tilde f_{\mathrm{agr}}(h)=0.45+0.50\,G(h;6,1.5)+0.35\,G(h;18,2.0)$.

For non-constant models, the shape factors are normalized over the simulated horizon so that their mean is one:

$$
f_m(h_t)=\frac{\tilde f_m(h_t)}{\frac{1}{T}\sum_{s=0}^{T-1}\tilde f_m(h_s)},
$$

while $f_{\mathrm{const}}(h_t)=1$. Aggregate active demand is

$$
P(t)=P_{\mathrm{base}}\,N_{\mathrm{hh}}\,f_m(h_t),
$$

where $P_{\mathrm{base}}$ is the per-household base power (kW) and $N_{\mathrm{hh}}$ is the household count. The synthetic CLI sets $P_{\mathrm{base}}=\texttt{load\_base\_kw}/N_{\mathrm{hh}}$, so the mean aggregate demand over the horizon equals `load_base_kw`. The household profile model supplies active demand only; reactive demand is carried by configured priority loads or by benchmark base-case load data.

#### 2.5.2 Scheduled Demand Response

Scheduled demand response acts on requested demand before served fractions or shedding. Let $\tau_t=t\,\Delta t_h$ be elapsed simulation time (hours) at step $t$. A schedule with window $[\texttt{start\_hour},\texttt{end\_hour})$ is active when

$$
\texttt{start\_hour}\le \tau_t < \texttt{end\_hour}.
$$

Multiple schedules on the same load are applied in configuration order. Let $P^{\mathrm{in}}$ and $Q^{\mathrm{in}}$ enter a schedule and $P^{\mathrm{out}}$ leave it, with reduction fraction $r\in[0,1]$, optional power limit $P_{\mathrm{lim}}\ge 0$, and shifted-energy delay $\tau_{\mathrm{delay}}\ge 0$.

- **Reduction or temporary limit** (`load_reduction`, `temporary_limit`):

  $$
  P^{\mathrm{out}}=
  \begin{cases}
  \min(P^{\mathrm{in}},\,P_{\mathrm{lim}}), & \text{if }P_{\mathrm{lim}}\text{ is supplied},\\
  P^{\mathrm{in}}(1-r), & \text{otherwise}.
  \end{cases}
  $$

- **Load shifting** (`load_shifting`):

  $$
  P^{\mathrm{out}}=P^{\mathrm{in}}(1-r), \qquad
  \Delta E_{\mathrm{def}}=\left(P^{\mathrm{in}}-P^{\mathrm{out}}\right)\Delta t_h,
  $$

  where $\Delta E_{\mathrm{def}}$ (kWh) is added to a deferred-energy batch eligible for recovery at time $\tau_t+\tau_{\mathrm{delay}}$.

- **Recovery** (`recovery`): let $E_{\mathrm{due}}$ be the remaining deferred energy in batches due at or before $\tau_t$, and let the recovery power limit be

  $$
  P_{\mathrm{rec}}=
  \begin{cases}
  P_{\mathrm{lim}}, & \text{if supplied},\\
  P^{\mathrm{in}}, & \text{otherwise}.
  \end{cases}
  $$

  The recovered energy and resulting demand are

  $$
  E_{\mathrm{rec}}=\min\!\left(E_{\mathrm{due}},\,P_{\mathrm{rec}}\Delta t_h\right),
  \qquad
  P^{\mathrm{out}}=P^{\mathrm{in}}+\frac{E_{\mathrm{rec}}}{\Delta t_h}.
  $$

  Recovered energy is consumed from eligible batches as it is served.

- **Cancellation**: an active schedule with `cancelled: true` moves all currently unreported deferred energy to cancelled and removes it from eligible recovery batches:

  $$
  E_{\mathrm{cancel}}\leftarrow E_{\mathrm{def}}-E_{\mathrm{rec}}^{\mathrm{tot}},
  $$

  where $E_{\mathrm{def}}$ is cumulative deferred energy and $E_{\mathrm{rec}}^{\mathrm{tot}}$ is cumulative recovered energy at that point. Cancelled energy is never recovered.

After all schedules, with pre-schedule demand $P_i^{0},Q_i^{0}$ and post-schedule active demand $P_i^{d}$, reactive demand is scaled by the resulting active-demand ratio:

$$
Q_i^{d}(t)=
\begin{cases}
Q_i^{0}(t)\,\dfrac{P_i^{d}(t)}{P_i^{0}(t)}, & P_i^{0}(t)>0,\\[6pt]
0, & P_i^{0}(t)=0.
\end{cases}
$$

Demand-response accounting for each step records requested and actual active reduction $\max(0,P^{\mathrm{in}}-P^{\mathrm{out}})$, deferred, recovered, cancelled, and outstanding unrecovered energy

$$
E_{\mathrm{unrec}}=\max\!\left(0,\,E_{\mathrm{def}}-E_{\mathrm{rec}}^{\mathrm{tot}}-E_{\mathrm{cancel}}\right),
$$

and optional compensation

$$
C_{\mathrm{DR}} = c_{\mathrm{DR}}\,\max\!\left(0,\,P^{\mathrm{in}}-P^{\mathrm{out}}\right)\Delta t_h,
$$

where $c_{\mathrm{DR}}$ is the load's configured compensation per kWh.

#### 2.5.3 Priority, Served Fractions, and Shedding

After demand response, let $P_i^{d}(t)$ and $Q_i^{d}(t)$ be the demand of load $i$. Its served fraction $f_i(t)\in[0,1]$ defines served and unserved (shed) power:

$$
P_i^{\mathrm{served}}(t)=f_i(t)\,P_i^{d}(t), \qquad
Q_i^{\mathrm{served}}(t)=f_i(t)\,Q_i^{d}(t),
$$

$$
P_i^{\mathrm{unserved}}(t)=\left(1-f_i(t)\right)P_i^{d}(t), \qquad
Q_i^{\mathrm{unserved}}(t)=\left(1-f_i(t)\right)Q_i^{d}(t).
$$

The component also defines a minimum served fraction $s_{\min,i}$, a maximum served fraction $s_{\max,i}$, and an interruptibility flag, with

$$
0\le s_{\min,i}\le s_{\max,i}\le 1.
$$

A non-interruptible load requires $s_{\min,i}=s_{\max,i}=1$. Otherwise service is bounded by $f_i\in[s_{\min,i},s_{\max,i}]$ in normal dispatch; when shedding is allocated, a load's fraction is first capped at $s_{\max,i}$. Reactive shedding follows active shedding through the same $f_i$, so both active and reactive served powers scale in proportion.

Each load has a priority weight $w_i\ge 0$. For a required active-power shed $R\ge 0$, interruptible loads are considered in ascending $(w_i,\text{id})$ order, i.e. the lowest priority weight is shed first. Starting from fraction $f_i$, the controllable active demand is

$$
A_i=P_i^{d}\max\!\left(0,\,\min(f_i,s_{\max,i})-s_{\min,i}\right),
$$

which at full service $f_i=s_{\max,i}$ reduces to the earlier expression $P_i^{d}(s_{\max,i}-s_{\min,i})$. The allocation for each load in order is

$$
s_i=\min(R,A_i),\qquad
f_i\leftarrow \min(f_i,s_{\max,i})-\frac{s_i}{P_i^{d}}\quad(P_i^{d}>0),\qquad
R\leftarrow R-s_i.
$$

When $R$ reaches zero, allocation stops. If $R>0$ remains after all interruptible loads reach $s_{\min,i}$, it is reported as a `supply_shortage` dispatch violation rather than hidden by serving unbacked demand. The safe operating policy also trips all loads to $f_i=0$ when the utility import cap is saturated (Section 3.1); this global trip is an explicit exception to the per-load lower bounds.

Unserved energy over the horizon is

$$
E_i^{\mathrm{unserved}}
=\sum_{t=0}^{T-1}\left(1-f_i(t)\right)P_i^{d}(t)\,\Delta t_h,
$$

with analogous reactive unserved energy in kvarh. The priority-weighted unserved energy used by the optimizer and metrics is

$$
E_{\mathrm{weighted}}
=\sum_i w_i E_i^{\mathrm{unserved}}.
$$

Continuous interruption duration $d_i$ increases by $\Delta t_h$ at each step where $f_i(t)<s_{\max,i}$ and resets to zero when $f_i(t)\ge s_{\max,i}$. If `max_interruption_duration_hours` $=D_i^{\max}$ is configured and $d_i>D_i^{\max}$, a `maximum_interruption_duration` violation is recorded and the expired load is prioritized for restoration. Rule-based restoration raises one eligible load's fraction by up to `restoration_fraction_per_step` per step toward $s_{\max,i}$, subject to `recovery_delay_hours`; network violations instead decrement a lower-priority interruptible load by the same restoration/emergency step, down to $s_{\min,i}$.

#### 2.5.4 AC Network Load Representation

At the AC-network boundary, each priority load $i$ at bus $b_i$ is represented by its served active and reactive demand:

$$
S_{L,i}(t)=P_i^{\mathrm{served}}(t)+j\,Q_i^{\mathrm{served}}(t)\quad\text{(kVA)},
$$

with `pandapower` powers converted from kW/kvar to MW/Mvar by dividing by $1000$. In the IEEE 33-bus simulator these are `pandapower` load elements with the default composition of $100\%$ constant power (`const_z_p_percent = const_i_p_percent = const_z_q_percent = const_i_q_percent = 0`, in the installed `pandapower` API), so

$$
S_{L,i}(t)\ \text{is independent of }|V_i|, \qquad
I_{L,i}(t)=\left(\frac{S_{L,i}(t)}{V_i(t)}\right)^{*}.
$$

When per-load served profiles are supplied, the original `case33bw` loads are zeroed and the served profiles are inserted as new constant-power loads; otherwise the benchmark base-case loads are scaled by the configured `load_scale(t)` profile.

Custom networks support two load representations:

- `load_type="P"` is a constant-power PQ load at its bus using the configured `active_power_kw` and `reactive_power_kvar` profiles directly (a length-one profile is broadcast).
- `load_type` in `{"R","RL","RLC"}` is a constant-impedance shunt parameterized by resistance $R$, inductance $L$, capacitance $C$, frequency $f$, and rated voltage. With angular frequency $\omega=2\pi f$,

  $$
  X=\omega L-\frac{1}{\omega C},\qquad
  Z=R+jX,\qquad
  Y=\frac{1}{Z}=G+jB,
  $$

  where the inductive term is zero when $L$ is omitted and the capacitive term is absent when $C$ is omitted. The balanced three-phase powers at rated line-to-line voltage $V_{\mathrm{rated}}$ (phase voltage $V_{\mathrm{ph}}=V_{\mathrm{rated}}/\sqrt{3}$) are

  $$
  P_{\mathrm{rated}}=3V_{\mathrm{ph}}^{2}G,\qquad
  Q_{\mathrm{rated}}=-3V_{\mathrm{ph}}^{2}B,
  $$

  in W and var (divided by $1000$ for kW/kvar). Because the shunt is constant admittance, its realized demand at bus voltage magnitude $V_i$ scales with the squared per-unit voltage magnitude:

  $$
  P_i(V_i)=P_{\mathrm{rated}}\left(\frac{|V_i|}{V_{\mathrm{rated}}}\right)^2,
  \qquad
  Q_i(V_i)=Q_{\mathrm{rated}}\left(\frac{|V_i|}{V_{\mathrm{rated}}}\right)^2.
  $$

  A false `switching_profile` entry removes the shunt (zero demand) at that step. For impedance load types the active/reactive profile arrays are not used after construction; the physical R/L/C parameters determine the demand.

### 2.6 Conventional Generator

A conventional generator has capacity, marginal cost, emissions intensity, optional reactive power, ramp limits, and initial output. Its operating cost is:

$$
C_{\mathrm{gen}} = P_{\mathrm{gen}}\,\Delta t
\left(c_{\mathrm{marginal}} + e_{\mathrm{CO_2}} c_{\mathrm{carbon}}\right)
$$

Bounds are enforced against capacity, availability profile, and ramp limits. It can serve as an islanded reference source in the AC model when configured appropriately.

### 2.7 STATCOM and Volt-Var Control

A STATCOM has reactive limits $[Q_{\min}, Q_{\max}]$, an optional fixed setpoint, optional ramp rate, and an optional voltage–reactive-power curve.

For a Volt-Var STATCOM:

- inside the deadband $[v_{\mathrm{deadband,low}},\, v_{\mathrm{deadband,high}}]$, $Q = 0$;
- below the deadband, reactive injection increases linearly from zero at the deadband boundary to $Q_{\max} > 0$ at the low-voltage endpoint;
- above the deadband, reactive absorption increases linearly toward $Q_{\min} < 0$ at the high-voltage endpoint;
- outside the endpoint voltages, output saturates.

In the AC model, fixed-Q and Volt-Var STATCOMs are represented using `pandapower` shunts. The shunt reactive power is:

$$
q_{\mathrm{mvar}} = -\frac{Q_{\mathrm{kvar}}}{1000}
$$

Because a shunt is voltage-dependent, realized reactive injection scales approximately with $V_{\mathrm{pu}}^2$. Voltage-regulating devices use PV-bus generators with reactive limits and `enforce_q_lims=True`. Volt-Var control is solved iteratively with damping $0.5$, at most 25 control iterations, voltage tolerance $10^{-4}\,\mathrm{pu}$, and reactive-change tolerance $10^{-2}\,\mathrm{kvar}$.

PV, wind, and battery inverters can also provide bounded reactive power according to their inverter capability.

---

## 3. Quasi-Static Time-Series Microgrid Simulation

The time-series simulator advances an energy-balance model at each configured interval. At each step it:

1. Determines available renewable generation, load demand, component availability, operating mode, and prior states.
2. Calls either a fixed/scheduled dispatch, a rule-based EMS, or an optimization EMS.
3. Applies component limits and coordinated-dispatch interventions.
4. Advances battery SOC, self-discharge, degradation cost, and device state.
5. Records power balance, curtailment, shedding, imports/exports, costs, and constraints.

The active-power identity is:

$$
P_{\mathrm{PV}} + P_{\mathrm{wind}} + P_{\mathrm{gen}} +
P_{\mathrm{bat}} + P_{\mathrm{import}} - P_{\mathrm{export}} - P_{\mathrm{served\,load}} = 0
$$

Unserved demand is excluded from the physical supply identity and tracked separately as shedding. Curtailment is the difference between available and used renewable power. If the AC model is active, the quasi-static simulator can run a power flow each interval and use the network solution to enforce voltage, thermal, and operating constraints, iteratively adjusting renewable output or shedding weighted load.

### 3.1 Coordinated Dispatch Intervention

The coordinated-dispatch layer sits between the EMS decision and the physical model. It converts an EMS request into a physically adjusted dispatch while recording residual violations.

Its processing order is:

1. **Scheduled demand response** is applied to loads, with reactive demand scaled by the resulting active-demand ratio.
2. Loads whose maximum continuous interruption duration has expired are restored to the required served fraction.
3. When the utility grid is available as a reactive reference, the grid reactive power is set to cover residual reactive demand.
4. **Supply limits** clip PV and wind to availability, the generator to availability, battery power to charge/discharge capability bounds, and grid import/export to configured limits. Renewable surplus is curtailed against required active target.
5. **Active-power balance and shedding**: if supply is short, prioritized shedding is applied. If the utility import cap is saturated, the implemented safe operating policy trips all loads to served fraction zero; otherwise shortages are resolved by priority shedding and any residual is reported as a `supply_shortage` violation.
6. **Reactive balance** is checked, and a deficit is reported when reactive supply is less than reactive demand.
7. If a network validator is present, voltage/thermal/reactive violations trigger iterative load shedding in low-priority-first order (in steps of 0.05 served fraction), followed by active-power rebalancing and reactive checking.
8. **Accounting** records shedding by load, unserved active/reactive energy, active and reactive residuals, interruption durations, and all constraint violations.

Active balance is:

$$
\mathrm{residual}_P =
P_{\mathrm{PV}} + P_{\mathrm{wind}} + P_{\mathrm{gen}}
+ \max(0,P_{\mathrm{bat}}) + P_{\mathrm{import}}
- \left[\max(0,-P_{\mathrm{bat}}) + P_{\mathrm{export}} + P_{\mathrm{loss}} +
\sum_i P_{\mathrm{demand},i}\,\mathrm{served}_i\right]
$$

Reactive balance is:

$$
\mathrm{residual}_Q =
Q_{\mathrm{PV}} + Q_{\mathrm{wind}} + Q_{\mathrm{gen}} + Q_{\mathrm{bat}}
+ Q_{\mathrm{grid}} + Q_{\mathrm{STATCOM}}
- \left[\sum_i Q_{\mathrm{demand},i}\,\mathrm{served}_i + Q_{\mathrm{loss}}\right]
$$

A dispatch is marked feasible only when no constraint violations remain.

**Load restoration** proceeds incrementally after configured recovery delays. Loads with expired maximum interruption duration are prioritized for immediate restoration; otherwise higher-priority loads are restored first, limited by a configurable per-step restoration fraction.

---

## 4. Rule-Based EMS

The rule-based EMS implements the same controller contract as optimization-based EMS and resolves setpoints in rule order. Supported policies are:

- `renewable_first`
- `battery_reserve_first`
- `cost_aware_grid`
- `islanded_emergency`
- `voltage_support`

At each step it:

1. Clips PV and wind to nonnegative availability.
2. Restores at most one eligible load incrementally, highest priority first, subject to recovery delays and expiration of maximum interruption duration.
3. Responds to measured network violations:
   - thermal overload or undervoltage causes one lower-priority interruptible load to be shed by the restoration/emergency decrement, down to its minimum served fraction;
   - overvoltage causes renewable curtailment by a configured emergency curtailment fraction.
4. Computes renewable surplus or deficit relative to served load.
5. Handles surplus by charging the battery within SOC/ramp bounds and exporting remainder within the grid export limit.
6. Handles deficit according to policy:
   - `battery_reserve_first` and `cost_aware_grid` may import grid power before storage;
   - `cost_aware_grid` chooses grid-first when the import price is at most the configured battery wear cost;
   - the conventional generator is used when it is cheaper than grid import or when islanded;
   - battery discharge is limited by a reserve SOC (configured value, minimum SOC in islanded emergency, or minimum SOC when grid import is cheaper than wear cost in cost-aware mode);
   - remaining deficit is imported if grid-connected;
   - any still-unserved deficit is passed to the coordinator for weighted shedding.
7. In islanded mode, import and export are forced to zero.
8. STATCOM reactive support is requested when local voltage is outside the configured voltage-support deadband; otherwise its configured setpoint is applied.
9. The rule trace is returned with the dispatch for auditability.

---

## 5. Optimization-Based EMS

### 5.1 Receding-Horizon Structure

The optimization EMS solves a finite-horizon problem at every simulation step and executes only the first interval's dispatch. Future values use a **persistence assumption**: current measured load, renewable availability, tariffs, and generator availability are repeated across the horizon. This is explicitly an assumed-profile experiment, not a forecast model.

For step $k$, the optimizer uses seed:

$$
\mathrm{seed}_k = \mathrm{seed}_0 + k
$$

The optimization result, selected candidate, constraint names, feasibility rate, repaired candidate count, and per-generation diagnostics are stored in per-step records. The optimization problem does not mutate simulator state; it receives an immutable context and returns a dispatch request.

### 5.2 Decision Variables

For each horizon timestep $t$ and each load-priority group $i$, decision variables include:

- $P_{\mathrm{PV},t}^{\mathrm{used}} \in [0, P_{\mathrm{PV},t}^{\mathrm{avail}}]$
- $P_{\mathrm{wind},t}^{\mathrm{used}} \in [0, P_{\mathrm{wind},t}^{\mathrm{avail}}]$
- $P_{\mathrm{bat},t} \in [-P_{\mathrm{charge,max}}, P_{\mathrm{discharge,max}}]$
- $P_{\mathrm{import},t} \in [0, P_{\mathrm{import,max}}]$ (zero when islanded)
- $P_{\mathrm{export},t} \in [0, P_{\mathrm{export,max}}]$ (zero when islanded)
- $P_{\mathrm{shed},i,t} \in [0, D_{i,t}(1-\mathrm{served}_{\min,i})]$ for interruptible loads; bounds account for maximum served fraction and first-step minimum-service constraints
- $P_{\mathrm{gen},t}$ when a conventional generator exists
- $Q_{\mathrm{STATCOM},j,t}$ for each STATCOM
- $Q_{\mathrm{bat},t}$ when the battery has an inverter

The decision dimension is therefore proportional to the horizon length and number of controllable resources.

### 5.3 Economic Objective

The single-objective EMS minimizes total operating cost over the horizon:

$$
\begin{aligned}
J = \sum_t \Delta t \Big[
& P_{\mathrm{import},t}\,\pi_{\mathrm{import},t}
- P_{\mathrm{export},t}\,\pi_{\mathrm{export},t} \\
& + |P_{\mathrm{bat},t}|\,c_{\mathrm{deg}}
+ \left(P_{\mathrm{PV},t}^{\mathrm{curt}} + P_{\mathrm{wind},t}^{\mathrm{curt}}\right)c_{\mathrm{curt}} \\
& + \sum_i w_i\,P_{\mathrm{shed},i,t}\,c_{\mathrm{unserved}} \\
& + P_{\mathrm{gen},t}\left(c_{\mathrm{marginal}} + e_{\mathrm{CO_2}}c_{\mathrm{carbon}}\right)
\Big]
\end{aligned}
$$

where curtailment is available renewable minus used renewable, $w_i$ is the load priority weight, and default unserved-energy penalty is $1000$ currency/kWh. The optimization uses default battery degradation unless an explicit degradation cost is supplied.

### 5.4 Constraints

All inequality constraints use the convention $g(x) \le 0$ for feasibility. Constraint violation magnitude is the sum of positive parts:

$$
V(x) = \sum_j \max(0, g_j(x))
$$

Implemented constraints include:

- **Power balance** at every timestep:

$$
\left|\sum_{\text{supply}} P - \sum_{\text{demand}} P\right|
\le \epsilon_{\mathrm{balance}}
$$

represented as two signed inequalities.

- **Battery SOC bounds** at every step from the exact self-discharge and efficiency trajectory;
- **Battery charge/discharge rated power limits** and optional ramp limits;
- **Inverter reactive bounds** against active-power-dependent capability;
- **Renewable availability** upper bounds;
- **Grid import/export limits** and mutual exclusivity (cannot import and export simultaneously);
- **Load maximum-served-fraction limits**;
- **Priority shedding ordering**: shed fraction of a higher-priority group cannot exceed shed fraction of the next lower-priority group;
- **Generator capacity, availability, and ramp constraints**;
- **STATCOM reactive limits and ramp limits**;
- Optional **network constraints** evaluated by an external AC evaluator. Known network constraints include AC convergence, topology validity, undervoltage, overvoltage, thermal overload fraction, and grid-exchange overload fraction.

### 5.5 Deterministic Repair Projection

Every candidate is passed through a deterministic repair projection before evaluation, shared by all optimizers. It proceeds sequentially over the horizon:

1. Clamp battery power to SOC- and ramp-feasible bounds; advance the exact SOC trajectory.
2. Clamp inverter reactive power to capability bounds for the resulting active power.
3. Clamp generator power to capacity, availability, and ramp bounds.
4. Clamp STATCOM reactive power to limits and ramp bounds.
5. Clamp load shedding to configured bounds.
6. Rebalance active power:
   - satisfy deficit with additional renewable usage, then conventional generation when needed for a first-step minimum-service restoration floor, then reduced battery charging, then increased battery discharge;
   - restore previously shed load when supply or grid capacity permits, consuming renewable headroom and battery discharge headroom in priority order;
   - import remaining net demand within limit;
   - remove battery charging if it creates a shortage while shedding;
   - shed lowest-priority loads first when a shortage remains;
   - for surplus, restore shed load, export within limit, reduce battery discharge, and curtail renewable output last.
7. Re-enforce inverter reactive bounds after active-power changes.

If local generation, grid capacity, and interruptible load cannot balance, the remaining signed violation stays visible in the evaluation rather than being hidden. Repair is deterministic and returns a vector inside problem bounds.

### 5.6 Multi-Objective Variants

Two multi-objective formulations exist.

**Network-coupled four-objective formulation** (not the default controlled `multi_objective` wrapper path but available as a problem class) minimizes:

1. operating cost;
2. active network losses over the horizon (kWh);
3. voltage deviation (pu-hours);
4. renewable curtailment (kWh).

Network metrics must be supplied by an external evaluator operating on the decoded dispatch; no network behavior is inferred from EMS dispatch alone.

**Pareto EMS formulation** used when `objective_mode = "multi_objective"` with NSGA-II minimizes four normalized objectives:

$$
f_1 = \frac{C_{\mathrm{economic}}}{s_1}, \quad
f_2 = \frac{\sum_i w_i \sum_t P_{\mathrm{shed},i,t}\,\Delta t}{s_2}
$$

$$
f_3 = \frac{\sum_t \left(P_{\mathrm{PV},t}^{\mathrm{curt}} + P_{\mathrm{wind},t}^{\mathrm{curt}}\right)\Delta t}{s_3}, \quad
f_4 = \frac{\sum_t |P_{\mathrm{bat},t}|\,\Delta t}{s_4}
$$

where $s_1,\dots,s_4$ are positive reference scales (defaults `1000, 100, 100, 100`). Each normalized objective is minimized independently to avoid adding unlike units. For final dispatch selection, the controller scores candidates by weighted sum of the four objectives using default weights $(0.4, 0.3, 0.2, 0.1)$ after ranking feasibility and constraint violation.

### 5.7 Candidate Selection and Auditing

All optimizers rank candidates lexicographically:

1. feasibility (feasible before infeasible);
2. total constraint violation;
3. signed objective values (lexicographic minimization for multi-objective; minimized first objective for economic mode unless direction is `max`).

The EMS controller chooses the best feasible repaired candidate found across all recorded evaluations, adding it to the returned candidate set if it is not already within normalized diversity tolerance. If no feasible candidate exists, it selects the least-violating candidate. It records diagnostics including:

- feasibility before and after repair;
- number of candidates modified by repair;
- violated constraints and their excesses before/after repair;
- per-generation diversity and repair-induced collapse;
- objective best/mean/worst before and after repair;
- selected candidate, original and repaired decision vectors, objective values, constraint values, and dispatch;
- optimizer runtime, evaluations, iterations executed, stopping generation, termination reason, and convergence history.

### 5.8 Optimization Algorithms

All population-based optimizers operate on bounded vectors and use a seeded NumPy generator. Shared ranking uses feasibility-first constrained lexicographic ordering. Convergence history is recorded per generation, including best objectives, violation, feasible count, diversity, and NSGA-II Pareto front size/hypervolume.

#### Particle Swarm Optimization (PSO)

For particle $i$ with velocity $v_i$ and position $x_i$:

$$
v_i' = w v_i + c_1 r_1 (p_i - x_i) + c_2 r_2 (g - x_i)
$$

$$
x_i' = x_i + v_i'
$$

with positions clipped to bounds. Defaults: inertia $w = 0.72$, cognitive and social coefficients $c_1 = c_2 = 1.49$, population size 30, iterations 100 in the standalone optimizer (EMS defaults use smaller population/horizon settings unless configured).

#### Genetic Algorithm (GA)

Uses:

- binary tournament selection of size 3;
- elitism (default 1);
- simulated binary crossover (SBX) with probability 0.9 and distribution index $\eta_c = 20$;
- bounded polynomial mutation with probability 0.1 and distribution index $\eta_m = 20$.

For coordinate-wise SBX with ordered parents $x_1 \le x_2$ and random $u$:

$$
\beta_q =
\begin{cases}
(2u)^{1/(\eta_c+1)}, & u \le 0.5 \\
\left(\frac{1}{2(1-u)}\right)^{1/(\eta_c+1)}, & u > 0.5
\end{cases}
$$

$$
c_{1,i} = \tfrac{1}{2}\left[(x_1+x_2) - \beta_q(x_2-x_1)\right], \qquad
c_{2,i} = \tfrac{1}{2}\left[(x_1+x_2) + \beta_q(x_2-x_1)\right]
$$

Polynomial mutation uses the standard bounded perturbation based on normalized distances to the lower and upper bounds, followed by clipping.

#### Grey Wolf Optimizer (GWO)

With linearly decreasing coefficient over generation $t \in [0,T]$:

$$
a = 2\left(1 - \frac{t}{T}\right)
$$

For each leader wolf $X_k \in \{X_\alpha, X_\beta, X_\delta\}$:

$$
A = 2a r_1 - a, \qquad C = 2 r_2
$$

$$
X_k^{\mathrm{new}} = X_k - A\,\left|C X_k - X\right|
$$

The new position is the average of the alpha, beta, and delta estimates, clipped to bounds.

#### Firefly Algorithm (FA)

For firefly $i$ attracted to brighter firefly $j$ at distance $r_{ij}$:

$$
\beta = \beta_0 \exp(-\gamma r_{ij}^2)
$$

$$
x_i' = x_i + \beta (x_j - x_i) + \alpha \epsilon
$$

where $\epsilon$ is uniformly sampled in $[-0.5, 0.5]$ and randomness parameter $\alpha$ decays over iterations. Positions are clipped to bounds.

#### Experimental SMO-FA Hybrid

An explicitly experimental hybrid combines swarm/social movement, local leadership, firefly attraction, and mutation. The population is randomly partitioned into groups each generation; a local leader is identified within each group by constrained rank. Candidate update:

$$
x' = x + c r_1 (l - x) + \beta (f - x) + \alpha \epsilon
$$

where $l$ is the local leader, $f$ is an optional brighter firefly, and $\epsilon$ is bounded uniform perturbation. The implementation notes it is not a reproduction of a published SMO-FA method.

#### NSGA-II

Multi-objective optimization delegates to `pymoo`'s constrained NSGA-II, including binary non-dominated sorting, crowding-distance survival, SBX crossover, and polynomial mutation. All objectives are minimized and constraints follow GridTwin's $g(x) \le 0$ convention. It returns the constrained non-dominated front and records Pareto front size and optional hypervolume relative to a configured reference point. Multi-objective EMS mode requires NSGA-II and enforces a minimum population size of 4.

#### Finite-Candidate Reconfiguration

Network reconfiguration is handled as a finite-candidate search over valid switching states rather than a continuous evolutionary search. Candidate switch actions are evaluated against topology validity and AC constraints, with switching costs included in the objective where configured.

---

## 6. Steady-State AC Distribution Network Model

### 6.1 IEEE 33-Bus Benchmark

The primary distribution-network case uses `pandapower`'s standard `case33bw` network:

- base apparent power: $S_{\mathrm{base}} = 10\,\mathrm{MVA}$;
- nominal voltage: $V_{\mathrm{base}} = 12.66\,\mathrm{kV}$;
- solver: Newton-Raphson;
- initialization: flat start;
- maximum iterations: 20;
- convergence tolerance: $10^{-8}\,\mathrm{MVA}$;
- voltage angles calculated.

The documented unmodified base case has:

- active load: $3715\,\mathrm{kW}$;
- reactive load: $2300\,\mathrm{kvar}$;
- active losses: $202.6771\,\mathrm{kW}$;
- reactive losses: $135.1410\,\mathrm{kvar}$;
- minimum voltage: $0.913090\,\mathrm{pu}$ at bus 18;
- maximum voltage: $1.0\,\mathrm{pu}$ at the slack bus;
- 37 branches: 32 in service and 5 open ties.

A critical caveat is that `case33bw` sets line current ratings to $99999\,\mathrm{kA}$ as a placeholder. GridTwin explicitly treats this value as unavailable for thermal assessment. Thermal loading is calculated only when a valid physical current rating exists:

$$
\text{loading}_{\%} = \frac{\max(|I_{\mathrm{from}}|, |I_{\mathrm{to}}|)}{\text{rated current}} \times 100
$$

Branch currents are reported as the larger terminal RMS current. If no valid rating is available, `rated_current_a` and `loading_percent` remain unavailable with an explicit reason, and relative current utilization is reported instead.

### 6.2 Network Topology and Switching

The IEEE 33-bus topology catalog contains 33 physical branches/lines, including the normally open ties:

- `tie_33`: bus 21–bus 8
- `tie_34`: bus 9–bus 15
- `tie_35`: bus 12–bus 22
- `tie_36`: bus 18–bus 33
- `tie_37`: bus 25–bus 29
- `sectionalizing_5_6`: bus 5–bus 6

Topology validation checks:

- connectivity and isolated buses;
- island count;
- radiality;
- parallel branches;
- switch state consistency and allowed switching operations.

Switching events are configured with time, switch identifier, and action. Switching cost is charged when an operation is performed. In islanded operation, each energized electrical island must have either a utility reference or an active grid-forming source; if an energized island lacks a reference, a topology/operating-mode error is raised. Island assignment sets the first suitable grid-forming candidate as slack.

### 6.3 Custom Distribution Networks

Custom networks can be constructed programmatically with explicit buses, lines, transformer/line parameters, loads, generators, storage, and grid connections. Line parameters use ohm/km, kA, and km; conversion to per-unit quantities is performed at the network boundary. The custom network builder validates bus identifiers, connectivity, profiles, line lengths, and operating limits before constructing the pandapower network.

### 6.4 Reactive Power and Voltage Control in AC Power Flow

Several reactive devices are represented in the pandapower model:

- PV, wind, and battery inverters as static generators or storage elements with active power in MW and reactive capability in Mvar;
- grid-forming elements represented with voltage reference and reactive limits;
- STATCOMs as shunts (fixed or Volt-Var) or as PV-bus generators for voltage regulation;
- utility grid reactive exchange as a reference variable when available.

The reactive solver iterates:

1. solve AC power flow;
2. compute required Volt-Var reactive output from bus voltages;
3. update device reactive setpoints;
4. damp updates by factor 0.5;
5. repeat until voltage and reactive changes fall below tolerances or iteration limit is reached.

For grid-forming inverter elements, reactive bounds are recomputed from realized active power and the power flow is re-solved when bounds change.

### 6.5 AC Constraints and Derived Quantities

For each converged snapshot, the network result stores:

- bus voltage magnitude and angle;
- in-service status and load at each bus;
- branch currents, ratings, loading percentage, and active/reactive losses;
- total active and reactive losses;
- converged status and constraint feasibility;
- active and reactive AC balance residuals;
- voltage and thermal violations;
- switching state and switching cost.

Known network constraint values passed to the EMS problem include:

- AC power-flow convergence;
- topology validity;
- undervoltage amount;
- overvoltage amount;
- thermal overload fraction;
- grid-exchange overload fraction.

### 6.6 Network Performance Metrics

Aggregated metrics over snapshots include:

$$
E_{\mathrm{loss},P} = \Delta t \sum_s P_{\mathrm{loss},s}, \qquad
E_{\mathrm{loss},Q} = \Delta t \sum_s Q_{\mathrm{loss},s}
$$

$$
V_{\min} = \min_{s,b} V_{s,b}, \qquad
V_{\max} = \max_{s,b} V_{s,b}
$$

$$
V_{\mathrm{dev}} = \frac{1}{N_{s}N_{b}}\sum_{s}\sum_{b}|V_{s,b} - 1.0|
$$

Renewable penetration is computed as:

$$
\eta_{\mathrm{renew}} =
\frac{\sum_t P_{\mathrm{renew},t}\,\Delta t}{\sum_t P_{\mathrm{load},t}\,\Delta t}
$$

when both profiles are supplied, and is not inferred from power-flow results alone.

---

## 7. Reduced-Order Dynamic Frequency Simulation

The dynamic-frequency model is a separate differential-equation simulation, not a power-flow configuration. Frequency is represented as deviation $\Delta f$ in Hz from nominal frequency $f_0$. The aggregate swing equation is:

$$
M \frac{d(\Delta f)}{dt} = P_{\mathrm{imbalance}} + P_{\mathrm{control}} - D\,\Delta f
$$

where:

- $M$ is aggregate inertia in $\mathrm{kW\cdot s/Hz}$;
- $D$ is damping in $\mathrm{kW/Hz}$;
- power terms are in kW.

### 7.1 Inertia Sources

Synchronous inertia can only be assigned to synchronous generators. Virtual inertia can only be assigned to an explicitly grid-forming inverter or a grid-forming battery. Grid-following inverters cannot contribute inertia. Total online inertia at each instant is the sum over active resources:

$$
M_{\mathrm{online}} = \sum_{i \in \mathrm{active}} M_i
$$

If no synchronous or virtual inertia remains online, simulation fails with an explicit dynamic error.

### 7.2 Droop and Response Dynamics

Each resource has droop gain $K_i$ in $\mathrm{kW/Hz}$, maximum up/down response limits, ramp rate, first-order time constant $\tau_i$, and delay $d_i$. For active resource $i$:

$$
P_{i,\mathrm{target}} =
\mathrm{clip}\left(-K_i \Delta f,\; -P_{i,\max}^{\mathrm{down}},\; P_{i,\max}^{\mathrm{up}}\right)
$$

when the response delay has elapsed, otherwise zero. The response state follows:

$$
\tau_i \frac{dP_i}{dt} =
\mathrm{clip}\left(P_{i,\mathrm{target}} - P_i,\;
-R_i^{\mathrm{ramp}},\; R_i^{\mathrm{ramp}}\right)
$$

Post-integration, response is clipped to up/down limits.

### 7.3 Grid Coupling and Secondary Control

When grid-connected, grid frequency-stiffness response follows:

$$
P_{\mathrm{grid,target}} = -K_{\mathrm{grid}}\,\Delta f
$$

$$
\tau_{\mathrm{grid}}\frac{dP_{\mathrm{grid}}}{dt}
= P_{\mathrm{grid,target}} - P_{\mathrm{grid}}
$$

When disconnected, grid response is held at zero.

Secondary control is a bounded integrator with delay, gain $K_{\mathrm{sec}}$ in $\mathrm{kW/(Hz\cdot s)}$, ramp limit, and symmetric saturation:

$$
\frac{dP_{\mathrm{sec}}}{dt} =
\mathrm{clip}\left(-K_{\mathrm{sec}}\,\Delta f,\;
-R_{\mathrm{sec}}^{\mathrm{ramp}},\; R_{\mathrm{sec}}^{\mathrm{ramp}}\right)
$$

with the rate set to zero when the secondary output is saturated in the same direction. Secondary control activates only after its configured delay.

Load damping and frequency-sensitive load effects enter through $D$:

$$
D = D_{\mathrm{damping}} + K_{\mathrm{freq\text{-}sensitive\,load}}
$$

### 7.4 Events and Load Shedding

Supported disturbance events are:

- `load_increase` (subtracts $\Delta P$ from disturbance);
- `load_decrease` (adds $\Delta P$);
- `renewable_drop` (reduces target grid-following inverter output and disturbance);
- `generator_outage` (removes a synchronous generator's base output, response, inertia, and active status);
- `grid_disconnection` (requires an available grid-forming or synchronous source; removes initial grid import and grid response from the disturbance);
- `grid_reconnection` (accepted only if $|\Delta f| \le \Delta f_{\max,\mathrm{reconnect}}$; otherwise rejection is recorded).

Under-frequency load shedding stages have a trigger frequency and shed amount. Stages are sorted from highest to lowest trigger frequency, and each stage is one-shot: when frequency falls to or below its trigger, the stage sheds up to its configured power or remaining load. Shed power enters the swing balance as positive supply and is held over the following interval.

Initial load and generation define the pre-event operating point. An initial mismatch intentionally starts a transient at $t=0$.

### 7.5 Numerical Integration and Metrics

The state vector is:

$$
x = \left[\Delta f,\; P_1,\dots,P_N,\; P_{\mathrm{grid}},\; P_{\mathrm{sec}}\right]
$$

Integration uses classical fourth-order Runge–Kutta (RK4) with a configurable number of substeps per output timestep:

$$
x_{n+1} = x_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)
$$

Events align with configured output timesteps and at most one event is allowed per timestep.

Reported dynamic metrics include:

- maximum frequency deviation;
- minimum and maximum frequency;
- maximum absolute RoCoF;
- frequency nadir and time of nadir;
- settling time: first time after the last disturbance from which frequency stays within the settling band for all later samples;
- time outside configured frequency limits, computed with linear crossing interpolation between samples;
- load-shed energy using left-endpoint zero-order hold over intervals;
- online inertia;
- applied events and reconnection rejections.

### 7.6 Explicitly Omitted Physics

The dynamic model explicitly excludes:

- voltage and angle dynamics;
- network electromechanical modes;
- governor valve/turbine stage detail;
- converter inner control loops and current limits;
- relay protection coordination;
- electromagnetic transients;
- synchronization physics;
- battery SOC depletion during frequency response.

It is a reduced-order frequency-response study, not an EMT, protection, or validated transient-stability model.

---

## 8. Experiments, Benchmarking, Evaluation, and Reporting

### 8.1 Seeded Repeated Experiments

Experiments record random seeds, serialized configuration, software versions, runtime, objective values, feasibility, and convergence history. Repeated independent seeds are used for algorithm comparisons. A scenario fingerprint identifies identical scenario inputs across strategies.

The benchmark runner:

- runs each requested strategy against identical scenario inputs for a sequence of seeds;
- maps `rule-based` to the rule-based EMS and other strategies to the optimization EMS;
- uses multi-objective NSGA-II mode for `nsga2` and economic mode for other optimizers;
- records feasibility and summary metrics per run;
- aggregates metrics with mean, median, and sample standard deviation;
- attaches validation summaries for all runs;
- exports CSV, JSON, metadata, plots, and reports.

### 8.2 Evaluation Metrics

Reported energy and cost metrics include:

- load demand, served load, unserved energy;
- PV and wind generation used and curtailed;
- renewable availability, utilization, and penetration;
- grid import/export energy, emissions, and carbon cost;
- conventional generation, cost, and emissions;
- battery throughput, charging/discharging energy, final/min/mean/max SOC, self-discharge, degradation proxy cost, and intervention count;
- demand-response reductions, deferred/recovered/cancelled energy, and compensation cost;
- load-priority metrics per load: priority weight, unserved and weighted unserved energy, shedding duration, interruption count, maximum interruption duration, restored energy;
- reactive dispatch energy by device;
- total operating cost including grid purchases, exports, degradation, conventional generation, switching cost, demand-response compensation, carbon cost, and unserved-energy penalty where configured.

Total operating cost is computed as:

$$
\begin{aligned}
C_{\mathrm{total}} = {}&
E_{\mathrm{import}}\pi_{\mathrm{import}}
- E_{\mathrm{export}}\pi_{\mathrm{export}}
+ C_{\mathrm{deg}} + C_{\mathrm{gen}} + C_{\mathrm{switch}} \\
& + C_{\mathrm{DR}} + C_{\mathrm{carbon}} + C_{\mathrm{unserved}}
\end{aligned}
$$

where carbon cost covers grid imports and conventional generation, and unserved cost uses the configured unserved-energy cost if present.

### 8.3 Independent Validation

A read-only validator checks persisted simulation artifacts without modifying results. Its checks cover:

- required artifacts present;
- active and reactive power balance;
- renewable availability and curtailment identities;
- battery SOC/energy balance;
- grid import/export limits;
- load served/unserved, demand-response, and weighted shedding accounting;
- STATCOM reactive limits;
- voltage constraints;
- thermal constraints using valid ratings only;
- dispatch–network consistency;
- AC status classification;
- operating constraint accounting;
- optimization diagnostics consistency.

Validation tolerances include $10^{-4}\,\mathrm{kW}$ for EMS balance, $10^{-4}$ for AC residuals, $10^{-4}$ for accounting identities, $10^{-5}$ for cross-artifact matching, $10^{-9}\,\mathrm{pu}$ for voltage limits, and $10^{-6}$ for SOC checks. Failures are recorded with status and examples rather than repaired.

### 8.4 Statistical Comparisons

When at least 10 matched independent seeds exist per comparison, paired two-sided Wilcoxon signed-rank tests are performed against the rule-based reference for:

- total cost including unserved energy;
- weighted unserved energy.

If all paired differences are zero, the test is marked identical with $p=1$. Otherwise SciPy's `wilcoxon` is used. Holm–Bonferroni correction is applied across tested comparisons in ascending $p$-value order:

$$
p_{\mathrm{Holm},(i)} = \min\left(1,\; \max_{j \le i} (m-j+1)p_{(j)}\right)
$$

Aggregate comparison statistics include objective best/mean/median/worst with population standard deviation for experiment records, feasibility rate, mean execution time, convergence characteristics (initial/final objective, change, generation to final best), and network metric summaries.

### 8.5 Outputs and Plots

Generated outputs include structured summary and time-series records, dispatch traces, load results, network results, power-flow rows, bus voltages, line loadings, violations, optimization diagnostics, validation reports, and configuration/metadata for reproducibility. Research plots include convergence curves, algorithm comparisons, voltage profiles, active and reactive losses, dispatch and SOC trajectories, and Pareto fronts.

---

## 9. Key Assumptions, Limitations, and Interpretation Notes

1. **Quasi-static EMS simulation is not a transient stability model.** It uses interval energy balance and assumes steady-state feasibility within each interval.
2. **Optimization EMS uses persistence forecasts**, not predictive forecasting; future horizon values repeat current measurements. Results should be interpreted as an assumed-profile MPC experiment.
3. **Battery degradation is a linear throughput proxy**, not electrochemical ageing.
4. **Wind and PV models are deterministic** given configuration and time; stochastic weather generation is outside the component models.
5. **IEEE 33-bus thermal results require explicit ratings.** The standard benchmark's $99999\,\mathrm{kA}$ placeholder is invalidated as a physical rating; loading is not reported as meaningful without valid limits.
6. **AC reactive control is iterative and approximate.** STATCOM shunts are voltage-dependent via $V^2$, and Volt-Var updates use damping and tolerances specified above.
7. **Islanded AC operation requires a grid-forming reference** in every energized island. Operating-mode errors are raised rather than silently energizing islands without a reference.
8. **Coordinated dispatch records violations rather than hiding residual infeasibility.** Saturated utility import caps trigger the implemented all-load trip policy; other shortages are allocated by priority shedding and any residual remains visible.
9. **Dynamic frequency simulation is reduced-order** and omits network, protection, converter inner-loop, and electromagnetic transient physics. It is separate from quasi-static and AC power-flow results.
10. **No LP/MILP reference optimizer is implemented** despite declared Pyomo/HiGHS dependencies; stated benchmark limitations explicitly note this absence.
11. **Paired significance tests require at least 10 matched seeds** and are Holm-adjusted; with smaller run counts, comparisons are descriptive only.
12. **Deterministic reference values** for the standard IEEE 33-bus base case should be quoted with the `pandapower` version, base quantities, and solver settings, because losses and voltages depend on those details.

---

## 10. Summary

GridTwin combines three complementary layers: a seeded quasi-static EMS simulator with detailed component and dispatch accounting; an AC distribution-network simulator built on `pandapower` that supports IEEE 33-bus and custom reconfigurable networks with reactive/Volt-Var control; and a reduced-order RK4 frequency-dynamics simulator with inertia, droop, grid coupling, secondary control, disturbances, and staged load shedding. Its optimization stack provides a common constrained problem interface with deterministic repair, receding-horizon EMS dispatch, single- and multi-objective formulations, and multiple seeded metaheuristics, together with repeated-seed benchmarking, statistical testing, independent artifact validation, and reproducible reporting outputs.
