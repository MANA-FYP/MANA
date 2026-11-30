# Terrain-aware MPC for the chair: design

Status: a design, not an implementation. Phase IV of the plan asks for motor control with encoder feedback (PID first), then a terrain-aware constrained Model Predictive Control (MPC). This note says what we would build for the simulated stair-climbing chair in Gazebo Harmonic (ROS 2 Jazzy), how it sits under the decision core, how we would test it, and how long it would honestly take. It is research-level work: the stair part has no published recipe we could copy.

## 1. What the literature gives us

I searched for MPC on tracked robots and stair-climbing chairs, tip-over margins, adaptive MPC and solvers. Findings, stated plainly:

- **No paper found does MPC on a wheel-and-track stair-climbing wheelchair.** The closest are MPC for tracked and skid-steer vehicles on the flat, MPC with rollover constraints for wheeled off-road vehicles, pitch control of stair-climbing chairs without MPC, and MPC for a self-balancing chair. Our combination is new, which is a result for the project and also a risk.
- Tracked-vehicle MPC mostly uses a **slip-based or kinematic model** and adds robustness for slip. Cost is the main limit.
- Tip-over is usually measured with the **energy stability margin** (Messuri and Klein, 1985, legged vehicles) or the **force-angle measure** (Papadopoulos and Rey). Both come from the centre of mass (CoM) and the support polygon, so they can be written for our chair.
- Adaptive MPC for payload mostly estimates mass and CoM online with recursive least squares or a Kalman filter. Found for legged and wheeled robots in simulation, not for chairs.
- Solvers: the acados authors report, on a chain-of-masses benchmark (their Table 5), a median of 1.05 ms per iteration against 59.84 ms for IPOPT called through CasADi. Nav2's MPPI is a different method (sampling-based), see section 5.

### References

Only works I found by search. I read abstracts and summaries, not every full text; where I only saw a summary it is marked.

1. Verschueren, Frison, et al. "acados: a modular open-source framework for fast embedded optimal control." *Mathematical Programming Computation* 14, 147-183, 2022. https://arxiv.org/abs/1910.13753 . Table 5 (chain of masses, closed loop): median 1.05 ms per iteration for acados, 59.84 ms for IPOPT through CasADi, as reported by the authors; not measured on our hardware.
2. Andersson, Gillis, Horn, Rawlings, Diehl. "CasADi: a software framework for nonlinear optimization and optimal control." *Mathematical Programming Computation* 11(1), 1-36, 2019. https://doi.org/10.1007/s12532-018-0139-4 (abstract only).
3. Stellato, Banjac, Goulart, Bemporad, Boyd. "OSQP: an operator splitting solver for quadratic programs." *Mathematical Programming Computation* 12(4), 637-672, 2020. https://arxiv.org/abs/1711.08013 . Warm starts and factorisation caching suit MPC.
4. Ferreau, Kirches, Potschka, Bock, Diehl. "qpOASES: a parametric active-set algorithm for quadratic programming." *Mathematical Programming Computation* 6(4), 327-363, 2014. https://doi.org/10.1007/s12532-014-0071-1 . Written for MPC.
5. Fiedler, Karg, Lueken, Brandner, Heinlein, Brabender, Lucia. "do-mpc: towards FAIR nonlinear and robust model predictive control." *Control Engineering Practice* 140, 105676, 2023. https://doi.org/10.1016/j.conengprac.2023.105676 . Python toolbox on CasADi/IPOPT, good for prototyping.
6. Messuri, Klein. "Automatic body regulation for maintaining stability of a legged vehicle during rough-terrain locomotion." *IEEE Journal of Robotics and Automation* 1(3), 132-141, 1985. https://dblp.uni-trier.de/rec/journals/trob/MessuriK85.html . Origin of the energy stability margin (I saw later papers' description of it, not the original text).
7. Papadopoulos, Rey. "The force-angle measure of tipover stability margin for mobile manipulators." *Vehicle System Dynamics* 33(1), 2000. https://doi.org/10.1076/0042-3114(200001)33:1;1-5;FT029 ; sensitive to CoM height, cheap to compute.
8. Gocer, Baslamisli. Slip-based MPC for trajectory following of unmanned tracked vehicles. *Machines* 13(9), 817, 2025. https://www.mdpi.com/2075-1702/13/9/817 (summary only; check the exact title before citing).
9. Focchi et al. "Pseudo-kinematic trajectory control and planning of tracked vehicles." arXiv 2409.18641. https://arxiv.org/abs/2409.18641 . Control-oriented track model with Lyapunov control, not MPC.
10. "Real-time nonlinear model predictive control of heavy-duty skid-steered mobile platform for trajectory tracking tasks." Paz, Mustalahti, Dastranj, Mattila. arXiv 2510.02976, 2025. https://arxiv.org/abs/2510.02976 . Multiple-shooting NMPC at real-time rate.
11. Zhu et al. Comparison of PD, sliding mode, control-Lyapunov, NMPC, tube NMPC and model-predictive sliding mode on a skid-steer robot. *Robotics and Autonomous Systems*, 2023. https://macsphere.mcmaster.ca/bitstream/11375/31150/2/081-1-s2.0-S0921889023000039-main.pdf (summary only; title and exact authors not confirmed). A model for our baseline comparison.
12. "Model predictive control for aggressive driving over uneven terrain." arXiv 2311.12284. https://arxiv.org/abs/2311.12284 . Rollover and ditch-crossing constraints; the paper says that an earlier work it cites ran a 3D rigid-body model with tire forces in MPC at a control rate of 3 Hz, about a tenth of its own target rate.
13. "High-speed, all-terrain autonomy: ensuring safety at the limits of mobility." arXiv 2603.20525. https://arxiv.org/abs/2603.20525 . Energy-based rollover constraint on non-planar terrain.
14. Quaglia et al. Stair-climbing wheelchair design, Politecnico di Torino (RAAD 2018). https://iris.polito.it/bitstream/11583/2848712/5/quaglia%20paper%20043%20raad%202018%20eng%20revdef.pdf . CoM must sit over the step contacts when climbing (summary only; title not confirmed).
15. Pitch-angle control of an inverted-pendulum stair-climbing wheelchair. *ROBOMECH Journal*, 2020. https://link.springer.com/content/pdf/10.1186/s40648-020-00171-4.pdf . Pitch control to stop the wheels running away on stairs; no MPC.
16. Nonlinear MPC for a self-balancing wheelchair. *IEEE Access*, 2024. https://doaj.org/article/4823dd6e911a4a1fa0efa2788db1ac34 (listing only; title as found).
17. Amanzadeh, Chunawala, Fawcett, Leonessa, Akbari Hamed. "Predictive Control with Indirect Adaptive Laws for Payload Transportation by Quadrupedal Robots." arXiv 2603.08831. https://arxiv.org/abs/2603.08831 . A quadruped: an adaptive estimator of the payload-dependent walking-model properties feeds a predictive planner with a stability constraint. Not a wheeled or tracked robot.
18. Trivedi et al. Stochastic MPC with Gaussian-process skid-steer models. arXiv 2411.03289. https://arxiv.org/abs/2411.03289 . Learned terrain model with chance constraints; a later idea, not a first step.
19. Nav2 MPPI controller documentation. https://docs.nav2.org/configuration/packages/configuring-mppic.html . It cites "Information theoretic model predictive control" (Williams et al.); I did not verify that paper's details here.

Items 8, 11, 14 and 16 need their titles and authors checked against the source before they go in the report.

## 2. Where it sits

```
user / planner  ->  decision core (supervisor)  ->  MPC (tracker)  ->  wheel and track drives
                    mode, speed limit, stop         inside the limits
```

The core stays the safety supervisor. The MPC only chooses how to follow the commanded path inside what the core allows.

- The core's **speed limit** is an upper bound on the commanded speed, always.
- A core **stop** is not a cost term. When the core says stop, the MPC is bypassed and the host brakes along its own braking curve (the same one the core already uses to work out stopping distance). The MPC cannot delay or soften a stop.
- The **mode** (wheels or tracks) is the core's choice. The MPC runs with the model for the current mode and does not switch it.
- If the MPC has no feasible solution, or takes longer than its budget, the host falls back to the last safe command, then to a controlled stop, and reports it. It never sends an infeasible command.
- The MPC may ask the core for less (for example, a lower speed because the stability margin is small). It may not ask for more.

## 3. Model

Two models, one for each part of the trip. Both are deliberately small.

### 3.1 Floor and slope (wheels or tracks): kinematic with first-order drive lag

- States: x, y, heading psi, forward speed v, yaw rate w.
- Inputs: speed command v_cmd and yaw-rate command w_cmd (the host turns these into left and right drive speeds).
- Dynamics: unicycle kinematics, with v and w following their commands through a first-order lag fitted to Gazebo step responses. Tracks add a slip term on turning, fitted from data (the pseudo-kinematic idea in reference 9).
- On a slope, add the gravity term to the lag so a payload shows up as a changed steady-state torque, not as a changed speed.

### 3.2 Stairs: pitch-plane model

A planar model in the vertical plane along the stairs, with:

- States: distance along the slope s, speed v, body pitch theta, pitch rate q.
- Inputs: total drive force F (from the track torque and sprocket radius) and, if the seat can tilt, a seat or body pitch command.
- Payload: total mass m = m_chair + m_user, CoM at height h and offset d from the track centre, **both functions of the payload**.
- Pitch dynamics: theta'' = (m g (d cos(theta) - h sin(theta)) + torque from drive and nosing) / I_pitch, I_pitch about the contact edge. This is the part the mechanical team must confirm.
- Support: on stairs the track touches the step nosings. The two outermost nosing contacts under the track give the support line in the pitch plane.

### 3.3 Stability margin

Pitch plane, on stairs: the margin is the horizontal distance from the CoM projection to the nearest support contact, along the slope, in metres, normalised by the support length. Constraint: margin >= m_min.

Full (floor, slope, roll): the support polygon is the convex hull of the contact points (four wheels, or the two tracks' contact patches). Use the **normalised energy stability margin** (reference 6): the least extra potential energy to tip the chair over any polygon edge, divided by weight. Reference 7's force-angle measure is the alternative if we want inertial forces from acceleration included without extra work. I would start with the energy margin because it is a smooth function of the CoM and a few edge normals, so the solver can differentiate it.

Both measures use the chair's CoM, so payload variation changes the margin directly. That is why the payload belongs in the model.

## 4. Optimisation problem

At each step solve, over horizon N with step dt:

minimise, over the inputs u_0..u_{N-1} and the states:

- tracking: sum of q_p |position error|^2 + q_v (v - v_ref)^2 + q_psi (heading error)^2
- comfort: r_u |u|^2 + r_du |change in u|^2, and a pitch-rate term for the user
- energy: r_e (drive force x speed), a proxy for battery energy
- terminal: a cost on the end state from the LQR solution on the linearised model
- slack penalty on the soft constraints

subject to:

| Constraint | Form | Kind |
|---|---|---|
| speed | 0 <= v <= v_limit from the core | hard (bound) |
| stop | v_limit = 0 gives v = 0 for the whole horizon | hard |
| actuator | motor torque and speed limits from the torque curve, rate limit on the command | hard |
| pitch and roll | abs(theta) <= theta_max, abs(phi) <= phi_max | soft with a large penalty, hard on the command |
| stability | margin >= m_min (energy or support-line distance) | soft with a large penalty, with a hard floor above zero |
| terrain | the stair or slope geometry from perception sets the model and the reference | not a constraint, an input |
| dynamics | the model of section 3 | equality |

Soft limits use slack variables so the problem stays feasible under disturbance; the slack is penalised heavily and logged. The hard limit on the command is applied to what is sent, not only inside the solver, so a bad solve cannot break it (the sketch in section 8 does this).

Numbers to start with (to be tuned in Gazebo, not claimed to be right): dt 0.05 to 0.1 s, N = 20 to 30 (a 1.5 to 2 s look-ahead), control rate 10 to 20 Hz, inner motor loop at 100 Hz or more.

## 5. Solver choice

| Option | Use | For | Against |
|---|---|---|---|
| numpy projected gradient or OSQP (linear MPC) | Speed tracking, flat floor | No heavy dependency, runs on the laptop | Linear only |
| CasADi + IPOPT (or do-mpc on top) | Prototype of the nonlinear stair model | Easy to write, the model is symbolic, exact derivatives | Tens of ms or more per solve in reference 1's benchmark; may miss 10 to 20 Hz |
| acados (SQP-RTI, HPIPM) | The real-time nonlinear solver | Low milliseconds per iteration, C solver code built from a CasADi model, Python interface, BSD licence | Build step; a worse fit for quick edits; needs care installing on the lab PC |
| Nav2 MPPI | Not for this | Already in Jazzy, tuned for path following | It is sampling-based: it simulates random control sequences and weights them. It does not give hard guarantees on constraints, which is what the stability margin needs. Fine as a planner, not as the safety-limited tracker |

Recommendation: **prototype in CasADi** (offline, on the lab PC) to settle the model and cost, then **move the same model to acados with SQP-RTI** for the real-time version. Use OSQP or the numpy sketch for the linear flat-floor controller from the start. This follows the usual path in the references: one model description (CasADi), two solvers. All solving runs on the lab PC (the laptop stays light).

I have not benchmarked any of these on our model. The timings above are from the references, on their problems.

## 6. Baselines

1. **PID.** Per-drive speed PID on encoder feedback, with feed-forward from the speed command. This is the phase-one deliverable and the floor to beat.
2. **State feedback.** LQR on the linearised pitch-plane model, with pitch and speed states. Shows what MPC adds over a single linear gain.
3. **Non-adaptive MPC.** The same MPC with fixed nominal mass and CoM. Isolates the value of the adaptive part.
4. **Adaptive terrain-aware MPC.** The proposal: payload mass and CoM estimated online (recursive least squares or a Kalman filter on the drive torque and pitch, in the manner of reference 17, a quadruped, and the other legged work), and the terrain (slope, step height and depth) from perception.

All four get the same reference and the same disturbances.

## 7. Test plan in Gazebo

The 15 degree slope, stairs up and down, floor, obstacles, payload, controlled stop, recovery, sensor noise and actuator faults from the plan, each run for all four controllers.

| Scenario | Variations |
|---|---|
| Floor, straight and turn | 0.3, 0.6, top speed |
| 15 degree slope, up and down | payload 60, 100, 150 kg |
| Stairs up, tracks | 150 kg; payload with the CoM forward and back |
| Stairs down, tracks | as above; only after the user says yes (core rule) |
| Obstacle, then stop | core stop injected at random times |
| Recovery | push or slip on a step, then regain a safe posture |
| Sensor uncertainty | noise and delay on encoder, IMU and the stair estimate |
| Actuator fault | one track loses 30 to 100 percent torque |

Metrics, per run, with at least ten runs per cell and the spread reported:

- tracking error: RMS and maximum, cross-track and speed
- peak pitch and peak roll, and the time above 80 percent of the limit
- **minimum stability margin** over the run
- energy: the integral of drive power
- **stopping distance** after a core stop, against the core's own prediction
- solver time (median, 99th percentile, misses of the control period)
- constraint violations (should be zero for hard ones; count and size for soft)

A controller passes only if the hard limits hold in every run. Report where each controller fails, not only the averages. Gazebo's track contact is a simplification, so results show relative order, not real-world numbers; say so in the report.

## 8. What we can do now, and what we need

### Now, with the SDF's numbers

From `src/mana_sim/models/mana_chair/model.sdf`: body 25 kg, four wheels at 1.5 kg each, two tracks at 20 kg each (so 73 kg before a user: 25 + 2 for the carrier + 4 x 1.5 + 2 x 20), the wheel and track lift limits, and the track geometry in the model (track bodies 0.7 m long with 0.8 m angled links, spaced 0.48 m apart). That is enough for:

- the flat and slope controller (section 3.1) with lag and slip fitted to Gazebo
- the pitch-plane model with **placeholder** CoM and inertia computed from the SDF links plus a point mass for the user
- the stability-margin code and its test
- all baselines, the test harness and the metrics

A user at 150 kg design payload is a point mass we add; the SDF has no user.

### Needs the mechanical team

- Real **masses** of chair, batteries, motors, tracks, and the seat.
- **CoM** of the empty chair and the seat position range (so the CoM with a user can be computed).
- **Inertia** about the pitch axis.
- **Track geometry**: length, contact length, sprocket radius, nose angle, and the mechanical limit on climb angle.
- **Motor torque and speed curves**, gear ratios, and the drive's current and rate limits.
- **Friction**: track against step nosing.
- What the **seat or CoM shift** mechanism can do, if there is one: range and rate.
- Stability limits they already use for design (maximum pitch and roll, minimum margin).

Without these the stair model is a template and its limits are placeholders. Do not present stair results as predictions for the real chair until they are in.

### Sketch

`tools/mpc_sketch.py` is a small speed-tracking MPC in numpy only (scipy is not in the demo venv). It uses a lagged speed model, a condensed problem solved by accelerated projected gradient, the core's limit as an upper bound, an acceleration limit on the command (it applies to rises: when the core's limit drops, the command drops to it at once, which is the safe direction), and a stop that overrides the solver. `tests/test_mpc_sketch.py` checks that the command never exceeds the limit, that rises obey the acceleration bound, that a limit dropping from 1.0 to 0.3 cuts the command at the next step, and that a stop gives zero command and a halted chair. It shows the structure fits; it is not the stair MPC and it makes no claim about the real chair.

## 9. Phased plan

Estimates are for one person working part time on this next to other tasks, and include fixing what goes wrong. They are not promises.

| Phase | Work | Estimate |
|---|---|---|
| 1 | Encoder feedback, per-drive PID, step-response tests, fit the speed lag in Gazebo | 2 to 3 weeks |
| 2 | Linear MPC for floor and slope tracking under the core's limits; baselines PID and LQR; test harness and metrics | 3 to 4 weeks |
| 3 | Pitch-plane stair model, stability margin, placeholder parameters; CasADi prototype; check the model against Gazebo stair runs | 4 to 6 weeks |
| 4 | Real-time version in acados, ROS 2 node, fallback and stop handling, timing on the lab PC | 3 to 4 weeks |
| 5 | Payload and CoM estimation (adaptive); non-adaptive against adaptive comparison | 3 to 4 weeks |
| 6 | Full test matrix, faults and noise, write-up | 3 to 4 weeks |

Total about 18 to 25 weeks. The stair model (phase 3) is the largest risk: if Gazebo's track contact does not behave like the pitch-plane model, we may spend that time on the model, not the controller. A fallback worth agreeing early: if time runs short, deliver phases 1 to 3 and a PID and LQR against a linear MPC on floor and slope, with the stair model and stability margin shown offline.

## 10. Risks

- No published recipe for this exact machine; we are adapting from tracked-vehicle, rollover and chair papers.
- Solver time on the nonlinear model may miss the period; acados RTI is the mitigation, and the fall-back command keeps it safe.
- Gazebo's track and step contact is approximate; tuned controllers may not carry over to hardware.
- Estimated payload and CoM can be wrong; the margin constraint should include a safety allowance, and the core's own limits stay in force.

## Phase 1-2 delivered (speed tracker, PID and linear MPC)

What exists: `src/mana_sim/mana_sim/tracker.py` (numpy only) with `PidTracker` (the baseline) and `MpcTracker`, both called as `step(v_ref, v_meas, speed_limit, stop, pitch) -> u`.

- **Model.** First-order lagged speed, v[k+1] = a v[k] + b u[k] + gs sin(pitch) (pitch is REP 103 as in `MotionReport.pitch_rad`: nose down positive, so uphill is negative), plus an offset estimate (low-pass of what the model missed) so the MPC has no steady error when the slope gain is off.
- **MPC.** Horizon 30 at 0.05 s. Cost on tracking, effort and change of command; the predicted speed is kept in [0, limit] by a heavy penalty; the command is in [0, limit] m/s (a tracker never reverses the chair) and moves at most 2 m/s per second, both applied to what is sent. Accelerated projected gradient in numpy, warm-started. If it has not converged in its iteration cap, the PID's command is sent (same clips) and a counter goes up.
- **Core rules.** The command never exceeds the core's speed limit; a stop (or limit 0) returns the braking command (0) at once and clears the state; the host also takes the smaller of the tracker's output and its own speed, so a tracker asks for less, never more.
- **Host.** `host_node` has a parameter `tracker:=none|pid|mpc` (launch argument `tracker`, default `none`, so nothing changes unless asked). It feeds the forward speed from `odom` (the wheel encoders with `odom:=wheels`) and the pitch from `motion`. Reverse goes through unchanged. If the last odom is older than `odom_max_age_s` (default 0.5 s, the watchdog), or not a finite number, the tracker is bypassed and the host's own speed is sent, with a warning; the tracker restarts clean when odom comes back.
- **Lab.** `lab_morning/tracker_check.sh` runs the campus drive three times (none, pid, mpc) and prints RMS error, overshoot above the limit, stopping distance, solver time and fallbacks. The campus has no 15 degree ramp (its ramps are 4.8 and 7 degrees), so the lab run uses the 4.8 degree entrance ramp with limit steps.

Synthetic numbers (`tests/test_tracker.py`, lag 0.4 s, the plant feels 20 percent more slope than the MPC assumes, 15 degrees):

| Case | PID | MPC |
|---|---|---|
| Uphill step to 0.6 m/s, integrated absolute error (m) | 0.963 | 0.936 |
| Downhill, ref 1.0, limit 0.8: integrated error (m) | 0.564 | 0.388 |
| Downhill: peak speed above the limit (m/s) | 0.163 | 0.000 |
| Ramp starts at 0.8 m/s: integrated error (m) | 0.264 | 0.135 |
| Ramp starts: deepest dip (m/s) | 0.163 | 0.067 |

The uphill step gain is small (both reach the reference; the limit leaves the PID room too). The MPC's gain is in the downhill and ramp-entry cases, where it uses the pitch ahead of the speed error. These are model-on-model numbers, not Gazebo results. Solve time is about 1.1 ms per step on the laptop with no fallbacks in a 15 degree run.
