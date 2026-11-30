# Detect, Then Steer: An Onboard Flight Director for Progressive Hall-Thruster Degradation on Earth–Mars Transfers

**Abstract.** Solar-electric Mars trips carry a special risk: the engine can lose thrust over weeks instead of failing at once, so a spacecraft that cannot recognize the decline follows a plan built for an engine it no longer has. Can an unlabelled detector plus a small neural-network policy form an onboard flight director cheap enough for flight computers? We simulate a 460-day SPT-140-class transfer, fit a logarithmic wear law to a ten-point wear series ($R^2 = 0.997$), and test three detectors on 50 degraded and 50 healthy streams. A collective Isolation Forest reaches $F_1 = 0.990$ with no false alarms, firing 20.5 h after onset; a z-score reaches 0.959 and fires 6.8 h earlier. Closing the loop over 100 fault cases cuts the median miss from 2.35 to 1.14 million km (51.5%) at 46 kg and lifts capture from 0% to 15%; the reduction holds at 51.5–67.1% across five training runs, though the open-loop baseline moves between 2.35 and 4.84 million km. A 3 × 4 experiment shows the gain over a fixed plan growing with severity, from −0.16 million km at 10% to 3.2 million km at 25%. A ground handover delayed by seven days edges out the onboard loop (0.91 against 1.14 million km), but the ordering reverses in one of five pairs and follows the plan draw more than the controller, so the case for autonomy rests on availability. One decision costs 1.9 μs and 1.9 KB, far inside a 12-hour cycle. Under the full disturbance stack the mean miss is 2.85 ± 1.67 million km with 3% capture, no better than the fixed plan's clean mean of 2.72 million km: the limit is training range, not computer speed.

## 1. Introduction

### 1.1 Background and Context

Mars is four to twenty light-minutes away, so a ground team cannot watch a thruster degrade in real time or intervene inside a round trip; the loop that keeps a solar-electric craft on target must close on board. A Hall thruster delivers a few tenths of a newton for months, and its failure signature is not an alarm but a slow erosion of thrust as the discharge channel wears (Snyder et al., 2019). By the time a fixed threshold trips, the spacecraft may have spent weeks thrusting a trajectory that no longer matches its engine.

### 1.2 Problem Statement and Rationale

The thesis is that a small onboard detector and a small policy, run as one loop, recover most of the trajectory lost to a slow Hall-thruster fault, and that their value is availability rather than victory over light-time. Three claims carry it: windowing, not model capacity, is what makes a progressive fault detectable; closing the loop on that detection turns a multi-million-kilometre miss into a sub-million one at a few percent of propellant; and the controller fits a flight computer with room to spare without reliably beating a ground team that waits a week.

Two literatures approach the problem from opposite ends, and neither tests the join. Telemetry work learns what normal looks like and flags deviations without labels (Hundman et al., 2018; Liu et al., 2008; K. Yang et al., 2022), but scores alarms on precision and recall rather than on the trajectory they save. Guidance work flies low-thrust transfers with reinforcement learning (Miller et al., 2019; Zavoli & Federici, 2021) and adapts to sudden failures (Gaudet et al., 2020b; Casas et al., 2022), but injects faults as abrupt losses and tests the policy without a detector. The spacecraft is either diagnosed without a response or steered without a diagnosis, and only an end-to-end simulation with known fault timing can attribute a change in final miss to the detector, the policy or the plan.

### 1.3 Significance and Purpose

The purpose is to measure what a small, flight-representative detector–policy pair is worth on a slow Hall-thruster fault, and what it costs in propellant and compute; the study joins existing methods rather than proposing new ones. If the pair recovers most of the miss at negligible compute, autonomy becomes an availability argument — no wait for a tracking pass, no single point of ground failure. Four contributions support the thesis: an end-to-end pairing of a 24-hour collective Isolation Forest with a 243-parameter policy, so detection is judged by the trajectory it saves; a comparison against a fixed plan and a seven-day ground strategy with the same detector, generous to the ground case; a 3 × 4 controller × severity experiment; and a result that cuts against onboard control, since the delayed ground handover is about as good (0.91 against 1.14 million km) and the ordering reverses in one of five pairs.

### 1.4 Objectives

One research question with three subparts guides the study: can a small, flight-representative detector–policy pair recover most of the trajectory lost to a slow Hall-thruster fault within a spacecraft's propellant and compute budget? Each subpart names its variables and a fixed criterion. (1) Does a windowed detector catch a progressive fault more reliably than a point-only baseline without false alarms? $F_1$ over 50 degraded and 50 healthy streams, with healthy-half alarms separate, must meet 0.95 with at most one false alarm. (2) Does closing the loop reduce terminal miss versus a fixed plan, and what does a seven-day ground delay cost? Paired median closest approach (million km) at fixed fault, plan and launch state, with propellant (kg) and capture (%), must fall by at least 25% using at most 5% of the 1099 kg load, with onboard at least matching ground. (3) Does the policy fit a 12-hour guidance cycle? Mean and maximum decision time and parameter memory on the host CPU must keep the mean below 1% of the 43,200 s cycle. We expected all to pass.

### 1.5 Scope and Limitations

The scope is one thruster class and one transfer: an SPT-140-class Hall thruster on a 460-day, three-dimensional Earth–Mars transfer, with Mars on a circular inclined orbit and only solar gravity modelled. Three detectors and one 243-parameter policy are tested on simulated data, and timing covers policy inference on a laptop CPU. These choices bound the claims: absolute miss distances belong to this simulator, and the controller ordering is not settled by one training draw, as Section 5.6 sets out.

## 2. Literature Review

### 2.1 Spacecraft Anomaly Detection

The first claim, that windowing rather than model capacity makes a slow fault detectable, follows from how detection studies divide on the unit of evidence. Hundman et al. (2018) take a channel-hour: an LSTM predicts each channel and a nonparametric threshold flags the residual, leaving cross-channel correlation to rules. K. Yang et al. (2022) take a learned representation, extracting features for four related tasks on real satellite data; Liu et al. (2008) take the point, isolating outliers by random splits, cheap in memory but blind across time. Chandola et al. (2009) explain why the distinction is decisive here: progressive wear is a collective anomaly, each hourly reading inside its band while the sequence is diagnostic. The unit governs sensitivity more than the model: a shift below the 1% per-sample noise is invisible point-wise and visible to a 24-hour mean. Ballentine et al. (2026) address scarce training data with a physics-informed generator; we train on healthy data alone, which needs no labels but inherits a simulation-to-flight gap (Section 5.6). The cluster does not rank these choices by consequence: detectors are scored on labels a spacecraft will not have, and none is carried into a guidance loop, so the trajectory cost of a late alarm goes unmeasured.

### 2.2 Reinforcement Learning for Trajectory Optimization

The second claim, that closing the loop turns detection into trajectory, has no direct precedent: guidance studies test policies on faults that need no detector. Miller et al. (2019) fix realistic planet positions and approach NASA's optimizer; Zavoli and Federici (2021) fix targeting accuracy and randomize the disturbances instead. Reward design is the visible seam, and the five studies that address it diverge there: comparative designs (Sullivan & Bosanac, 2020), progress split from propellant (Sullivan et al., 2021), varied horizons (Gaudet et al., 2020a), no shaping (Federici et al., 2023), stability in the rule (H. Yang et al., 2024). Chaudhary et al. (2026) add a learned correction to a multi-burn plan over 100,000 runs. None of these tests a fault. The two that do — Gaudet et al. (2020b) with recurrent memory, Casas et al. (2022) with uncertain dynamics — inject it as an abrupt loss, estimate degradation indirectly, and never report when the estimate becomes reliable; their policies are also flown on a health value they would not have in flight. The cluster therefore fixes the controller but not the alarm time at which control should begin — the variable that decides whether an onboard loop starts before the fault has cost the transfer.

### 2.3 Thruster Degradation Modeling

The fault is the one part of the chain the literature characterizes well, which is what makes a wear-corrected residual possible. Snyder and Hofer (2014) map throttled performance across power settings; Snyder et al. (2018) establish thrust and efficiency from 0.9 to 4.5 kW in vacuum and quantify background-pressure effects; Snyder et al. (2019) supply the life-test shape — about 8% of thrust lost at 4.5 kW in the first 2,000 h, then roughly constant to 10,000 h. The three agree on mechanism, wear lowering thrust and specific impulse together at unchanged flow, and differ only in scope. What they do not provide is a latency: none asks how early the loss becomes observable through 1% noise, and none couples the curve to a trajectory. The wear law says the thruster will degrade; it does not say when the spacecraft can know, which is the question the detector must answer.

### 2.4 Onboard Autonomy and Computational Constraints

The third claim, that the loop fits a flight computer, is the one the literature supports best and tests least end-to-end. Izzo et al. (2019) survey the field; Cheng et al. (2019) show a trained network replacing repeated optimization at real-time speed; Elkins et al. (2020) show large-angle pointing without a high-performance computer; Getzandanner and Martin (2025) learn navigation that characterizes its environment as it goes. The embedded results come closest to hardware: Capra et al. (2023) find continuous actions beat on/off choices, and Capra et al. (2025) run PPO with MPC on a Raspberry Pi 4, about ten times slower than a laptop but still in seconds, while Izzo et al. (2021) prove stability for a trained state-feedback network. Each proves one link — fast, small, stable or flown — and none times detection and control as one pipeline on a fault that develops over days. Compute is therefore not the open question; what the loop is worth is.

**Synthesis.** The clusters leave one seam uncrossed: detection is scored in telemetry units, guidance is trained on faults the policy never has to find, and embedded work proves the arithmetic on nominal or abrupt problems. Latency becomes terminal miss only when an alarm time is the moment a controller starts correcting a slow fault. The experiments below are built to price that moment.

## 3. Methods

### 3.1 Research Design

Simulation gives known fault timing and severity at the cost of realism (Section 5.6). The design pairs a controlled comparison, which changes one controller at a time, with a factorial that crosses every combination (Creswell, 2012; Leedy & Ormrod, 2015). The comparison holds launch state, fault set and plan fixed across 100 fault cases (Table A1); the factorial crosses three controllers with four severities and 25 paired onsets per cell on a fixed 48-hour ramp; a separate 100-run Monte Carlo adds the disturbances in Table B1, following Zavoli and Federici (2021). Subpart 1 is answered by the detector benchmark (Section 4.2), subpart 2 by the comparison and factorial (Sections 4.3–4.4), and subpart 3 by timing (Section 4.6), with the five-seed retraining and crossed check testing whether the ordering survives a change of draw.

### 3.2 Mission Model and Data Description

The spacecraft starts at Earth's position, 1 AU from the Sun, with Earth's velocity plus a 2.0 km/s boost, and must reach Mars' 577,000 km sphere of influence within 460 days. Mars follows a tilted circular orbit at 1.524 AU and 1.85°; its phase is fixed so a 130-day thrust arc meets the orbit near day 290. Only solar gravity acts, stepped in 12-hour chunks with semi-implicit Euler (920 steps).

The thruster is SPT-140-class: $T_0 = 0.289$ N, $I_{sp,0} = 1782$ s, wet mass 2747 kg, dry mass 1648 kg, and full-throttle flow $\dot{m} = T_0/(I_{sp,0} g_0) \approx 1.65 \times 10^{-5}$ kg/s. Aging follows

$$T(h) = T_0\left[1 - \frac{\kappa}{P_0}\ln\left(1 + \frac{h}{\tau}\right)\right] \qquad (1)$$

where $h$ is hours, $P_0$ the wear-series baseline, $\kappa$ the wear size in newtons and $\tau$ the flattening time. The fault factor uses onset $h_o$, severity $S$ and ramp $r$:

$$f(h) = 1 - S \,\mathrm{clip}\left(\frac{h - h_o}{r}, 0, 1\right) \qquad (2)$$

Delivered thrust is $u\,T(h)f(h)$ at throttle $u \in [0,1]$, while flow stays $u\dot{m}$, so a worn thruster spends the same propellant for less push.

The guidance problem is a fixed-length Markov decision process. The policy sees 11 numbers — position and velocity relative to Mars, distance and radial speed from the Sun, propellant fraction, time fraction and a health estimate — and returns a throttle $\mathrm{sigmoid}(o_0)$ and two steering angles $\frac{\pi}{2}\tanh(o_{1,2})$. The reward is

$$J = -\log_{10}\!\left(\frac{\max(d_{\min}, 150{,}000\ \mathrm{km})}{577{,}000\ \mathrm{km}}\right) + 0.3\,\eta\,\mathbb{1}[\text{captured}] \qquad (3)$$

where $d_{\min}$ is closest approach and $\eta$ the propellant fraction; the logarithm makes each factor-of-ten improvement worth the same, and fuel pays only on capture.

Each scenario returns 12-hour states, delivered thrust, propellant mass, and hourly thrust, specific-impulse and temperature channels. The true thrust fraction is kept for scoring but never shown to a detector. Constants are in Appendix B.

### 3.3 Data Collection

The wear series is written for the 4.5 kW point, close to Snyder et al. (2018), and follows the life-test shape at a deliberately smaller loss, ~1.6% over 2,000 h (Snyder et al., 2019); it is tabulated at ten points from 0 to 2000 h (Table B2). Telemetry is hourly for 11,040 h with 1% noise on thrust and specific impulse plus a temperature channel carrying no fault information. The detector benchmark uses 50 degraded and 50 healthy streams with a 240-hour healthy baseline; its faults span onset 40–150 days, severity 10–25% and ramps 24–120 h, drawn with seed 42. The controlled comparison uses 100 faults with onset 30–120 d, severity 10–25% and ramps 24–96 h; the factorial uses 25 onsets per cell at a 48-hour ramp; the Monte Carlo uses 100 dispersed runs (Table B1).

### 3.4 Variables and Measurements

Independent variables are controller (four levels in the comparison, three in the factorial) and severity (four levels). Outcomes are terminal miss (closest approach, M km), capture inside 577,000 km, propellant consumed (kg), detector precision, recall, $F_1$, false alarms and mean delay, and mean and maximum decision time with parameter memory. Within a draw, every strategy shares launch state, faults and plan, so only the controller changes.

### 3.5 Procedure

**Wear-law fit.** We fit Equation 1 by least squares on the ten-point series. For fixed $\tau$ the model is linear in $\kappa$, so we scan $\tau$ on a logarithmic grid from 50 to 50,000 h for the smallest squared error, then repeat for specific impulse. Because the fit returns $\kappa/P_0$, it carries over to the simulator's 289 mN nominal. The fitted curve is the detector's expected thrust over 11,040 h.

**Three detectors.** The point-only Isolation Forest ($w=1$) sends raw thrust, specific-impulse and temperature triples to a 50-tree forest trained on 240 healthy hours at about 1% contamination, and alarms after three flagged hours; it scores each hour independently, with no windowed features. The z-score ($w=24$) forms the wear-corrected residual $e(h) = T_{\text{meas}}(h)/T(h) - 1$, estimates $\sigma_e$ from the first 240 hours, averages over the last 24 hours and tests $z = \bar{e}/(\sigma_e/\sqrt{n}) < -3.5$ for three hours; averaging cuts 1% noise to roughly 0.2%. The collective Isolation Forest ($w=24$) summarizes each hour with 24-hour mean thrust and specific-impulse residuals, the residual change scaled by 100, and normalized temperature; a 50-tree forest at 0.5% contamination trains on hours 24–240, and an alarm needs four flagged hours and a 24-hour residual below $-1.5\%$, which blocks upward spikes. After an alarm, every detector hands over the wear curve so far and the 24-hour measured/expected ratio thereafter, so the health estimate cannot reveal true severity. All three detectors are scored on telemetry generated at full throttle; in flight the residual would have to be normalized by commanded thrust, which this study does not test.

**Guidance policy and training.** The policy is 11 → 16 tanh → 3, with 243 parameters. We train by evolution strategies: 64 antithetic pairs per generation (128 candidates on the same scenarios), ranks centred to −0.5…0.5, and

$$\nabla_\theta J \approx \frac{1}{2Ps}\sum_{p=1}^{P}\left(u_p^{+} - u_p^{-}\right)\epsilon_p \qquad (4)$$

where $u^{\pm}$ are rank scores, $s$ the step size and $\epsilon_p$ a random direction. Each parameter step is capped at $\pm 0.05$, borrowed from PPO (Schulman et al., 2017); ranking follows Schulman et al. (2016) and Mnih et al. (2016). Stage 1 trains 400 generations on a healthy thruster; Stage 2 fine-tunes 200 generations on faults removing 10–25% of thrust, onset days 30–150, ramps 24–72 h, with the policy taking control at onset and receiving the true health value. Both stages finish under two minutes on a laptop CPU.

**Closing the loop.** The nominal policy's commands on a healthy thruster become a 920-step open-loop plan. Four strategies are compared on identical faults: pre-planned (follow the plan, ignore the fault); ground-in-the-loop (wait 168 h for tracking and uplink, then hand control to the same policy with the detector estimate); onboard z-score; and onboard collective IF. The ground case is deliberately favoured: it receives the onboard alarm time and health estimate, so its only penalty is the wait.

### 3.6 Data Analysis

Miss is right-skewed, so we report medians and paired differences; intervals are percentile bootstrap from 10,000 resamples, and the headline contrast uses a paired Wilcoxon test with rank-biserial correlation. Retraining treats the seed as the unit: five seed medians give a mean, standard deviation and one-sample $t$ test, with a one-sided sign test on the ordering. The crossed check decomposes variance into policy draw, plan draw and interaction.

### 3.7 Ethical Considerations

Only simulated data are used; no human or animal participants were involved and no personal data were processed, so review was not required. The specific risk is provenance: the wear series is synthetic, and its fitted parameters could be mistaken for a life-test result, so we label it as simulated wherever it appears.

## 4. Results

### 4.1 Thruster Degradation Model Validation

The logarithmic model reproduces the synthetic series almost exactly: $P_0 = 279.85$ mN, $\kappa = 4.46$ mN, $\tau = 1234$ h, $R^2 = 0.9966$; specific impulse fits more tightly ($R^2 = 0.9996$, $\tau = 4142$ h; Figure 1). Extrapolated to 11,040 h, about 96% of nominal thrust remains — a decline too small for a fixed threshold, yet enough to accumulate a multi-million-kilometre miss.

![Thruster degradation fit](../artifacts/figures/thruster_degradation_fit.png)

*Figure 1. Ten-point synthetic thrust series, the fitted logarithmic law extrapolated across 460 days, and the sum-of-squares landscape in $\tau$ with its minimum near 1234 h.*

### 4.2 Anomaly Detection Performance

The point-only forest catches 19 of 50 faults (recall 0.38; Table 1). The z-score reaches $F_1$ 0.959 with one false alarm; the collective forest reaches 0.990 with none (Figure 2).

**Table 1. Detector benchmark on 50 degraded and 50 healthy telemetry streams (240-hour healthy baseline).**

| Detector | Precision | Recall | $F_1$ | False alarms | Mean delay (h) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Point-only IF ($w=1$) | 0.950 | 0.380 | 0.543 | 1/50 | 8.8 |
| Physics-informed z-score ($w=24$) | 0.979 | 0.940 | 0.959 | 1/50 | 13.7 |
| Collective IF ($w=24$) | 1.000 | 0.980 | 0.990 | 0/50 | 20.5 |

Its 8.8 h delay is measured over the 19 faults caught, and cannot be read as speed.

![Detector response](../artifacts/figures/anomaly_detection_analysis.png)

*Figure 2. Noisy telemetry with an 18% decay from hour 1000, the onboard health estimate after the alarm, both alarm times, and the 24-hour rolling z-score against the $-3.5$ threshold.*

### 4.3 Closed-Loop Guidance Performance

Table 2 gives the controlled comparison. The plan misses by a median 2.35 million km; every closed-loop strategy halves that — 0.91 (61.1%) for ground, 1.13 (51.8%) for the z-score and 1.14 (51.5%) for the forest — and capture rises from 0% to 32% on the ground and 15% onboard. Onboard adaptation costs 46 kg, 4.2% of the 1099 kg load; ground spends 6 kg more than planned. Ground leads in this draw: the median paired difference is 174,000 km on a 1.14 million km miss (Wilcoxon $p = 2.2 \times 10^{-14}$).

**Table 2. Controlled comparison across 100 dispersed degradation scenarios.**

| Strategy | Capture (%) | Median miss (M km) | Mean miss (M km) | Propellant (kg) |
| :--- | ---: | ---: | ---: | ---: |
| Pre-planned | 0 | 2.353 | 2.723 ± 1.293 | 521.7 |
| Ground-in-the-loop (7-day) | 32 | 0.915 | 1.096 ± 0.654 | 527.3 |
| Onboard z-score | 15 | 1.134 | 1.256 ± 0.684 | 570.0 |
| Onboard collective IF | 15 | 1.141 | 1.265 ± 0.683 | 568.0 |

**Training variance.** Four further seeds (Table C1) keep both controllers ahead of their own plan (onboard 52.9–67.1%, ground 57.1–73.3%), with capture 0–23% onboard and 0–32% ground, while the open-loop median moves from 2.35 to 4.84 million km, a spread larger than either controller difference. The paired difference ranges −76,000 to +192,000 km and reverses once, with $p = 3.3 \times 10^{-5}$ the other way.

**Why the ordering is unresolved.** The seed is the unit: five seeds give ground a 126,000 ± 114,000 km paired edge ($t(4) = 2.5$, $p = 0.07$), ahead in four of five (sign test $p = 0.19$). The crossed 5 × 5 check attributes 56% of the difference's variance to the plan draw and 31% to the policy, with ground ahead in 18 of 25 cells and the ordering reversed for four of five policies on one plan; four crossed cells finish worse than the plan, by up to 93%.

### 4.4 Severity Factorial

The factorial separates severity (Table 3; Figure 3). The gain over the plan grows from −0.16 million km at 10%, where the policy is slightly worse, to 0.82 at 15%, 1.96 at 20% and 3.21 at 25%. Ground beats onboard at 10–20%; only at 25% does onboard edge ahead (0.638 against 0.675). These orderings come from one draw and were not repeated across seeds.

**Table 3. Two-way factorial: median terminal miss (million km) by controller and degradation severity, 25 paired onset times per cell.**

| Degradation | Pre-planned | Ground (7 d) | Onboard IF | Saving vs. pre-planned |
| :--- | ---: | ---: | ---: | ---: |
| 10% | 1.572 | 1.587 | 1.736 | −0.16 |
| 15% | 2.145 | 1.063 | 1.321 | 0.82 |
| 20% | 2.918 | 0.685 | 0.957 | 1.96 |
| 25% | 3.844 | 0.675 | 0.638 | 3.21 |

![Gap experiment](../artifacts/figures/gap_experiment_comparison.png)

*Figure 3. Terminal miss across 100 scenarios for the four strategies, with the capture radius marked, and the controller × severity interaction.*

### 4.5 Monte Carlo Robustness Analysis

![Monte Carlo dispersion](../artifacts/figures/monte_carlo_dispersion.png)

*Figure 4. Heliocentric trajectory dispersion and terminal miss distribution across 100 dispersed runs with the full disturbance stack.*

The full disturbance stack changes the picture: median miss 2.49 million km, mean 2.85 ± 1.67 million km, 68.3rd and 99.7th percentiles 3.17 and 9.18 million km, capture 3%, propellant 559 ± 36 kg (Figure 4). The clean-dynamics advantage does not survive; the mean is no better than the fixed plan's clean mean of 2.72 million km. The 15% capture belongs to the comparison without the disturbance stack; 3% is what a dispersed mission would see. Trained without these disturbances, the policy does not generalize for free.

### 4.6 Computational Cost

One decision takes a mean 1.94 μs and a maximum 21.7 μs, with 1.9 KB of double-precision parameters; against 43,200 s the mean uses $4.5 \times 10^{-11}$ of the budget, and a 1000× slower processor still finishes in about 2 ms. This covers the policy only, on a laptop CPU, not forest inference or flight hardware.

## 5. Discussion

### 5.1 Interpretation of Findings

The answer is a qualified yes: the pair fits the computer budget, detects without false alarms and halves the miss while lifting capture to 15%, but it does not clearly beat a seven-day ground handover (0.91 against 1.14 million km; ground wins four of five pairs, one reverses). That comparison is weaker than one number suggests, since each retraining records its own plan and the open-loop median moved from 2.35 to 4.84 million km across draws.

The result is unsurprising once the delays are laid out: the detector needs 14–21 h and the ramp takes one to four days, so seven days of ground turnaround is small against 460 days. Radio delay is not the main delay in a slow fault; what remains is availability — no tracking pass, no single ground failure, faster response.

### 5.2 Connection to Objectives

The criteria of Section 1.4 are met unevenly, and the pattern is the argument. Subpart 1 passes on both windowed detectors ($F_1$ 0.990 and 0.959, at most one false alarm in 50 healthy streams) and fails on the point-only forest (0.543, recall 0.38); windowing, not the model, produces the gain. Subpart 2 passes on its first clause — 51.5% headline reduction, 51.5–67.1% across seeds, 46 kg against a 5% ceiling — and fails on its second, since onboard does not reliably beat ground: ground leads the headline run and four of five pairs, the seed-level edge has $p = 0.07$, and the crossed check puts more variance on the plan than on the controller. Subpart 3 passes by a wide margin (1.94 μs mean, $4.5 \times 10^{-11}$ of the cycle). The expectation that control would reduce miss was borne out; that it would beat the ground was not.

### 5.3 Comparison with Prior Work

This work differs from its sources in scale, not method. Detection papers report telemetry quality, not trajectory value, so the comparison that matters is internal: windowing moves $F_1$ from 0.543 to 0.990. Guidance papers test nominal dynamics or sudden failures, not a multi-day ramp with a detector-supplied alarm time.

### 5.4 Comparison of Anomaly Detection Methods

Between the windowed detectors the trade is small: the z-score is simpler, needs no training and fires 6.8 h earlier, while the forest misses one fault instead of three and raises no false alarm, at the price of the stricter window and persistence settings that buy the zero.

### 5.5 Implications for Flight Hardware

The compute claim is a calculation, not a hardware measurement; Capra et al. (2025) saw about a tenfold penalty on a Raspberry Pi 4 and still finished in seconds. Compute is not the binding constraint; training range and recovery propellant are.

### 5.6 Limitations

Five limitations bound the claims: solar gravity alone, with Mars on a circular inclined orbit rather than a real ephemeris (Astropy Collaboration, 2022); a synthetic ten-point wear series; an evolution-strategy policy rather than PPO; synthetic telemetry with bell-shaped noise; and host-CPU timing of the policy alone. These are threats to internal validity (simplified dynamics), external validity (one thruster, one transfer), construct validity (miss as a proxy for mission value) and statistical conclusion validity (100 runs, 25 per cell, five seeds).

### 5.7 Future Research Directions

Five extensions follow: shorten the ramp from days to hours to find where onboard speed matters; train with the full disturbance stack; replace evolution strategies with PPO validated against Stable-Baselines3 (Raffin et al., 2021) in a Gymnasium environment (Towers et al., 2024); time the whole pipeline in fixed point on a flight processor; and add a final-phase mode trained for the last 60 days.

### 5.8 Recommendations

For mission designers, onboard control is an availability capability, not a way to beat light-time. Judge detectors by the trajectory they save: report precision, recall, false alarms and a delay-versus-recall curve at a stated false-alarm rate. Budget recovery propellant explicitly — 46 kg, 4.2% of the load — and note that at 10% severity the policy is worse than doing nothing. Train and test under the same disturbance stack, reporting clean and dispersed results side by side. Before any flight claim, time feature extraction, forest inference and fixed-point arithmetic on the target processor.

## 6. Conclusion

Progressive thruster degradation is a collective anomaly: invisible in any single reading, unmistakable across a window, expensive if ignored for a whole transfer. That diagnosis frames the thesis, and its three claims hold unequally. Detection holds: a 24-hour collective Isolation Forest reaches $F_1 = 0.990$ with no false alarms, and a z-score trades three missed faults and one false alarm for an alarm 6.8 h earlier. Control holds for the reduction: either health estimate, given to a 243-parameter policy, halves the miss (51.5% headline, 51.5–67.1% across seeds) and lifts capture from 0% to 15% at 46 kg, 4.2% of the load. Compute holds with orders of magnitude to spare.

The comparative claim does not hold: a seven-day ground handover is about as good (0.91 against 1.14 million km), the ordering reverses in one of five pairs, and the crossed check puts more variance on the plan draw than on the controller, so the case for autonomy rests on availability and fast faults. What survives retraining is the reduction, not the ranking. Shortening the ramp until the ground wait becomes decisive is the experiment that would make the availability argument a measurement rather than an expectation.

## 7. References

Astropy Collaboration. (2022). The Astropy Project: Sustaining and growing a community-oriented open-source project and the latest major release (v5.0) of the core package. *The Astrophysical Journal, 935*(2), Article 167. https://doi.org/10.3847/1538-4357/ac7c74

Ballentine, A. E., Bapat, N. U., & Cowlagi, R. V. (2026). Mitigating data scarcity in spaceflight applications for offline reinforcement learning using physics-informed deep generative models. *arXiv preprint*, arXiv:2604.02438. https://doi.org/10.48550/arXiv.2604.02438

Capra, L., Brandonisio, A., & Lavagna, M. (2023). Network architecture and action space analysis for deep reinforcement learning towards spacecraft autonomous guidance. *Advances in Space Research, 71*(9), 3787–3802. https://doi.org/10.1016/j.asr.2022.11.048

Capra, L., Brandonisio, A., & Lavagna, M. R. (2025). Reinforced model predictive guidance and control for spacecraft proximity operations. *Aerospace, 12*(9), Article 837. https://doi.org/10.3390/aerospace12090837

Casas, C. M., Carro, B., & Sánchez-Esguevillas, A. (2022). Low-thrust orbital transfer using dynamics-agnostic reinforcement learning. *arXiv preprint*, arXiv:2211.08272. https://doi.org/10.48550/arXiv.2211.08272

Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey. *ACM Computing Surveys, 41*(3), Article 15, 1–58. https://doi.org/10.1145/1541880.1541882

Chaudhary, Y., Armellin, R., Holt, H., & Sagliano, M. (2026). Distribution-agnostic robust trajectory optimization via chance-constrained reinforcement learning. *Aerospace Science and Technology, 179*, Article 113521. https://doi.org/10.1016/j.ast.2026.113521

Cheng, L., Wang, Z., Jiang, F., & Zhou, C. (2019). Real-time optimal control for spacecraft orbit transfer via multiscale deep neural networks. *IEEE Transactions on Aerospace and Electronic Systems, 55*(5), 2436–2450. https://doi.org/10.1109/TAES.2018.2889571

Creswell, J. W. (2012). *Educational research: Planning, conducting, and evaluating quantitative and qualitative research* (4th ed.). Pearson.

Elkins, J. G., Sood, R., & Rumpf, C. (2020). Autonomous spacecraft attitude control using deep reinforcement learning. In *71st International Astronautical Congress* (IAC-20-C1.9.8).

Federici, L., Scorsoglio, A., Zavoli, A., & Furfaro, R. (2023). Autonomous guidance between quasiperiodic orbits in cislunar space via deep reinforcement learning. *Journal of Spacecraft and Rockets, 60*(6), 1954–1965. https://doi.org/10.2514/1.A35747

Gaudet, B., Linares, R., & Furfaro, R. (2020a). Deep reinforcement learning for six degree-of-freedom planetary landing. *Advances in Space Research, 65*(7), 1723–1741. https://doi.org/10.1016/j.asr.2019.12.030

Gaudet, B., Linares, R., & Furfaro, R. (2020b). Adaptive guidance and integrated navigation with reinforcement meta-learning. *Acta Astronautica, 169*, 180–190. https://doi.org/10.1016/j.actaastro.2020.01.007

Getzandanner, K. M., & Martin, J. R. (2025). Reinforcement learning for spacecraft navigation and environment characterization in the planar-restricted two-body problem. In *2025 AAS/AIAA Spaceflight Mechanics Meeting* (AAS 25-285). https://ntrs.nasa.gov/citations/20250000634

Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018). Detecting spacecraft anomalies using LSTMs and nonparametric dynamic thresholding. In *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 387–395). https://doi.org/10.1145/3219819.3219845

Izzo, D., Märtens, M., & Pan, B. (2019). A survey on artificial intelligence trends in spacecraft guidance dynamics and control. *Astrodynamics, 3*(4), 287–299. https://doi.org/10.1007/s42064-018-0053-6

Izzo, D., Tailor, D., & Vasileiou, T. (2021). On the stability analysis of deep neural network representations of an optimal state feedback. *IEEE Transactions on Aerospace and Electronic Systems, 57*(1), 145–154. https://doi.org/10.1109/TAES.2020.3010670

Leedy, P. D., & Ormrod, J. E. (2015). *Practical research: Planning and design* (11th ed., global ed.). Pearson.

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 413–422). https://doi.org/10.1109/ICDM.2008.17

Miller, D., Englander, J. A., & Linares, R. (2019). Interplanetary low-thrust design using Proximal Policy Optimization. In *2019 AAS/AIAA Astrodynamics Specialist Conference* (AAS 19-779).

Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K. (2016). Asynchronous methods for deep reinforcement learning. In *Proceedings of the 33rd International Conference on Machine Learning* (Vol. 48, pp. 1928–1937). arXiv:1602.01783.

Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research, 22*(268), 1–8.

Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. In *International Conference on Learning Representations* (ICLR 2016).

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv preprint*, arXiv:1707.06347. https://doi.org/10.48550/arXiv.1707.06347

Snyder, J. S., & Hofer, R. R. (2014). Throttled performance of the SPT-140 Hall thruster. In *50th AIAA/ASME/SAE/ASEE Joint Propulsion Conference* (AIAA 2014-3816). https://doi.org/10.2514/6.2014-3816

Snyder, J. S., Lenguito, G., Frieman, J. D., Haag, T. W., & Mackey, J. A. (2018). The effects of background pressure on SPT-140 thruster performance at multiple power levels. In *2018 Joint Propulsion Conference* (AIAA 2018-4421). https://doi.org/10.2514/6.2018-4421

Snyder, J. S., Goebel, D. M., Chaplin, V., Lopez Ortega, A., Mikellides, I. G., Aghazadeh, F., Johnson, I., Kerl, T., & Lenguito, G. (2019). Electric propulsion for the Psyche mission. In *36th International Electric Propulsion Conference* (IEPC-2019-244). https://electricrocket.org/2019/244.pdf

Sullivan, C. J., & Bosanac, N. (2020). Using reinforcement learning to design a low-thrust approach into a periodic orbit in a multi-body system. In *AIAA SciTech 2020 Forum* (AIAA 2020-1914). https://doi.org/10.2514/6.2020-1914

Sullivan, C. J., Bosanac, N., Anderson, R. L., Mashiku, A. K., & Stuart, J. R. (2021). Exploring transfers between Earth–Moon halo orbits via multi-objective reinforcement learning. In *2021 IEEE Aerospace Conference* (pp. 1–13). https://doi.org/10.1109/AERO50100.2021.9438267

Towers, M., Kwiatkowski, A., Terry, J. K., Balis, J. U., Cola, G., Deleu, T., Goulão, M., Kallinteris, A., KG, A., Krimmel, M., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J. J., Shen, A. T., & Younis, O. G. (2024). Gymnasium: A standard interface for reinforcement learning environments. *arXiv preprint*, arXiv:2407.17032. https://doi.org/10.48550/arXiv.2407.17032

Yang, H., Hu, J., Li, S., & Bai, X. (2024). Reinforcement-learning-based robust guidance for asteroid approaching. *Journal of Guidance, Control, and Dynamics, 47*(10), 2058–2072. https://doi.org/10.2514/1.G008085

Yang, K., Wang, Y., Han, X., Cheng, Y., Guo, L., & Gong, J. (2022). Unsupervised anomaly detection for time series data of spacecraft using multi-task learning. *Applied Sciences, 12*(13), Article 6296. https://doi.org/10.3390/app12136296

Zavoli, A., & Federici, L. (2021). Reinforcement learning for robust trajectory design of interplanetary missions. *Journal of Guidance, Control, and Dynamics, 44*(8), 1440–1453. https://doi.org/10.2514/1.G005794

## Appendix A. Experimental Configuration and Training Hyperparameters

**Table A1. Experimental configuration.**

| Component | Setting |
| :--- | :--- |
| Integrator / step | Semi-implicit Euler, 12 h (920 steps) |
| Mission duration | 460 days (11,040 h) |
| Policy architecture | 11 → 16 tanh → 3, 243 parameters |
| Action bounds | throttle (0, 1); $\alpha,\beta \in (-\pi/2, \pi/2)$ |
| Training | ES, 64 antithetic pairs, $s$ = 0.035/0.03, lr = 0.025/0.02, clip = 0.05 |
| Generations | 400 nominal + 200 adaptive |
| Training seeds | 42–46 (headline run 42); validation seed 999 |
| Detector baseline window | 240 healthy hours |
| IF ensemble | 50 trees, contamination 0.005, persist 4 h |
| Z-score threshold | $z < -3.5$, persist 3 h |
| Controlled ensemble | $N=100$; onset 30–120 d; severity 10–25%; ramp 24–96 h |
| Factorial | 3 controllers × 4 severities × 25 onsets; ramp fixed at 48 h |
| Monte Carlo | $N=100$, full disturbance stack (Zavoli & Federici, 2021 classes) |
| Timing | 10,000 calls after 100 warm-ups; float64 NumPy, host CPU |

## Appendix B. Astrodynamic and Hardware Simulation Constants

**Table B1. Simulation constants used in every experiment.**

| Quantity | Value |
| :--- | :--- |
| Solar gravitational parameter $\mu_\odot$ | $1.32712440018 \times 10^{11}$ km³/s² |
| Astronomical unit | $1.495978707 \times 10^8$ km |
| Standard gravity $g_0$ | 9.80665 m/s² |
| Earth orbit | Circular, 1 AU, in the ecliptic; launch $\Delta v_\infty$ = 2.0 km/s along the velocity |
| Mars orbit | Circular, 1.523679 AU, period 686.98 d |
| Mars inclination / ascending node | 1.85° / 49.6° |
| Mars initial orbital angle | 1.4° |
| Capture radius (sphere of influence) | 577,000 km |
| Integration step | 12 h (920 steps over 460 d) |
| SPT-140 nominal thrust $T_0$ | 0.289 N |
| SPT-140 nominal specific impulse | 1782 s |
| Nominal propellant flow $\dot{m}$ | $1.65 \times 10^{-5}$ kg/s at full throttle |
| Wet / dry mass | 2747 kg / 1648 kg |
| Propellant load | 1099 kg |
| Telemetry noise (thrust, specific impulse) | 1% (1σ) per sample |
| Solar-array temperature (nuisance channel) | 45 ± 0.5 °C |
| Monte Carlo: launch position (1σ) | 250 km |
| Monte Carlo: launch velocity (1σ) | 0.005 km/s |
| Monte Carlo: thrust magnitude (1σ) | 2.5% |
| Monte Carlo: pointing wobble (1σ) | 0.5° |
| Monte Carlo: safing events | 0.005 per hour, outage 2–24 h |
| Monte Carlo: navigation position (1σ) | 50 km |
| Monte Carlo: navigation velocity (1σ) | 0.002 km/s |

**Table B2. Ten-point synthetic wear series at the 4.5 kW operating point.**

| $h$ (h) | Thrust (mN) | $I_{sp}$ (s) |
| ---: | ---: | ---: |
| 0 | 280.0 | 1782.0 |
| 100 | 279.4 | 1781.0 |
| 200 | 279.1 | 1780.3 |
| 300 | 278.8 | 1779.6 |
| 500 | 278.3 | 1778.3 |
| 700 | 277.9 | 1777.0 |
| 900 | 277.5 | 1775.8 |
| 1000 | 277.2 | 1775.0 |
| 1500 | 276.3 | 1772.1 |
| 2000 | 275.5 | 1769.5 |

## Appendix C. Reproducibility and Statistical Details

**Wear-series provenance.** The series in `mission/thruster.py` is simulated, not measured. The 4.5 kW source point (280 mN, 1782 s) is close to the SPT-140 measurements of Snyder et al. (2018), who report 279.3 mN and 1794 s; the simulator scales it to 289 mN. The shape follows the SPT-140 life test: ~8% loss over the first 2,000 h, then constant (Snyder et al., 2019); the synthetic series loses ~1.6%. Fitted parameters are illustrative, not a life-test fit.

**Wear-fit residuals.** The thrust fit used ten points and two free parameters after the $\tau$ grid search, leaving eight residual degrees of freedom; the residual sum of squares of 0.061 mN² corresponds to a root-mean-square error of 0.087 mN, well below the 0.1 mN resolution of the series. The specific-impulse fit gives an RMSE of 0.090 s. Because $\tau$ was selected on the same data used to fit $\kappa$, the reported $R^2$ values are optimistically biased; a held-out wear series would be the appropriate test, which the synthetic series cannot provide.

**Detection bookkeeping.** True positives are degraded runs in which an alarm fires at or after onset; false positives are healthy runs in which any alarm fires. Mean delay is computed only over detected degraded runs and excludes the warm-up window. The point-only forest's reported delay is therefore conditional on recall. The Isolation Forest's contamination parameter sets the expected fraction of baseline samples flagged, which is why the baseline window must be healthy by construction; a baseline containing an early fault would raise the threshold and delay detection.

**Mission-design sensitivity.** The Mars initial phase was tuned once so that a 130-day thrust arc reaches 1.524 AU near day 290, which fixes the encounter geometry for every run. All strategies share that phase, so comparisons are unaffected, but the absolute miss distances would change under a different launch opportunity. The 577,000 km capture radius is Mars' sphere of influence rather than an orbit-insertion tolerance; capture therefore implies an encounter, not a bound orbit.

**Compute caveat.** The 1.94 μs figure is the mean of 10,000 single-sample calls in float64 NumPy on a laptop CPU, after 100 warm-up calls. It excludes feature extraction and forest inference. Scaling to a representative flight processor at 100–1000× slower still leaves milliseconds against a 43,200 s cycle, which is the basis for the paper's claim; no flight hardware was used.

**Statistical analysis.** Miss distances are right-skewed, so we report medians and paired differences. Confidence intervals are percentile bootstrap intervals from 10,000 resamples of the 100 paired scenarios. The forest's median reduction from the fixed plan is 1.27 million km (95% CI 1.11–1.60); the ground strategy's is 1.47 million km (1.21–1.70). The onboard-minus-ground median paired difference is 173,951 km (95% CI 121,314–228,226 km), with a rank-biserial correlation of 0.88 and a Wilcoxon signed-rank $p = 2.2 \times 10^{-14}$. Median miss is 2.35 million km (95% CI 2.15–2.57) for the fixed plan, 0.91 (0.78–1.08) for ground, 1.13 (1.04–1.32) for the z-score, and 1.14 (1.05–1.34) for the forest. These intervals describe the simulated ensemble, not all possible faults. Because the 1.27 million km figure is a median of paired differences, it differs slightly from subtracting the two medians (1.21 million km, the 51.5% reported in the text). Retraining the policy from four further seeds moves the onboard-minus-ground median paired difference between −75,721 and +191,704 km and reverses its sign once (that seed gives $p = 3.3 \times 10^{-5}$ in the opposite direction); pooling over the five training runs gives 131,553 km, with ground ahead in 71.2% of 500 scenario-seed pairs (sign test $p = 9.3 \times 10^{-22}$). That pooled test treats 500 correlated pairs as independent. Taking the seed as the unit, the five median paired differences average 125,800 km with a standard deviation of 114,000 km ($t(4) = 2.5$, $p = 0.07$), and ground leads in four of five pairs (one-sided sign test $p = 0.19$); Table C1 lists the five matched runs. A crossed check flies each of the five policies against each of the five recorded plans on the same 100 scenarios, 25 cells in `artifacts/training_draw_sensitivity.csv`, produced by `experiments/07_training_draw_sensitivity.py`. It attributes 52% (ground) and 64% (onboard) of the variance in closed-loop median miss to the policy draw, 16% and 8% to the plan draw, and 32% and 28% to their interaction and residual scatter; for the onboard-minus-ground difference the shares are 56% plan, 31% policy, and 13% interaction, with ground ahead in 18 of 25 cells.

**Table C1. Matched training draws: median terminal miss (million km), capture, and reduction from each run's own pre-planned baseline.**

| Seed | Pre-planned | Ground (7 d) | Onboard IF | Ground capture (%) | Onboard capture (%) | Onboard reduction (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 2.353 | 0.915 | 1.141 | 32 | 15 | 51.5 |
| 43 | 3.873 | 1.534 | 1.554 | 13 | 15 | 59.9 |
| 44 | 2.559 | 0.899 | 1.201 | 32 | 23 | 53.1 |
| 45 | 3.420 | 0.912 | 1.124 | 27 | 11 | 67.1 |
| 46 | 4.839 | 2.074 | 2.279 | 0 | 0 | 52.9 |

Seed 42 is the headline run of Table 2. The scenarios, detectors, and fault onsets are identical across rows; only the training seed changes. Medians in Table C1 are marginal; the mean edge and sign test above use per-seed paired differences.

**Modeling assumptions.** The simulator includes only solar gravity and a circular, inclined Mars orbit; it omits planetary perturbations, attitude dynamics, and finite-thrust slew limits. These assumptions define the scope of the conclusion rather than claiming flight fidelity.

**Data availability and conflicts of interest.** The simulator, experiment scripts, and result files are available from the author; the trained policy is `artifacts/trained_pilot.npy`. All figures were generated from the author's simulation code. No external funding was received and no conflicts of interest are reported.

## Appendix D. Plain-Language Glossary

- **Hall thruster:** an electric engine that ionizes a gas and uses electric and magnetic fields to push the ions out, giving low thrust at high fuel efficiency.
- **Specific impulse:** a measure of fuel efficiency, quoted in seconds; higher means more thrust from the same propellant flow.
- **Ephemeris:** a high-precision table or model of a planet's position over time.
- **Telemetry:** measurements sent back from the spacecraft.
- **Markov decision process (MDP):** a fixed-length decision problem in which an agent sees a state, takes an action, and receives a reward.
- **Policy:** the agent's rule for choosing an action from a state; here, a small neural network.
- **Reward:** a score that tells the agent how well an action worked.
- **Reinforcement learning:** trial-and-error learning in which an agent improves by receiving rewards.
- **PPO (Proximal Policy Optimization):** a popular reinforcement-learning algorithm that limits how far the policy changes in one update.
- **Evolution strategies:** a training method that makes random changes to parameters, tests them, and keeps changes that improve the score; it needs no derivatives.
- **Isolation Forest:** a detector made of random decision trees; unusual points get separated after fewer splits.
- **Unsupervised learning:** finding patterns without labeled examples.
- **LSTM:** a neural network that remembers earlier readings through a hidden state.
- **Collective anomaly:** an anomaly visible only across a sequence of readings, not in any single reading.
- **Precision, recall, F1:** precision is the fraction of alarms that are real faults; recall is the fraction of faults caught; F1 combines them into one score, with 1 perfect.
- **z-score:** how many standard deviations a measurement lies from its expected value.
- **Residual:** the difference between a measured value and its expected value.
- **Contamination (Isolation Forest):** the expected fraction of baseline readings the model treats as unusual.
- **Monte Carlo:** a study that repeats a simulation many times with random inputs to see the range of outcomes.
- **Open-loop / closed-loop:** open-loop follows a fixed plan without feedback; closed-loop reacts to new measurements.
- **Control authority:** the remaining ability to change the spacecraft's path, set by thrust and propellant.
- **Terminal miss:** the spacecraft's distance from Mars at the end of the mission.
- **Capture radius:** the distance from Mars within which the spacecraft counts as captured.
- **Wet / dry mass:** mass with propellant and mass without it.
- **Model-predictive control (MPC):** a controller that predicts ahead and solves a small optimization at each step.
- **State feedback:** a controller that chooses actions from the current state.
- **Least squares:** a standard fit that minimizes the sum of squared errors.
- **R²:** the fraction of variation in the data explained by a fit; 1 is perfect.
- **Percentile:** the value below which a given percentage of the data falls; the 68th percentile is above 68% of the runs.
- **Standard deviation (σ):** a measure of how spread out a set of values is.
- **Wilcoxon test:** a statistical test for paired measurements that does not assume a bell curve.
- **Sigmoid / tanh:** functions that squash numbers into (0, 1) and (-1, 1), respectively.
- **Stable-Baselines3:** a widely used library of tested reinforcement-learning implementations.
- **Gymnasium:** a standard interface for reinforcement-learning environments.
- **NumPy:** a standard Python library for numerical arrays.
- **Indicator function:** a symbol that equals 1 when its condition is true and 0 otherwise.
- **Semi-implicit Euler:** a simple numerical method that updates velocity first, then position.
- **Internal validity:** whether the design supports the claimed cause-and-effect relationship.
- **External validity:** whether the results generalize beyond the studied cases.
- **Construct validity:** whether the measurement captures the idea it is meant to represent.
- **Statistical conclusion validity:** whether the sample and tests are strong enough to support the statistical claim.
- **Bootstrap confidence interval:** a range built by resampling the observed data many times; it estimates uncertainty without assuming a bell curve.
- **Fixed point:** a number format with a fixed number of fractional bits, often used on flight processors.
