PW1 - Lab A: Reproducible Foundations

What I built:
- Set up a conda environment for the lab, then wrote tests for the given decay simulation and a script comparing the speed of its loop-based and NumPy-based versions.

Speed comparison (loop vs NumPy):
- Loop  (pure Python): 1.6288 s
- NumPy (vectorised):  0.0002 s
- NumPy is 7379.6x faster

Tests: yes, all passing 

Conclusion:
- I learned how to set up a reproducible environment and track my work with Git. The NumPy version was significantly faster than the pure Python loop. I ran into some Git issues initially but successfully reset and pushed everything to GitHub.

PW1 - Lab B

- The observed decay counts decrease over time, consistent with exponential decay.
- Comparing to the analytical law N0·e^(-λt) with λ = 0.3, the two curves [matched closely / diverged somewhat] - fill in based on what you actually saw in figure.png.
- The Snakemake pipeline runs plot_STUDENT.py to regenerate figure.png from decay_observed.csv, and only reruns when the input data or script changes.
PW2 --- Lab A

- Mean acceleration measured: **X.XX m/s²** (close to −9.81, so the object is in free fall). Std: **Y.YY m/s²**.
- Why acceleration is noisy: each derivative divides small differences between noisy neighbouring points by a small Δt, so the noise gets amplified, and applying it twice amplifies it twice.
- Integrating back: the recovered position matched the original within **Z.ZZ m**, because integration sums values and the random noise largely cancels out.
Bonus — 2D trajectory
Computed vx and vy with np.gradient on x and y separately, then speed = √(vx² + vy²). Mean speed: **S.SS m/s**. The speed curve is slightly noisy because differentiation amplifies tracking noise.

![trajectory](PW2/Lab%20A/trajectory.png)

PW2 --- Lab B

Part 2 — Comparing methods
- On f(x) = (x−3)²+1, all three methods reached x = 3: on a convex problem they agree.
- On g(x) = x⁴−3x²+x+5 from x0 = 0: gradient descent and SLSQP found the global minimum x ≈ −1.30, but Newton landed on x ≈ 0.17 where g'' < 0, which is a **maximum**, not a minimum. Newton only solves g'(x) = 0, so it finds any stationary point.
- From x0 = 2: gradient descent and Newton found the local minimum x ≈ 1.13, while SLSQP reached x ≈ −1.30.
- Lesson: on complicated landscapes, the starting point and the algorithm change the answer.

Part 3 — Reaction rate
Fitted rate constant k = **X.XXX** (expected ≈ 0.25). ![kinetics](PW2/Lab%20B/kinetics.png)

Part 4 — Equilibrium
Newton and SLSQP agree: x = 0.667, so H₂ = I₂ = 0.333 mol and HI = 1.333 mol. ![equilibrium](PW2/Lab%20B/equilibrium.png)

Part 5 — Titration
Equivalence point at **V ≈ XX mL**, where the pH slope peaks. ![titration](PW2/Lab%20B/titration.png)

PW3 - Data, Distributions, Testing, Causation

Data source: Heart Disease (Cleveland), UCI Machine Learning Repository / Kaggle.
303 patients, 14 columns. target: 164 healthy (0), 139 disease (1).

Session 1 - Shape of each variable
![distributions](PW3/distributions.png)
- age: ...
- chol: ...
- trestbps: ...
- thalach: ...

Session 1 - Normality
![qqplots](PW3/qqplots.png)

| Variable | Skew | Ex. kurtosis | Shapiro p | Q-Q plot | Verdict |
|---|---|---|---|---|---|
| age | -0.21 | -0.53 | 0.0061 | ... | ... |
| chol | 1.13 | 4.40 | <0.0001 | ... | ... |
| trestbps | 0.70 | 0.85 | <0.0001 | ... | ... |
| thalach | -0.53 | -0.07 | 0.0001 | ... | ... |
Session 2 - Is the effect real? (thalach, disease vs healthy)

Question: do heart-disease patients reach a different maximum heart rate than healthy ones?

Method: thalach was split by target (disease n = 139, healthy n = 164). I used Welch's t-test
because thalach is approximately normal (mild left skew, Q-Q plot close to the line), the groups
are large, and Welch does not assume equal variances. As a robustness check I also ran
Mann-Whitney U, which does not assume normality.

Results:
- Welch t-test: t = -7.86, p = 9.1e-14
- Mann-Whitney: U = 5806, p = 1.9e-13
- Cohen's d = -0.92 (large effect)

Conclusion: the null hypothesis (same mean) is rejected. Heart-disease patients reach a
significantly lower maximum heart rate (139.3 vs 158.4 bpm, about 19 bpm lower). Both tests
agree, so the conclusion does not depend on the method.

Uncertainty on the means (SEM = s / sqrt(n); 95% CI uses the t distribution):

| Group | n | Mean thalach (bpm) | SEM | 95% CI |
|---|---|---|---|---|
| Disease | 139 | 139.3 | 1.92 | [135.5, 143.0] |
| Healthy | 164 | 158.4 | 1.50 | [155.4, 161.3] |

![means](PW3/thalach_means.png)

The two 95% confidence intervals do not overlap (143.0 < 155.4), so the picture agrees with
the test result.

Session 2 - Age vs thalach

![age](PW3/age_vs_thalach.png)

Pearson r = -0.394 (p = 1.1e-12), Spearman rho = -0.392 (p = 1.5e-12). Age and maximum heart
rate move in opposite directions: older patients tend to reach a lower maximum heart rate. The
relationship is moderate (r^2 = 0.15, so age explains about 15% of the variance in thalach).
Pearson and Spearman agree, so it is roughly linear and not driven by outliers. This is a
correlation only and does not prove that ageing causes the drop. The fitted slope is in the
legend of the plot: [copy the value, in bpm per year].


PW4:
Session A: 25 duplicates removed, which leaves 1005 rows.
Linear regression: test R² is 0.58.
Polynomial regression: degree 3 is best (test R² 0.88). Degree 4 overfits: 494 features for 804 training rows gives test R² of −4.2.
KNN uses K = 7 and the decision tree uses depth 5, whose root question is age ≤ 42 days.
A false positive (FP) is the dangerous mistake. Precision controls it, so I chose threshold 0.9.
Session B:
On raw data, PC1 is 99.8% proline because proline has a huge scale.
After scaling, 8 components keep 90% of the variance.
The elbow plot gives k = 3.
Agreement with the cultivars is 0.966 on scaled data, 0.702 on raw data and 0.966 on the first 2 PCs.
Command that reproduces everything: snakemake --cores 1

PW5: Where was the earthquake, and how strong?

Step 1 – The record
![](PW5/figures/step1_record.png)
![](PW5/figures/step1_zoom60.png)
The sampling rate is 100 Hz. The first, weaker shaking (P-wave) is clearest on Z.
The later, stronger shaking (S-wave) is largest on N and E.
The station is not really still before the earthquake: there is always a small background noise.

Step 2 – The spectrum
![](PW5/figures/step2a_fft.png)
![](PW5/figures/step2b_loglog.png)
fftfreq turns the array index into a real frequency in Hz.
The spectrum is mirrored around 0 Hz because the signal is real: the negative frequencies are a copy of the positive ones.
The background noise is strongest around 0.1–0.3 Hz (the microseism, from ocean waves).
The earthquake adds most of its energy between about 0.5 and 10 Hz.

Step 3 – Inverse FFT and band-pass filter
![](PW5/figures/step3b_filtered.png)
![](PW5/figures/step3c_removed.png)
np.allclose gives True: fft followed by ifft gives back the original signal, so the only change after filtering is the frequencies we deleted.
I chose 0.5 Hz to remove the microseism, and 10 Hz because above it the earthquake is not stronger than the noise.
Z - clean shows a slow wave over the whole record: this is the microseism noise that was removed.

Step 4 – The envelope
![](PW5/figures/step4_envelopes.png)
With a 0.05 s window the envelope still follows each oscillation, so it is spiky and noisy.
With a 5 s window it is very smooth but smeared in time: the shaking seems to start earlier and the peak is flattened.
0.5 s is a good compromise.

Step 5 – Arrival times
![](PW5/figures/step5_arrivals.png)
tP = 108.4 s, tS = 144.1 s. The maximum of the horizontal envelope is at 152.0 s, about 8 s after tS.
The maximum is not the arrival: the wave has already arrived several seconds before. Using it would make tS - tP too large, so R would be too large (about 8.6 km for every second).

Step 6 – Distance
R = 306 km. An error of 1 s in tS changes R by about 8.6 km.
Origin time: t0 = tP - R/vP = 59.0 s.

Step 7 – Spectrogram
![](PW5/figures/step7_spectrogram.png)
The P-wave arrives with the highest frequencies, the S-wave with lower ones, and the surface waves with the lowest.
The spectrogram shows which frequencies are present and at what time; the single spectrum of step 2 only shows which frequencies are present, not when.

Step 8 – Magnitude
PGV = 1.51 cm/s, M = 6.7.
log10 R corrects for distance: waves get weaker as they travel. Without it, the same earthquake recorded twice as far away would get a magnitude about 0.55 lower (log10 2 / 0.55).
For one magnitude unit more at the same distance, PGV is 10^0.55 ≈ 3.5 times larger.

Step 9 – The whole system
| Record | tP (s) | tS (s) | R (km) | PGV (cm/s) | M |
|---|---|---|---|---|---|
| A | 108.4 | 144.1 | 306 | 1.51 | 6.7 |
| B | 84.3 | 102.4 | 156 | 0.57 | 5.4 |
Earthquake B was closer (156 km), and earthquake A was stronger (M 6.7).

Step 10 – Snakemake
(a) After deleting results/, both rules run.
(b) Running again: "Nothing to be done", because all outputs are newer than their inputs.
(c) Changing only report.py: only the report rule reruns.
(d) Changing b in analyse.py: both analyse and report rerun, because report uses events.csv.
This is what we want: only the steps affected by a change are redone.
Command that reproduces everything: snakemake --cores 1



