# Follow-on solutions to the Prime proposal

The proposal gives a controlled starting point for observation and prediction and suggests multiple observers with a central coordinator on pp. 13–16. It also calls for representations that can be adapted to new settings. This solution gives a learned field representation, an exact one-step decision rule for two virtual cameras under that reference model, and a rank criterion for recovering some cyclic networks from partial equilibrium observations.

## How the three repositories inform this solution

| Source | Evidence used here |
| --- | --- |
| CREATION-CONSTRUCTION-CYCLE-2-PRIME | The five PDFs give the observation architecture, sequential sensing, multi-observer proposals, graph equations, and mathematical agenda. The package defines the 2D and 3D fields, the camera channels, noisy lenses, clipped moves, and original learning baseline. |
| Ali-Al-Habsyi.github.io | The page presents the architecture and roadmap and reports that stationary policies can outperform PPO. Its published score table helps motivate matched controls. The site’s PDF is the same blob as the proposal in the research repository. |
| TESTTEST3001 | Its single-camera rollout improved on the best stationary Fourier baseline in 2D. The corresponding 3D interval crossed zero. Its observer uses a supplied harmonic basis. The cyclic network extension gives implicit gradients and recovery from full state measurements. This follow-on tests learned field bases and two cameras and derives a partially observed linear graph result. |

The baseline code, tests, and nine result files in TESTTEST3001 are preserved in this repository. Their original objective is patch reconstruction and center prediction along one camera’s path. The new objective scores the whole field and includes both cameras’ sensing costs. The two experiments therefore use different outcome scales. The [source inventories](SOURCES.md) give exact revisions and file hashes. [Research repository](https://github.com/Ali-Al-Habsyi/CREATION-CONSTRUCTION-CYCLE-2-PRIME/tree/91bf3f655f70fdc24821dd93e531914dd456beb6) · [Website](https://github.com/Ali-Al-Habsyi/Ali-Al-Habsyi.github.io/tree/0d0f17c149e93ed54046209737f7a9dd72abc8a2) · [TESTTEST3001](https://github.com/Ali-Al-Habsyi/TESTTEST3001/tree/5b8bfa84d2d365d245bc96519bb896d3f3956e1a)

## 1. Learn a field representation from previous episodes

In supervised simulator calibration, collect one complete spatiotemporal field per training episode on a common grid and clock. Each flattened trajectory is a row of X. Let μ be the column mean and factor centered X using singular value decomposition U diag(s) Vᵀ. Keep singular values above 10⁻⁶ of the leading value. For n training episodes the coordinate model is

```text
H = V_retained diag(s_retained) / √(n − 1)
f = μ + H θ, with θ ~ N(0, I) in the reference model
```

The products HHᵀ equal the retained empirical covariance, so the model includes both diagonal uncertainty and correlations between locations and times. Fitting discovers six components on nominal episodes and eight on shifted episodes in both dimensions. The decoder estimates these features from clean training fields. It gets no hidden phases, clean targets, or full fields at inference. Geometry and the interference model are supplied by the simulator. The Gaussian coefficient distribution is a reference model for the actual phase-driven fields. It agrees with the learned empirical covariance on the retained components.

At a given tick, distinct noisy cells supply y = μ_M + H_M θ + ε, with diagonal covariance R after duplicate cells have been removed. Starting from precision P = I and information vector η = 0, update

```text
P ← P + H_Mᵀ R⁻¹ H_M
η ← η + H_Mᵀ R⁻¹ (y − μ_M)
θ̂ = solve(P, η)
Σ = P⁻¹
```

The update follows by completing the square and uses only the synchronized views. The implementation reconstructs every cell at the current tick and forecasts every cell at the next tick, so moving toward easy-to-predict positions cannot change the evaluation target.

## 2. Joint sensing with shared noise

In this simulator the two cameras see the same pre-generated noisy value when their position windows contain the same cell at the same tick and lens. Such readings carry identical information. Different lens channels are independent conditional on the field and interference phase. The unique measurement key is (tick, lens, grid cell). Use the union of the keys from each camera. A candidate pair contributes the sum of each camera’s information minus the information of their intersection.

For a next-tick candidate with deduplicated information increment A, the posterior covariance is (P + A)⁻¹ regardless of the realized readings in the Gaussian reference model. Let H′ and H″ denote the learned feature rows over the whole grid at the next two ticks. For N cells, the expected squared reconstruction and forecast objective after obtaining the candidate reading is

```text
Q = (H′ᵀ H′ + 0.25 H″ᵀ H″) / N
expected quadratic loss = tr(Q (P + A)⁻¹)
```

The camera telemetry supplies each observed cell’s actual noise scale for updates. For planning, the interference phase is fitted from earlier telemetry and used to estimate the noise of candidate measurements. This gives a fixed forecast of R for each possible outcome. The coordinator enumerates all 100 planar or 196 volumetric action pairs. For each pair, it averages the loss over the four independent slip outcomes and adds the mean requested motion and focused-lens fees across the two cameras. Each fee is 0.0002 per camera per tick. Clipped moves pay the same requested cost as in-bounds moves.

Enumerating these candidates attains the minimum conditional expected one-step cost for the learned Gaussian model and plug-in noise forecast. The union calculation keeps the posterior uncertainty consistent with those measurements. The independent policy uses the same shared posterior but each camera chooses its command assuming it will be the only one to acquire a new reading. Both policies fuse the two resulting views afterward. Four fixed policies use all pairs of stationary lens choices. These controls retain the same two cameras, initial readings, observer, world seed, and slip draws.

The exact conditional minimum is a one-step result. The measured multi-step performance also depends on the prior and the learned representation. Repeated greedy decisions can differ from an optimal belief-state policy over a full horizon.

## 3. Held-out evidence

Each dimension uses two nonoverlapping 32-episode calibration sets, one for the nominal family and one for the expanded family. Tests use 48 fresh scenario seeds and ten action ticks per episode. Half the scenarios force the cameras to start together and half draw the second start independently. The shifted environment adds a fourth sinusoid with amplitude 0.25 and an independent episode phase. Both representations and all policies are evaluated on nominal and shifted worlds. The shifted representation was fitted on separate calibration examples of this shift. This experiment measures supervised adaptation to a specified family.

The loss averages whole-grid reconstruction MSE, one-quarter of next-frame MSE, and the mean per-camera action cost. Lower is better.

| Test field and representation | 2D joint | 2D independent | 3D joint | 3D independent |
| --- | ---: | ---: | ---: | ---: |
| Nominal field, nominal model | 0.002449 | 0.004060 | 0.0005853 | 0.0005820 |
| Nominal field, expanded model | 0.003465 | 0.005635 | 0.0006698 | 0.0008446 |
| Shifted field, nominal model | 0.067000 | 0.074821 | 0.050630 | 0.052456 |
| Shifted field, expanded model | 0.003739 | 0.005884 | 0.0006889 | 0.0008808 |

With the nominal model in the nominal field, joint decisions cut 2D loss by 0.001611 over independent choices. The two-sided 95% percentile interval from 4,000 paired episode resamples is [0.000599, 0.002796]. Mean repeated-reading share fell from 29.0% to 9.8%. The prescribed same-start group accounted for most of the 2D gain. With independently drawn starts, the 2D interval crossed zero. The nominal 3D comparison’s mean gain was −0.00000329, with interval [−0.0000877, 0.0000786]. In 3D, joint choices still reduced the mean repeated-reading share from 24.9% to 15.9%. The subgroup comparisons are descriptive.

In the shifted field, the expanded representation reduced joint loss by 0.063261 in 2D and 0.049941 in 3D. The corresponding 95% intervals are [0.057574, 0.069281] and [0.047205, 0.052880]. The loss reduction also appears under the stationary wide-lens policy. The nominal 3D model on a shifted field illustrates the cost of a mismatched decoder. The stationary wide-lens team scored 0.045169 under that model and the joint planner scored 0.050630. The expanded model was more accurate on the specific shifted family and less accurate on the nominal family. These results use synthetic training and test scenes and the stated sensing costs. [Episode-level data](results/team/episodes.csv) · [Means, intervals, and all controls](results/team/summary.json)

## 4. Recover a cyclic graph from partial equilibrium measurements

The derivative notes and the previous solution treat cyclic equations, and TESTTEST3001 demonstrates weight recovery from fully observed states. A case with hidden states can also be solved. Let the topology of the finite linear system be known, including which weights can be nonzero. Assume x = Wx + b has an invertible I − W. The external drive b is known in every state coordinate. Only y = Cx is measured, with known output matrix C.

### Identification criterion

With noiseless measurements and a full-column-rank matrix of calibration drives, first recover the unique transfer matrix T from y = Tb. The equilibrium equations give

```text
T = C (I − W)⁻¹
T W = T − C
```

Let Sⱼ be the allowed receivers of source node j. For each j, solve the corresponding column equation

```text
T[:, Sⱼ] W[Sⱼ, j] = T[:, j] − C[:, j]
```

Under the assumptions above and consistent data, the supported weights are identified exactly when each T[:, Sⱼ] has full column rank. For sufficiency, solve each column independently. The result is the only supported matrix satisfying the transfer equations. For necessity, suppose one of these matrices has a nonzero null vector v. Add εv in the corresponding supported column of W. The new matrix obeys T(I − W_new) = C for any ε. Invertibility is an open condition, so sufficiently small nonzero ε preserve it and leave the full transfer unchanged. If the original system is strictly contractive in maximum absolute row sum, the perturbation can also preserve that property. This gives an explicit certificate of non-identifiability, even with an unlimited number of calibrated drives. The same argument applies to a source with more allowed receivers than the number of independent measured outputs.

The implementation identifies T by linear least squares and checks rank again when solving for each column. Full excitation and sufficiently independent measured responses are two distinct requirements. In noisy settings, small singular values can make the inferred weights sensitive to measurement error.

### Verified examples

A five-node directed cycle with two observed nodes and 20 calibration drives had a maximum weight reconstruction error of 1.67 × 10⁻¹⁵. Output RMSE on 12 unseen drives was 4.59 × 10⁻¹⁶. In the dense five-node example, one supported column was perturbed by 0.1 in Euclidean norm. The maximum absolute change in the transfer matrix was 5.55 × 10⁻¹⁷. Both systems had maximum absolute row sums below one. [Identification experiment](results/team/identification.json) · [Reconstruction code](src/prime_team/identification.py)

## Scope of the combined solution

The finite camera benchmark implements the proposed central coordination and demonstrates supervised generalization to a specified simulator variation. The cyclic-network result answers when partial outputs suffice for exact weight recovery in the linear model. The earlier report supplies the contractive nonlinear equilibrium solution, fixed-point gradients, DL-StarSystem route evaluation, corrected elementary calculations, and the proof that unrestricted smooth fields cannot generally be recovered from finitely many point samples. The general Omni-Intelligence objective, open mathematical conjectures, engine integration, and physical deployments remain research directions. [Previous solution](BASELINE.md) · [Millennium Prize Problems](https://www.claymath.org/millennium-problems/)
