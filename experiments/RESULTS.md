# NeverGear experimental results

These measurements belong to the `feat/biomech-loop-3d-inspect` worktree. The Colab T4 session was stopped at the user's request; GPU-only runs below are therefore marked incomplete.

## REHAB streaming pilot

- Streaming reduced working memory from an estimated ~18.7 GB for 3,000 decoded 1080p RGB frames to a measured peak RSS of 3.21 GB. The lowest sampled available RAM was 3.62 GB; no OOM occurred in the 9 completed recordings.
- The partial pilot contains 9 recordings and 24,322 valid MotionAGFormer frames. Per-frame Procrustes MPJPE: MotionAGFormer mean 99.2 mm / p95 145.1 mm; MediaPipe mean 99.0 mm / p95 146.8 mm. These are aligned pose-shape errors, not absolute metric accuracy. The bone-length refinement changed the mean negligibly.
- The axis check fits a 3D projective camera on the first 80% of source 3D/2D points and evaluates the last 20%. Ex3/PM_010 and PM_011 reproduce the 2D points to <1.2e-11 px p95; omitting z raises held-out p95 to 151.8 px and 200.8 px. This verifies internal projection consistency, not independent GT accuracy.
- Results: [`gt_axis_diagnostic.json`](rehab24_6/gt_axis_diagnostic.json) and the sanitized partial memory trace [`pilot_resources_partial.csv`](rehab24_6/pilot_resources_partial.csv). The aggregate summary JSON was not produced.

## Browser and model profiling

- The main `nevergear_All` worktree contains the InstantHMR + mhr-body route; this worktree does not. A read-only real-Chromium run of those assets on the local software adapter selected WebGPU for YOLOX/RTMPose but fell back to WASM for InstantHMR with `Transpose requires f16 but the device does not support it`.
- ONNX type inference identifies three FLOAT16 `Transpose` nodes: `/net/Transpose`, `/head/fit/Transpose`, and `/head/fit/Transpose_1`. The model has 2,283 nodes; mhr-body has 1,169. The local ORT WebGPU operator table does not list InstantHMR `Max`/`Min` or mhr-body `Constant`/`Mod`; this is a static candidate audit, not proof those nodes caused a runtime fallback.
- Converting the full InstantHMR graph to FP32 removes the shader-f16 session-creation failure on this adapter. It grows the graph from 58.7 MB to 83.4 MB (+42%). In one real fixture crop, output differences versus the original graph were at most 1.46e-3 for MHR parameters, 0.0367 normalized units for 2D joints, and 1.42 mm for mhr-body joints. This is a one-frame parity check, not human accuracy validation.
- Local CPU graph-optimization comparison (30 timed runs/model, synthetic fixed input): InstantHMR 40.4 ms mean with optimization disabled vs 30.0 ms with `all`; mhr-body 8.08 vs 8.03 ms. In the one-image FP16-to-FP32 parity run, InstantHMR measured 17.41 vs 15.38 ms and mhr-body 4.58 vs 4.85 ms. These CPU measurements are not T4 or browser GPU timings.
- Local headless Chromium, without a physical GPU: original mixed-FP16 route averaged 1.95 FPS with InstantHMR on WASM; the converted FP32 route selected the software WebGPU adapter and averaged 0.43 FPS. These results do not predict compatible GPU performance. The UI samples were once per second, and the root-worktree build had no per-stage profiler instrumentation.
- Results and scripts: [`browser_performance/`](browser_performance/).

## Muscle-force and recruitment experiments

- The MyoFullBody model has 416 actuators. Across rest, flexed-static, and flexed-moving states, MuJoCo's actual force-to-generalized-torque mapping agreed to relative error below 1e-16. Replacing the legacy activation×Fmax torque map with MuJoCo's state-aware Hill-force response reduced the synthetic torque residual from 1.55–1.62 to 1.1e-6–1.6e-6.
- Only 10 observed torque DoFs constrain 416 actuators: the active map rank is 10 and nullity is at least 406. Individual activations are not identifiable from these torques. In the four-muscle synthetic elbow, learned rank-2 synergies achieved near-zero torque error but negative held-out activation correlation, demonstrating why torque fit alone cannot validate recruitment.
- Human upper-limb EMG participant-held-out baselines predict surface EMG amplitude, not muscle force. Best temporal ridge result: zero-lag correlation 0.503, normalized RMSE 0.352, median onset error 360 ms, offset error 560 ms, event miss fraction 0.050. The neural MLP was not trained after Colab was stopped.
- PhysioNet's 12-subject subset produced kinematic ridge correlation 0.270 and normalized RMSE 0.321. The force-plate timestamps are not independently aligned; the GRF-input score is only a sensitivity analysis.
- Full-body OpenSim Moco recruitment did not converge on the available incomplete coordinate/load input; the successful minimal reserve-actuator demonstration contains no muscles. No Moco result is integrated.
- Results: [`muscle_dynamics/`](muscle_dynamics/), [`upper_limb_emg/`](upper_limb_emg/), and [`physionet_gait/`](physionet_gait/).

## Completion status

The streaming OOM fix, the 9-recording partial analysis, local operator profiling, a local FP32 compatibility experiment, force/torque consistency checks, and participant-held-out EMG baselines are complete. The full 12-recording pilot, T4 Chromium profiling, GPU MLP training, MJWarp benchmark, and 10-minute browser soak were not completed because the Colab T4 session was stopped. The requested 30 FPS / p95 <100 ms targets have not been demonstrated. No muscle activation, force, or confidence value is claimed as clinically validated from these experiments.
