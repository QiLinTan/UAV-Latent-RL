# MSGP TD3 integration and early checks

This is research code, not a validated policy. Fixed 0.4 m, 41-cube, near 5-cube, 250+52 geometric features plus State18. A2 masks the 52 far features; A4 uses both. Actor 320-256-256-3, twin critics 323-256-256-1. Original RV1 TD3 update, action projection, reward, curriculum, dynamics and 80/20 success-stratified replay rule are used; this experiment stores fixed computed features rather than range images. See metadata.json in each run for source hashes and exact frozen configuration.

The 6000-step smoke and 80-step early-update preflight passed network and replay checkpoint restoration. 6000-step A4 smoke produced 1001 critic and 500 actor updates. Diagnostic six validation episodes all hit the lower altitude limit; six baseline episodes failed by XY bounds/collision. The starts/map geometry were not all verified pairwise in that earlier diagnostic; these are not navigation metrics or conclusions about causality.

The initial A4 40k run stopped after a float32 .08m lidar start distance rounded down to 0.0799999982. The reference and vectorized encoder now accept a 1e-7m boundary tolerance and clamp to .08m, with regression and independent geometry tests. Old run remains archived; corrected A2/A4 runs restart from scratch. Baseline A1 resumes its 6000-step formal checkpoint. Evaluation script evaluates 20 validation seeds each at Stage0 and Stage3 original starts and records geometry hashes and poses; validation preflight paired four scenarios successfully. Not a held-out test or the complete four-group protocol.

Runs under /opt/uav-training-20261103/runs; code under /opt/uav-training-20261103/rv1_project/experiments/ms_geometric_v1. Do not assume 40k results until all runs and evaluation finish.
