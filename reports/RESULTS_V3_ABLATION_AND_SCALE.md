# MVC-RL (v3) Ablation, Plug-and-Play GRPO/DAPO & Multi-Seed Results (Tables 3 & 4)


## Figure 3b: Empirical MVC View-Weight Distribution Across View Categories

| Category | Count | Mean Assigned Weight | Interpretation |
|---|---:|---:|---|
| Clear Informative Views | 1888 | **0.3877** | High cluster compactness & target observed |
| Scattered / Lucky-Guess Views | 916 | **0.0641** | Suppressed by intra-view scatter & chance calibration |
| Empty / Blind Missing Views | 2348 | **0.0000** | Strictly masked (0 dilution, 0 opposing vote) |
