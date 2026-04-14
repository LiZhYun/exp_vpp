# Experiment Tracker

| Run ID | Milestone | Purpose | System / Variant | Tasks | Metrics | Priority | Status | Notes |
|--------|-----------|---------|------------------|-------|---------|----------|--------|-------|
| — | M0.1 | Implement SparseGatedTokenConditioner | Code | — | Compiles | MUST | TODO | New module |
| — | M0.2 | Modify GCDenoiser cross-attention | Code | — | Compiles | MUST | TODO | Arch change |
| — | M0.3 | Create aliased LIBERO benchmark | Code | 6 tasks | Tasks load | MUST | TODO | Task config |
| — | M0.4 | Record 36 human demo videos | Data | 6 variants | Videos saved | MUST | TODO | User records |
| — | M0.5 | Extract Wan features from demos | Data | 36 videos | .pt cached | MUST | TODO | step0 |
| — | M0.6 | Variant-consistent data loader | Code | — | Loads OK | MUST | TODO | Pairing logic |
| — | M0.7 | Update training script | Code | — | Trains | MUST | TODO | New arch |
| — | M0.8 | Smoke test (1 batch) | Test | 1 task | Loss finite | MUST | TODO | E2E verify |
| R001 | M1 | Sanity: overfit 1 task | Ours (gated) | 1 task | Success>0% | MUST | TODO | 500 epochs |
| R002 | M1 | Sanity: robot demo tokens | Robot-demo | 1 task | Success>0% | MUST | TODO | Upper bound |
| R003 | M2 | Baseline: text-only (ambig) | Text-only | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R004 | M2 | Baseline: text-only (disambig) | Oracle text | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R005-7 | M3 | Main: matched video | Ours (gated) | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R008-10 | M3 | Main: ambiguous text | Text-only | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R011-13 | M3 | Main: oracle text | Oracle text | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R014-16 | M3 | Main: pooled video | Pooled | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R017-19 | M3 | Main: wrong video | Wrong variant | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R020-22 | M4 | Ablation: random K tokens | Random-K | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R023-25 | M4 | Ablation: all tokens | All-tokens | 6 tasks | Success rate | MUST | TODO | 3 seeds |
| R026-28 | M4 | Held-out demo eval | Ours | 6 tasks | Gap vs train | MUST | TODO | 3 seeds |
| R029-31 | M4 | Gate visualization | Ours | 4 tasks | Figures | MUST | TODO | Qualitative |
| R032-36 | M5 | Token budget sweep | K∈{16,32,64,128,256} | 6 tasks | Success | NICE | TODO | Appendix |
