# Email draft — v4 supervision report

**Subject:** Supervision report v4 — reproducibility work package complete, plus two scope decisions

---

Dear [Supervisor],

Please find attached my v4 progress report. It supersedes v3, and the short
version is that the one item I flagged as blocking is now closed.

**The ablation regeneration is done.** All three seeds, every row from a single
commit, no NaN. Two results came out of it. The two reconciliation losses I
identified last time as being the *same objective* — but which the original table
reported 28% apart — now score identically in every column on every seed. And all
four variants that table flagged as "seed-unstable" are stable, with relative
standard deviation falling for every variant without exception. That instability
was the experimental harness, not the methods.

**I also have to correct myself.** In v3 I attributed the failed first attempt at
this to too small a Stage-1 epoch budget. That was wrong, and the evidence I gave
for it does not reproduce. The real cause was state shared between variants
running in one process. More importantly, chasing it down turned up something the
NaN failures had hidden: one variant had returned a *plausible* number, 17% from
its correct value, and it had gone into the results table looking completely
ordinary. The visibly broken variants were the harmless ones. I've added guards so
that class of failure now stops the run instead of producing a number.

**Two scope decisions I'd like to confirm with you**, both forced by compute:

1. I'm keeping the study to the single store CA_1. Three stores is not affordable
   at ~4.6 h per seed for one ablation. Section 5.1 of the report states the
   consequences precisely — most significantly, CA_1 has only 11 numerically
   distinct aggregate series, so I propose reporting the negative reconciliation
   finding as a result *on CA_1* rather than as a general claim about
   reconciliation.
2. Stage-1 trains to ~10 epochs, not 30. The validation curves show both models
   passing their optimum at epochs 8 and 6 respectively, so a longer schedule
   would only overfit. I'm therefore not rerunning the ablation at 30 epochs.

**Next**, the two highest-value items need no new training: early stopping on
validation loss (each seed wants a different epoch count), and re-scoping the
Diebold–Mariano test to per-level errors, since as configured it can call a method
significantly better while it is worse on the metric I actually report. After
that, I think the most promising research direction is pushing the known-future
covariate set further — parity with LightGBM currently comes from 15 calendar
dimensions against its 48 engineered features, which seems the more interesting
result to develop.

Happy to talk any of this through at your convenience.

Best regards,
Udara
