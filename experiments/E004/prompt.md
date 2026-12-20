Please implement and run E004 on Holly, starting from the merged brief on a fresh `claude/e004-single-block` branch. Read `experiments/E004/brief.md` and `experiments/E004/E004-monitor-guide.pdf` first. Record the baseline, plan and checks, then proceed through the five runs and analysis within that scope.

Use one transformer block and keep the rest of the E003 predictor, data, training and scoring fixed. Use seeds 42 to 46 and the selected E003 peak learning rate of 0.001. Check for exactly 954,367 parameters. Keep the input and output projections independent. Preserve the full history.

Keep E003 read-only. Put new code and evidence in `experiments/E004/` and fresh local outputs in `runs/E004/`. Leave the test families sealed. Extend C to show the six field pairs, signed spatial maps, temporal profiles and joint distance versus lag. Prove the reductions recover the old C. Compare both models on matched validation trajectories and checkpoints.

Return the paired density and current results, the strongest failure, the monitor launch command, and a lab report in PDF and Markdown with measured figures, uncertainty and reproduction checks. Flag blockers or deviations. Stop for my review before pushing or merging.
