Please implement and run E005 on Holly from the reviewed E004 revision. Start a fresh `claude/e005-representation` branch. Read `experiments/E005/brief.md`, `E005-Proposal.pdf` and `E005-Architecture.pdf` in that folder, then the E004 run record, report and review. Record the plan, hashes, checks and expected cost before measuring.

Use the original initial, selected and final E004 checkpoints for seeds 42–46. All earlier runs and code remain read-only. Use the exact Dataset v2 training and validation histories. Keep the test families sealed. Do not train or simulate anything. If an original checkpoint is missing, identify the affected comparison and keep the rest of the analysis intact.

Compare scaled physical inputs, initial and trained embeddings, the residual after attention and the residual after the MLP. Fit PCA and diagnostic regressions on training families only. Use the paired rank-eight validation error in the brief as the primary comparison. Give real-space density, current and potential maps, separate static geometry from motion, and show signed contributions from earlier rows on the E004 panel. Verify that the projected contributions and bias sum to the measured attention update.

The supplied atlas describes physical inputs before embedding. Keep it separate from model measurements. Explain what is linearly recoverable and what the attention layer adds. Be explicit about the limits of any inference about physical memory.

Keep new code and compact evidence in `experiments/E005/` and fresh local outputs in `runs/E005/`. Return a laboratory report in PDF and Markdown, the uncertainty, strongest counterexample, review and reproduction checks, and the command to view the maps. Stop for my review before pushing or merging.
