# Handoff for E004 and E005

Read the [project proposal](Project-Proposal.pdf), [workflow](Project-Workflow.pdf), [state record](STATE.md) and the coordination instructions in [CLAUDE.md](CLAUDE.md). The [experiment index](README.md#experiment-index) links each proposal and architecture guide.

## First run E004

Send Claude the [E004 prompt](experiments/E004/prompt.md). The [brief](experiments/E004/brief.md) fixes the one-block comparison with E003. Use the [E004 proposal](experiments/E004/E004-Proposal.pdf), [architecture](experiments/E004/E004-Architecture.pdf) and [monitor guide](experiments/E004/E004-monitor-guide.pdf). Leave the E003 implementation, data and runs intact.

For seeds 42–46 retain the original **initial**, **selected** and **final** states separately as specified in the brief. Preserve the checkpoint hashes, selected epochs, scale record and the correspondence between seeds and runs. Return the paired validation results, spatial and temporal sensitivities, lab report and independent checks. Stop for Jack's review.

## Then run E005

After E004 review, send Claude the [E005 prompt](experiments/E005/prompt.md) with the reviewed E004 revision. The [E005 brief](experiments/E005/brief.md), [proposal](experiments/E005/E005-Proposal.pdf) and [architecture](experiments/E005/E005-Architecture.pdf) define the analysis of the frozen models. A weak propagation result still warrants analysis. Preserve the selected epochs.

E005 uses training and validation solver rows to compare the physical input, initial and trained embeddings and the two residuals. The [input atlas](experiments/E005/LQM-Real-Space-PCA.pdf) shows what is present before any transformer is applied. Return the paired rate estimates, signed maps and separate lab report. There is no E005 model fit or new data generation.

Keep all 36 test families sealed across both experiments. Keep run outputs local and use distinct experiment directories, branches and review records.
