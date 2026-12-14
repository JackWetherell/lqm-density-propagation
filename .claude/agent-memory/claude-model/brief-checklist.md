---
name: brief-checklist
description: What an E001 or E002 brief has to pin down before a baseline or the transformer can be written
metadata:
  type: reference
---

# What a brief must settle before model code

2026-12-13. A checklist to hold against an E001 or E002 brief when it arrives. It lists questions, not answers. Anything the brief leaves open goes to the lead as a decision, not into the code as a default.

## Data contract

- Grid: number of points, spacing, walls, and whether it is the same for every system.
- Patch size, and what happens at the edges if it does not divide the grid.
- Frame spacing, whether the solver takes one step or several per frame, and which value of a time-varying drive a token carries.
- Arrays, shapes, dtypes and units for the density, drive, static potential and n₀. Whether the drive is indexed by interval and how long its first axis is.
- Whether the model side receives trajectories or ready-made windows, and which code builds the window during a rollout.
- Who computes the scaling statistics, from which split, and whether a field gets one scale or one per grid point.
- Whether each system comes with an undriven trajectory to subtract.

## Model

- Normalisation type and placement, biases, activation, dropout and initialisation.
- How position and time enter, with units and sign for the relative time, and whether they are scaled.
- Whether a spatially uniform drive is removed before tokenising, used as an augmentation, or only measured.
- Whether the output is left unconstrained, so that particle-number drift stays a measurement.
- Precision of the network, the rollout state and the metrics.

## Training

- One-step loss on exact frames only, or anything that involves the model's own predictions.
- Whether the loss is in physical or scaled units.
- How windows that start from rest are weighted.
- Optimiser, schedule, batch size, number of steps, number of seeds, and the validation quantity used for selection.
- A pass threshold for the overfit-one-batch test.

## Baselines

- Scoring mode for copy and linear extrapolation: one step, free rollout or warm start.
- The temporal convolutional network: inputs, kernel sizes in time and space, receptive field, width and parameter budget.
- What "matched" means for history length, inputs and compute.

## Metrics

- Formulas for response error and first-moment phase, including the denominator and what to do when the response is zero.
- How particle-number drift and negative density are reduced to numbers.
- Whether densities are renormalised before D. E000 did not renormalise.
- How a trajectory is reduced over time, how trajectories are aggregated across systems and seeds, the rollout horizon, and the margin within which a simpler model is retained.

## Logistics

- Where shared model code lives if more than one experiment uses it.
- Whether training is part of the experiment at all, since that decides when PyTorch is needed.
