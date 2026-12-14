# 0001. Imitation learning with a CVAE

Status: Accepted

## Context

MoveFree learns a planner for a UR5e from a classical expert, RRT-Connect, which is cheap to run. In one scene the expert passes the box on the left, on the right, over it or under it. A regression model returns the average of these paths, and the average goes through the box.

## Decision

- Imitation learning from expert paths, not reinforcement learning.
- The whole path in one forward pass, like RRT-Connect returns it. A path has K = 16 waypoints. The model predicts the K − 2 inner ones. The start and the goal are copied from the input, so every path reaches the goal exactly.
- The main model is a conditional variational autoencoder (CVAE) with a standard normal prior and a latent size of 4. The decoder (3 × 512) gets the scene encoding with z appended. The encoder is used in training only.
- The loss is the mean squared error of the waypoints plus beta · KL / 84, the number of predicted values. Beta is 0.1. It rises linearly from zero over the first 13 of 75 epochs (KL warm-up).
- The model trains on every stored path of a scene: 20 planner seeds per scene, 20,000 scenes.
- MSE regression with the same data, decoder and training loop is kept as the baseline.
- A model is selected by validation success, not by loss: the share of 300 validation scenes in which at least one of 8 samples passes the benchmark's judge. No epoch inside the warm-up is selected.

## Consequences

- Performance is bounded by the expert.
- A path does not react to changes of the scene. Scenes are static.
- The MSE baseline shows the path averaging and measures what the latent variable adds (C4).
- Posterior collapse is the main risk. From beta 0.5 on, latent dimensions collapsed.

Sources: the decision log entries of 2026-11-27, 2026-12-02, 2026-12-03, 2026-12-04, 2026-12-05, 2026-12-06 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
