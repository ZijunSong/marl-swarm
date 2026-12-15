"""AReaL backend thin layer (plan v2 §3-§5, §8).

Five modules, locked against AReaL ``v2.1.2`` (commit ``f5706481368e1c61dc4db
bb04561c6a881cc793a``):

- ``engine``    : ``ArealRolloutEngine`` implements the existing
                  ``RolloutEngine`` protocol on top of ``InferenceEngine
                  .agenerate(ModelRequest(input_ids=..., gconfig=...))``.
- ``workflow``  : ``MarlGroupWorkflow`` — one ``arun_episode`` call collects
                  one complete task group (G teams) via the existing
                  ``GroupCollector``, then advantage assignment, journaling
                  and export as one AReaL trajectory batch.
- ``batch``     : row export (§4.3 contract) and the §5.1 team-equal scaling
                  ``Â_{g,t} = T_all/(M·T_g) · A_g`` with the P×G check and
                  empty-batch detection.
- ``advantage`` : ``precomputed_team_advantage`` — the custom Advantage hook
                  consuming pre-scaled advantages with the single
                  prediction-position shift.
- ``train``     : CLI entry ``python -m marl.backends.areal.train``; builds
                  and validates the frozen AReaL config and runs the
                  ``PPOTrainer`` lifecycle.

Heavy ``areal`` imports are lazy: every pure function here is covered by CPU
tests without the framework installed.
"""
