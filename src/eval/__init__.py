r"""Evaluation helpers (metrics shared by the phases).

    predictions (θ̂_L, θ̂_R) ─┐
                             ├─► |θ̂ − θ| per side ─► MAE, error vs θ, bootstrap CI over samples
    labels (θ_L, θ_R)  ─────┘
"""
