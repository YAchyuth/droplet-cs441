r"""Self-check helpers: re-measure a generated drop and compare with its analytic label.

    render ─► segmenter mask ─► fit (known baseline) ─► θ̂      Δθ = θ̂ − θ_label ─► keep if |Δθ| ≤ τ
"""
