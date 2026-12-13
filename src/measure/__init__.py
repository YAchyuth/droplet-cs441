r"""Contact-angle measurement from a silhouette (the instrument behind every real label).

    mask ─► sub-pixel contour ─► baseline (longest straight run) ─► per-side circle ─► θ = arccos(b / R)
                 .-~~~-.
               .'       '.        b = signed distance centre → baseline (> 0 below)
          ────●─────O─────●────   R = circle radius
             θ_L    │b    θ_R
"""
