r"""Rendering of conditioning maps and simple silhouettes from analytic contours.

    contour (math coords) ─► anti-aliased arcs (1.5 px) ∪ substrate line ─► condition map (white on black)
                         └─► filled mask / flat silhouette render (geometry-only baseline)
"""
