"""Figures. The only place (with loaders) that works in image coordinates.

Overlay colors (WORKFLOW.md §3b): true/GT contour red, detected contour cyan,
baseline yellow, tangents white dashed. Chart series use SERIES in fixed order.
"""

TRUE_CONTOUR = "red"
DETECTED_CONTOUR = "cyan"
BASELINE = "yellow"
DPI = 150

# Validated categorical palette (light surface), assigned in this order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
