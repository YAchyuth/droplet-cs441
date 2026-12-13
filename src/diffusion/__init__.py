r"""Diffusion helpers: ControlNet fine-tuning loop (Phase 2) and prompt utilities.

    (condition map, photo, caption) ──► VAE latents z0 ──► z_t = √ᾱ z0 + √(1−ᾱ) ε
                                                            │
             ControlNet(z_t, t, condition) ─► residuals ─► UNet(z_t, t, text) ─► ε̂     loss = ‖ε̂ − ε‖²
"""
