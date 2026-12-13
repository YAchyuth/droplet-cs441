r"""Models and training utilities: U-Net segmenter (Phase 5a) and the ViT angle regressor (Phase 6).

    photo ─► seg_model.UNet ─► soft mask            crop ─► angle_vit.AngleViT ─► (θ_L, θ_R)/180°
"""
