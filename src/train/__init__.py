r"""Models and training utilities: U-Net segmenter and the ViT angle regressor.

    photo ─► seg_model.UNet ─► soft mask            crop ─► angle_vit.AngleViT ─► (θ_L, θ_R)/180°
"""
