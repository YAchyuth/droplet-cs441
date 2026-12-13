"""Prompt sampling utilities (ported; not used by this project's fixed-prompt pipeline).

    rng ─► (substrate, backdrop, colour, lighting) ─► "macro photo, side view of one clear colorless water
                                                       droplet on <substrate>, ..., <backdrop>, <lighting>, ..."
"""

import numpy as np
import pytest

from src.diffusion.prompts import BACKDROPS, SUBSTRATES, sample_prompt


def test_weights_sum_to_one():
    assert sum(w for _, w in SUBSTRATES.values()) == pytest.approx(1.0)
    assert sum(w for _, w in BACKDROPS.values()) == pytest.approx(1.0)


def test_sample_prompt_deterministic_and_tagged():
    a, b = sample_prompt(np.random.default_rng(5)), sample_prompt(np.random.default_rng(5))
    assert a == b
    prompt, neg, tags = a
    assert SUBSTRATES[tags["substrate"]][0] in prompt and "{colour}" not in prompt and neg


def test_substrate_frequencies_follow_weights():
    n = 4000
    subs = [sample_prompt(np.random.default_rng(i))[2]["substrate"] for i in range(n)]
    for k, (_, w) in SUBSTRATES.items():
        assert abs(subs.count(k) / n - w) < 4 * np.sqrt(w * (1 - w) / n)
