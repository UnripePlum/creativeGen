import numpy as np
import pytest
import torch
from torch import nn

from shadowgen.shadowink import cond_unet, ink, lora
from shadowgen.shadowink.pairs import PairSpec, closed_area, render_pair, split_body

SPEC = PairSpec(
    size=64, supersample=2, paper=1.0, shadow_gray=0.62, occluder_gray=0.86, ink=0.07,
    line_width=(2.0, 2.0), close_frac=0.18, body_keep_ratio=0.3, min_marks=1, max_marks=50, max_mark_length=50.0, max_inside_frac=1.0,
    blob_blur=(0.0, 0.0),
    min_body_share=0.01, max_body_share=0.9, fill_frac=(0.6, 0.8), stretch=(1.0, 2.0),
    rotate_deg=30, mirror_prob=0.5, occluder_prob=0.0, occluder_radius_frac=(0.05, 0.1),
    occluder_aspect=(1.0, 1.0),
)


def circle(cx, cy, r, n=24):
    a = np.linspace(0, 2 * np.pi, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1).astype(np.int16)


def test_closed_area_only_for_closed_strokes():
    assert closed_area(circle(100, 100, 50), 0.18) == pytest.approx(np.pi * 50**2, rel=0.05)
    assert closed_area(np.array([[0, 0], [10, 0], [20, 0], [30, 5]]), 0.18) == 0.0


def test_split_body_takes_largest_closed_stroke_and_keeps_marks():
    leg = np.array([[100, 150], [100, 200], [100, 220], [100, 240]], np.int16)
    eye = circle(110, 90, 4)
    body, marks = split_body([leg, circle(100, 100, 50), eye], SPEC)
    assert body == [1] and marks == [0, 2]
    assert split_body([leg], SPEC) is None
    assert split_body([circle(100, 100, 50)], SPEC) is None


def test_render_pair_is_deterministic_and_target_adds_only_ink():
    leg = np.array([[100, 150], [100, 200], [100, 220], [100, 250]], np.int16)
    strokes = [circle(100, 100, 50), leg]
    a = render_pair(strokes, SPEC, np.random.default_rng(3))
    b = render_pair(strokes, SPEC, np.random.default_rng(3))
    assert np.array_equal(a.target, b.target) and np.array_equal(a.condition, b.condition)
    assert set(np.unique(a.condition // 8)) >= {int(0.62 * 255) // 8, 255 // 8}
    # resampling may overshoot slightly at edges; ink never brightens the picture beyond that
    assert (a.target.astype(int) <= a.condition.astype(int) + 16).all()
    assert (a.target < 60).sum() > 0 and (a.condition < 60).sum() == 0


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(4, 8, 3, padding=1)
        self.attn = nn.ModuleDict({"to_q": nn.Linear(8, 8), "other": nn.Linear(8, 8)})

    def forward(self, x):
        h = self.conv_in(x).mean(dim=(2, 3))
        return self.attn["other"](self.attn["to_q"](h))


def test_build_keeps_output_then_checkpoint_round_trips(tmp_path):
    torch.manual_seed(0)
    net = Tiny().requires_grad_(False)
    x, c = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    before = net(x)
    spec = cond_unet.ModelSpec(lora_rank=2, lora_alpha=2, lora_targets=("to_q",), condition_channels=4)
    trainable = cond_unet.build(net, spec)
    assert isinstance(net.attn["to_q"], lora.LoRALinear) and isinstance(net.attn["other"], nn.Linear)
    assert torch.allclose(net(torch.cat([x, c], 1)), before, atol=1e-6)
    with torch.no_grad():
        for p in trainable:
            p.add_(torch.randn_like(p) * 0.1)
    changed = net(torch.cat([x, c], 1))
    assert not torch.allclose(changed, before, atol=1e-4)
    path = cond_unet.save(net, tmp_path / cond_unet.checkpoint_name(7))
    other = Tiny().requires_grad_(False)
    other.load_state_dict(_base_state(net))
    cond_unet.build(other, spec)
    cond_unet.load(other, path)
    assert torch.allclose(other(torch.cat([x, c], 1)), changed, atol=1e-6)
    assert cond_unet.latest_checkpoint(tmp_path) == path


def _base_state(net):
    """Frozen base weights of a built Tiny, in the layout of an unbuilt Tiny."""
    return {
        "conv_in.weight": torch.zeros(8, 4, 3, 3), "conv_in.bias": torch.zeros(8),
        "attn.to_q.weight": net.attn["to_q"].base.weight, "attn.to_q.bias": net.attn["to_q"].base.bias,
        "attn.other.weight": net.attn["other"].weight, "attn.other.bias": net.attn["other"].bias,
    }


def test_load_rejects_mismatched_adapter_keys():
    net = Tiny().requires_grad_(False)
    lora.inject(net, 2, 2, ("to_q",))
    with pytest.raises(ValueError):
        lora.load_adapter_state(net, {"attn.to_q.down": torch.zeros(2, 8)})


def test_ink_extraction_and_composite_order():
    image = torch.ones(3, 8, 8)
    image[:, 2, 2] = 0.05          # ink
    image[:, 5, 5] = 0.62          # shadow gray is not ink
    cover = ink.extract_ink(image, 0.2, 0.42)
    assert cover[0, 2, 2] == 1 and cover[0, 5, 5] == 0 and cover[0, 0, 0] == 0
    shadow = torch.zeros(8, 8)
    shadow[2, 2] = 1
    rgba = torch.zeros(4, 8, 8)
    rgba[:, 0, 0] = torch.tensor([0.5, 0.0, 0.0, 1.0])
    out = ink.composite(cover, shadow, rgba, 0.62, 0.07)
    assert out[0, 2, 2] == pytest.approx(0.07 * 0.62, abs=1e-4)   # ink under the shadow is dimmed
    assert out[:, 0, 0].tolist() == pytest.approx([0.5, 0.0, 0.0])  # object on top
    assert out[0, 7, 7] == pytest.approx(1.0)


def test_render_pair_rejects_sketches_over_the_mark_limits():
    import dataclasses

    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]], float)
    outside = np.array([[110, 10], [150, 10]], float)
    inside = np.array([[20, 50], [80, 50]], float)
    rng = lambda: np.random.default_rng(0)  # noqa: E731
    assert render_pair([square, outside], SPEC, rng()) is not None
    assert render_pair([square, outside], dataclasses.replace(SPEC, max_mark_length=0.01), rng()) is None
    assert render_pair([square, inside], dataclasses.replace(SPEC, max_inside_frac=0.2), rng()) is None
    assert render_pair([square, outside, outside + 5], dataclasses.replace(SPEC, max_marks=1), rng()) is None


class FakeEmbedder:
    """Image embedding = mean colour; subjects 'red' and 'blue' point along those channels."""
    logit_scale = 10.0

    def image_embeddings(self, images):
        e = torch.stack([im.mean(dim=(1, 2)) for im in images])
        return e / e.norm(dim=-1, keepdim=True)

    def text_embeddings(self, texts):
        return torch.stack([torch.tensor([1.0, 0, 0]) if "red" in t else torch.tensor([0, 0, 1.0]) for t in texts])


def test_rank_collects_latest_record_scores_and_orders(tmp_path):
    from shadowgen.shadowink import rank

    sample_dir = tmp_path / "samples" / "run"
    folder = rank.subject_dir(sample_dir, "pear", "red")

    def record(shares):
        return {"stage": "shadowink_sample", "outputs": [str(folder / "s0_raw.png")],
                "metrics": {"object": "pear", "subject": "red", "layers": "layers/pear",
                            "samples": [{"seed": s, "ink_share": v, "ink_on_shadow": 0.0}
                                        for s, v in enumerate(shares)]}}

    other = {"stage": "shadowink_sample", "outputs": [str(tmp_path / "elsewhere" / "pear" / "red" / "s0_raw.png")],
             "metrics": {"object": "pear", "subject": "red", "layers": "layers/pear", "samples": [{"seed": 9, "ink_share": 0, "ink_on_shadow": 0}]}}
    candidates = rank.collect([record([0.5, 0.5]), other, record([0.01, 0.5])], "shadowink_sample", sample_dir)
    assert [(c.seed, c.ink_share) for c in candidates] == [(0, 0.01), (1, 0.5)]

    red, blue = torch.tensor([1.0, 0.1, 0.1]).view(3, 1, 1).expand(3, 4, 4), torch.tensor([0.1, 0.1, 1.0]).view(3, 1, 1).expand(3, 4, 4)
    images = {0: {"composite": blue, "shadow": red, "lines": blue},
              1: {"composite": red, "shadow": blue, "lines": blue}}
    rows = rank.score(FakeEmbedder(), candidates, ["red", "blue"], "a {subject}", lambda c: images[c.seed])
    assert rows[0]["shadow_rank"] == 1 and rows[0]["lines_rank"] == 2 and rows[0]["need_p"] > 0.5
    assert rows[1]["composite_rank"] == 1 and rows[1]["shadow_rank"] == 2 and rows[1]["need_p"] == pytest.approx(0.0)
    assert candidates[0].layers == "layers/pear"
    assert [r["seed"] for r in rank.order(list(reversed(rows)), "shadow_p")] == [0, 1]
    limits = {"min_ink_share": 0.005, "max_ink_share": 0.1}
    assert [rank.keep(r, limits) for r in rows] == [True, False]
