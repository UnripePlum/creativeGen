import torch

from shadowgen.hidden.guide import make_pattern, wrap_text
from shadowgen.hidden.score import ReadProbe, ScoreWeights, TextProbe, combine, legibility


def test_legibility_is_high_for_the_pattern_and_low_for_noise():
    pat = make_pattern({"kind": "text", "text": "HELLO", "height_frac": 0.4, "bold": 0.03}, 128)
    assert legibility(pat.expand(3, -1, -1), pat, 32) > 0.95
    noise = torch.rand(3, 128, 128, generator=torch.Generator().manual_seed(0))
    assert abs(legibility(noise, pat, 32)) < 0.3


def test_wrap_text_splits_long_words_into_two_lines():
    assert wrap_text("KAIST", 8) == "KAIST"
    assert wrap_text("HELLO WORLD", 8) == "HELLO\nWORLD"
    assert wrap_text("GENERATIVE", 8) == "GENER\nATIVE"
    two = make_pattern({"kind": "text", "text": "HELLO WORLD", "height_frac": 0.4, "max_line_chars": 8}, 128)
    assert 0.05 < float(two.mean()) < 0.95


class FakeEmbedder:
    logit_scale = 100.0

    def text_embeddings(self, texts):
        return torch.stack([torch.tensor([1.0, 0.0]) if "word" in t or "text" in t else torch.tensor([0.0, 1.0])
                            for t in texts])

    def image_embeddings(self, images):
        return torch.stack([torch.tensor([1.0, 0.0]) if float(im.mean()) > 0.5 else torch.tensor([0.0, 1.0])
                            for im in images])


def test_read_probe_prefers_the_matching_word():
    class WordEmbedder:
        logit_scale = 100.0
        vocab = ["HI", "NO", "YES"]

        def text_embeddings(self, texts):
            return torch.stack([torch.eye(3)[[w in t for w in self.vocab].index(True)] for t in texts])

        def image_embeddings(self, images):
            return torch.stack([torch.eye(3)[int(im.mean() * 2.99)] for im in images])

    probe = ReadProbe(WordEmbedder(), ["the word {word}"], "HI", ["NO", "YES", "hi"])
    p = probe.p_read([torch.zeros(3, 4, 4), torch.ones(3, 4, 4)])
    assert p[0] > 0.99 and p[1] < 0.01


def test_text_probe_and_combine():
    probe = TextProbe(FakeEmbedder(), ["the word {word}"], ["a photo of {scene}"], "HI", "ice")
    p = probe.p_text([torch.ones(3, 8, 8), torch.zeros(3, 8, 8)])
    assert p[0] > 0.99 and p[1] < 0.01
    w = ScoreWeights(1.0, 0.5, 1.0)
    assert combine(0.8, 0.9, 0.1, w) > combine(0.8, 0.9, 0.9, w)
