"""CNN output normalization: off by default, and when on it centers and scales the encoder's features."""

import torch

from robot_rl.modules.cnn import CNN, FeatureNormalization

KW = dict(
    input_dim=(54, 96),
    input_channels=4,
    output_channels=[16, 32, 64],
    kernel_size=3,
    stride=2,
    activation="elu",
    token_attention_heads=4,
    attention_pool_queries=4,
    attention_pool_heads=4,
)


def test_default_is_unchanged() -> None:
    """Without the flag the CNN has the same layers, keys and outputs as before."""
    plain = CNN(**KW)
    assert not any(isinstance(m, FeatureNormalization) for m in plain)
    torch.manual_seed(0)
    a = CNN(**KW)
    torch.manual_seed(0)
    b = CNN(**KW, output_normalization=False)
    assert a.state_dict().keys() == b.state_dict().keys()
    x = torch.rand(8, 4, 54, 96)
    assert torch.equal(a(x), b(x))


def test_features_are_centered_and_scaled() -> None:
    """With the flag the encoder's features come out centered and unit-scale."""
    torch.manual_seed(0)
    net = CNN(**KW, output_normalization=True).train()
    x = torch.rand(512, 4, 54, 96)
    with torch.no_grad():
        for _ in range(5):
            out = net(x)
    assert out.mean(0).abs().max() < 0.05
    assert (out.std(0) - 1).abs().median() < 0.1


def test_eval_mode_keeps_the_statistics() -> None:
    """Eval-mode forwards normalize without moving the running statistics."""
    net = CNN(**KW, output_normalization=True).train()
    with torch.no_grad():
        net(torch.rand(64, 4, 54, 96))
        stats = net[len(net) - 1].mean
        net.eval()
        net(torch.rand(64, 4, 54, 96) * 3)
    assert torch.equal(net[len(net) - 1].mean, stats)


def test_attention_pool_matches_forward() -> None:
    """Pooling a feature map from forward(pool=False) gives forward()'s output."""
    net = CNN(**KW, output_normalization=True).eval()
    x = torch.rand(8, 4, 54, 96)
    with torch.no_grad():
        assert torch.allclose(net.attention_pool(net(x, pool=False)), net(x))


def test_scripts() -> None:
    """The normalized CNN scripts and matches eager mode."""
    net = CNN(**KW, output_normalization=True).eval()
    scripted = torch.jit.script(net)
    x = torch.rand(4, 4, 54, 96)
    with torch.no_grad():
        assert torch.allclose(scripted(x), net(x), atol=1e-5)


def test_statistics_follow_a_shifted_input() -> None:
    """An EMA keeps tracking features whose distribution moves, where a cumulative average would freeze."""
    norm = FeatureNormalization(8, momentum=0.01).train()
    with torch.no_grad():
        for _ in range(3000):
            norm(torch.randn(256, 8))
        for _ in range(1000):
            norm(torch.randn(256, 8) * 3 + 5)
    assert (norm.mean - 5).abs().max() < 0.1
    assert (norm.std - 3).abs().max() < 0.2


def test_first_batch_sets_the_statistics() -> None:
    """The first update sets the running statistics to that batch's."""
    norm = FeatureNormalization(4, momentum=1e-4).train()
    x = torch.randn(1024, 4) * 2 + 3
    with torch.no_grad():
        norm(x)
    assert torch.allclose(norm.mean, x.mean(0), atol=1e-5)


def test_compiled_training_forward_updates_the_statistics() -> None:
    """Under torch.compile the statistic update runs eagerly, so a training forward still moves them."""
    net = CNN(**KW, output_normalization=True).train()
    compiled = torch.compile(net)
    with torch.no_grad():
        compiled(torch.rand(32, 4, 54, 96))
        before = net[len(net) - 1].mean
        compiled(torch.rand(32, 4, 54, 96) + 1.0)
    assert not torch.equal(net[len(net) - 1].mean, before)
