import pytest
import torch

from concord.model.sampler import ConcordSampler


def sampler(domains, **kwargs):
    settings = dict(
        batch_size=8, domain_ids=domains, device="cpu", p_intra_knn=0.0, neighborhood=None
    )
    return ConcordSampler(**{**settings, **kwargs})


def test_proportional_order_replacement_and_rng():
    # Noncontiguous domains. The last domain cannot meet min_batch_size.
    domains = torch.tensor([0, 1, 2] * 3 + [0, 1] * 4 + [0] * 12)
    torch.manual_seed(17)
    batches = [batch for batch in sampler(domains)]
    state = torch.get_rng_state()

    torch.manual_seed(17)
    large = torch.where(domains == 0)[0]
    small = torch.where(domains == 1)[0]
    drawn = large[torch.randperm(19)[:16]].reshape(2, 8)
    expected = [sorted(row.tolist()) for row in drawn]
    # The historical sampler draws outside-domain permutations even at p=1.
    torch.randperm(len(domains) - 19)
    short = sorted(set(small[torch.randint(7, (8,))].tolist()))
    if len(short) >= 4:
        expected.append(short)
    torch.randperm(len(domains) - 7)
    torch.randint(3, (8,))
    torch.randperm(len(domains) - 3)
    order = torch.randperm(len(expected))
    assert batches == [expected[i] for i in order]
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize(
    "strategy,coverage,expected",
    [
        ("proportional", None, [2, 4]),
        ("equal", None, [3, 3]),
        ("coverage", {0: 2, 1: 1}, [4, 2]),
    ],
)
def test_domain_allocation(strategy, coverage, expected):
    domains = torch.tensor([0] * 16 + [1] * 32)
    torch.manual_seed(4)
    s = sampler(domains, domain_minibatch_strategy=strategy, domain_coverage=coverage)
    counts = [0, 0]
    for rows in s:
        assert rows == sorted(set(rows))
        assert 4 <= len(rows) <= 8
        (label,) = domains[rows].unique().tolist()
        counts[label] += 1
    assert counts == expected
    assert len(s) == sum(counts)


def test_mixed_domains():
    torch.manual_seed(12)
    domains = torch.arange(32) % 2
    batches = [rows for rows in sampler(domains, p_intra_domain=0.75)]
    assert len(batches) == 4
    for rows in batches:
        assert sorted(torch.bincount(domains[rows]).tolist()) == [2, 6]


def test_knn_draws_from_neighborhood():
    class Blocks:
        def get_knn(self, cores):
            return ((cores[:, None] // 8) * 8 + torch.arange(8)).numpy()

    torch.manual_seed(2)
    domains = torch.arange(32) % 2
    s = sampler(domains, neighborhood=Blocks(), p_intra_knn=1.0, p_intra_domain=0.5)
    batches = [rows for rows in s]
    assert len(batches) == 4
    for rows in batches:
        assert rows[0] % 8 == 0
        assert rows == list(range(rows[0], rows[0] + 8))


def test_length_query_preserves_rng():
    s = ConcordSampler(8, torch.arange(64) % 2, None, p_intra_knn=0, device="cpu")
    before = torch.get_rng_state()
    len(s)
    assert torch.equal(before, torch.get_rng_state())


def test_repeated_length_preview_preserves_the_first_draw():
    def run(preview):
        torch.manual_seed(11)
        s = sampler(torch.tensor([0] * 5 + [1] * 19))
        if preview:
            estimate = len(s)
            assert estimate == len(s)
            assert s.valid_batches is None
        batches = [rows for rows in s]
        if preview:
            assert estimate == len(batches)
        return batches, torch.get_rng_state()

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)
