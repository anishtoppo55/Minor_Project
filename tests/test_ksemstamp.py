import numpy as np
import pytest

from semwm.common.config import OFFICIAL_C4_CENTROIDS, KSemStampConfig
from semwm.core import detect_from_embeddings
from semwm.ksemstamp import KMeansPartition, cosine_distance, fit_kmeans, load_centers, save_centers


def blobs(k=8, per=40, dim=16, seed=0, noise=0.15):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((k, dim))
    pts = np.concatenate([c + noise * rng.standard_normal((per, dim)) for c in centers])
    return centers, pts


def test_fit_recovers_well_separated_clusters():
    centers, pts = blobs()
    fitted = fit_kmeans(pts, k=8, seed=0)
    d = cosine_distance(centers, fitted)
    assert (d.min(axis=1) < 0.05).all()          # every true centre has a fitted centroid close by
    assert np.allclose(np.linalg.norm(fitted, axis=1), 1.0, atol=1e-5)


def test_fit_needs_enough_points():
    with pytest.raises(ValueError):
        fit_kmeans(np.ones((3, 4)), k=8)


def test_assignment_is_reproducible_and_matches_nearest():
    centers, pts = blobs()
    p = KMeansPartition(centers, KSemStampConfig(secret_key="k"))
    s = p.states(pts)
    assert s.tolist() == p.states(pts).tolist()
    assert (s == np.repeat(np.arange(8), 40)).mean() > 0.95


def test_margin_uses_gap_between_two_nearest_centroids():
    centers = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]] * 2) + 0.0
    centers = np.concatenate([centers[:4], centers[:4] * 1.0 + 1e-3])  # duplicates -> ambiguous
    p = KMeansPartition(centers, KSemStampConfig(k=8, margin=0.01))
    on_boundary = np.array([[1.0, 1.0]])           # equally close to two centroids
    clear = np.array([[1.0, 0.0]])
    assert not p.margin_ok(on_boundary)[0]


def test_valid_clusters_deterministic_sized_and_key_dependent():
    centers, _ = blobs()
    a = KMeansPartition(centers, KSemStampConfig(secret_key="a"))
    assert all(len(a.valid_states(i)) == 2 for i in range(8))
    assert [a.valid_states(i) for i in range(8)] == [KMeansPartition(centers, KSemStampConfig(secret_key="a")).valid_states(i) for i in range(8)]
    assert [a.valid_states(i) for i in range(8)] != [KMeansPartition(centers, KSemStampConfig(secret_key="b")).valid_states(i) for i in range(8)]


def test_centers_shape_must_match_k():
    with pytest.raises(ValueError):
        KMeansPartition(np.ones((5, 4)), KSemStampConfig(k=8))


def test_centroid_save_load_roundtrip(tmp_path):
    centers, _ = blobs()
    save_centers(centers, tmp_path / "c.npy")
    np.testing.assert_allclose(load_centers(tmp_path / "c.npy"), centers.astype(np.float32))


def test_detection_on_constructed_chain():
    centers, pts = blobs(per=200)
    p = KMeansPartition(centers, KSemStampConfig(secret_key="k"))
    states = p.states(pts)
    rng = np.random.default_rng(0)
    chain = [pts[0]]
    prev = states[0]
    while len(chain) < 12:
        i = int(rng.integers(len(pts)))
        if states[i] in p.valid_states(prev) and p.margin_ok(pts[i:i + 1])[0]:
            chain.append(pts[i]); prev = states[i]
    r = detect_from_embeddings(np.stack(chain), p)
    assert r["valid_transitions"] == 11 and r["detected"]


@pytest.mark.skipif(not OFFICIAL_C4_CENTROIDS.exists(), reason="official centroids not cloned")
def test_official_c4_centroids_load():
    c = load_centers(OFFICIAL_C4_CENTROIDS)
    assert c.shape == (8, 768) and np.isfinite(c).all()
