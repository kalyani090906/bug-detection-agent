import pytest

from kmean import (
    assign_clusters,
    euclidean_distance,
    initialize_centroids,
    kmeans,
    update_centroids,
)


# ---------- euclidean_distance ----------

def test_euclidean_distance_zero_for_identical_points():
    assert euclidean_distance([1, 2, 3], [1, 2, 3]) == 0


def test_euclidean_distance_known_value():
    assert euclidean_distance([0, 0], [3, 4]) == 5  # classic 3-4-5 triangle


def test_euclidean_distance_symmetric():
    a, b = [1, 5], [4, 9]
    assert euclidean_distance(a, b) == euclidean_distance(b, a)


# ---------- initialize_centroids ----------

def test_initialize_centroids_returns_k_points_from_data():
    data = [[0, 0], [1, 1], [2, 2], [3, 3]]
    centroids = initialize_centroids(data, 2, seed=1)
    assert len(centroids) == 2
    for c in centroids:
        assert c in data


def test_initialize_centroids_is_deterministic_with_seed():
    data = [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]]
    c1 = initialize_centroids(data, 3, seed=7)
    c2 = initialize_centroids(data, 3, seed=7)
    assert c1 == c2


def test_initialize_centroids_more_clusters_than_points_raises():
    data = [[0, 0], [1, 1]]
    with pytest.raises(ValueError):
        initialize_centroids(data, 5, seed=1)


def test_initialize_centroids_returns_copies_not_aliases():
    data = [[7, 7]]
    centroids = initialize_centroids(data, 1, seed=1)
    centroids[0][0] = 999
    assert data[0] == [7, 7]  # original data must be untouched


# ---------- assign_clusters ----------

def test_assign_clusters_basic():
    data = [[0, 0], [0, 1], [10, 10], [10, 11]]
    centroids = [[0, 0], [10, 10]]
    assert assign_clusters(data, centroids) == [0, 0, 1, 1]


def test_assign_clusters_tie_breaks_to_lowest_index():
    data = [[1, 0]]
    centroids = [[0, 0], [2, 0]]  # equidistant from both
    assert assign_clusters(data, centroids) == [0]


def test_assign_clusters_duplicate_points_get_same_label():
    data = [[5, 5], [5, 5], [5, 5]]
    centroids = [[0, 0], [5, 5]]
    assert assign_clusters(data, centroids) == [1, 1, 1]


# ---------- update_centroids ----------

def test_update_centroids_computes_mean():
    data = [[0, 0], [2, 0], [10, 10]]
    labels = [0, 0, 1]
    new_centroids = update_centroids(data, labels, 2)
    assert new_centroids[0] == pytest.approx([1, 0])
    assert new_centroids[1] == pytest.approx([10, 10])


def test_update_centroids_empty_cluster_returns_none():
    data = [[0, 0], [1, 1]]
    labels = [0, 0]  # nothing assigned to cluster 1
    new_centroids = update_centroids(data, labels, 2)
    assert new_centroids[0] == pytest.approx([0.5, 0.5])
    assert new_centroids[1] is None


def test_update_centroids_all_duplicate_points():
    data = [[3, 3], [3, 3], [3, 3]]
    labels = [0, 0, 0]
    new_centroids = update_centroids(data, labels, 1)
    assert new_centroids[0] == pytest.approx([3, 3])


# ---------- kmeans (integration) ----------

def test_kmeans_separates_two_obvious_clusters():
    data = [
        [1, 2], [2, 1], [1, 1],
        [8, 9], [9, 8], [9, 9],
    ]
    centroids, labels = kmeans(data, 2, seed=42)

    assert len(centroids) == 2
    assert len(labels) == len(data)
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]


def test_kmeans_k_equals_1_returns_mean_of_all_points():
    data = [[0, 0], [2, 0], [0, 2], [2, 2]]
    centroids, labels = kmeans(data, 1, seed=0)
    assert centroids[0] == pytest.approx([1, 1])
    assert labels == [0, 0, 0, 0]


def test_kmeans_k_equals_number_of_points():
    data = [[0, 0], [5, 5], [10, 10]]
    centroids, labels = kmeans(data, 3, seed=3)
    assert len(centroids) == 3
    assert sorted(labels) == [0, 1, 2]


def test_kmeans_handles_duplicate_points():
    data = [[1, 1], [1, 1], [1, 1], [9, 9], [9, 9]]
    centroids, labels = kmeans(data, 2, seed=1)
    assert len(centroids) == 2
    assert len(labels) == 5
    for c in centroids:
        assert c is not None
        assert len(c) == 2


def test_kmeans_all_identical_points_with_k_equal_to_point_count():
    # Every pairwise distance is 0, so the loop must still converge
    # cleanly instead of looping forever or erroring.
    data = [[4, 4], [4, 4], [4, 4]]
    centroids, labels = kmeans(data, 3, seed=1)
    assert len(centroids) == 3
    assert len(labels) == 3


def test_kmeans_survives_empty_clusters_across_many_seeds():
    # A tight group plus a lone outlier, with more clusters than natural
    # groups, makes an empty cluster likely on some iteration for at
    # least a few seeds. kmeans must never crash and must never leave
    # a centroid as None in the result.
    data = [[0, 0], [0, 1], [1, 0], [1, 1], [50, 50]]
    for seed in range(20):
        centroids, labels = kmeans(data, 3, seed=seed)
        assert len(centroids) == 3
        assert all(c is not None for c in centroids)
        assert len(labels) == len(data)


def test_kmeans_is_deterministic_given_seed():
    data = [[1, 2], [2, 1], [8, 9], [9, 8]]
    c1, l1 = kmeans(data, 2, seed=99)
    c2, l2 = kmeans(data, 2, seed=99)
    assert c1 == c2
    assert l1 == l2


def test_kmeans_labels_within_valid_range():
    data = [[1, 2], [2, 1], [8, 9], [9, 8], [15, 15]]
    k = 3
    _, labels = kmeans(data, k, seed=5)
    assert all(0 <= label < k for label in labels)
