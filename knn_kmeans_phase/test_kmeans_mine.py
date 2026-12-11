import ast
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).with_name("kmeans_mine.py")


def _load_module_functions():
    """Load only the function (and import) nodes from kmeans_mine.py.

    The file also contains top-level script code (pandas Excel read +
    input()) that would crash/hang if the module were imported normally
    under pytest. We parse the source with ast, keep only the
    function/import nodes, and exec them into an isolated namespace
    instead. The original file is never touched.
    """
    source = MODULE_PATH.read_text()
    tree = ast.parse(source, filename=str(MODULE_PATH))
    tree.body = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom))
    ]
    namespace = {}
    exec(compile(tree, str(MODULE_PATH), "exec"), namespace)
    return namespace


_ns = _load_module_functions()
euclidean_norm = _ns["euclidean_norm"]
nearest_centroid = _ns["nearest_centroid"]
mean = _ns["mean"]
kmeans = _ns["kmeans"]


# ---------- euclidean_norm ----------

def test_euclidean_norm_zero_for_identical_points():
    assert euclidean_norm([1, 2, 3], [1, 2, 3]) == 0


def test_euclidean_norm_known_value():
    assert euclidean_norm([0, 0], [3, 4]) == 5  # classic 3-4-5 triangle


def test_euclidean_norm_symmetric():
    a, b = [1, 5], [4, 9]
    assert euclidean_norm(a, b) == euclidean_norm(b, a)


def test_euclidean_norm_accepts_tuples():
    # the function does list(a)/list(b) internally, so tuples should work too
    assert euclidean_norm((0, 0), (3, 4)) == 5


# ---------- nearest_centroid ----------

def test_nearest_centroid_basic():
    centroids = [[0, 0], [10, 10]]
    assert nearest_centroid([1, 1], centroids) == 0
    assert nearest_centroid([9, 9], centroids) == 1


def test_nearest_centroid_tie_breaks_to_lowest_index():
    centroids = [[0, 0], [2, 0]]
    assert nearest_centroid([1, 0], centroids) == 0  # equidistant from both


def test_nearest_centroid_duplicate_centroids_always_pick_first():
    centroids = [[5, 5], [5, 5], [5, 5]]
    assert nearest_centroid([0, 0], centroids) == 0


# ---------- mean ----------

def test_mean_basic():
    cluster = [[0, 0], [2, 0], [4, 0]]
    assert mean(cluster) == pytest.approx([2.0, 0.0])


def test_mean_single_point_cluster_returns_that_point():
    assert mean([[3, 7]]) == pytest.approx([3.0, 7.0])


def test_mean_duplicate_points_cluster():
    assert mean([[3, 3], [3, 3], [3, 3]]) == pytest.approx([3.0, 3.0])


def test_mean_of_empty_cluster_raises_indexerror():
    # mean() itself still does `cluster[0]` before checking length, so
    # calling it directly on an empty cluster still raises IndexError.
    # kmeans() below no longer calls mean() on an empty cluster (it now
    # checks the length first and falls back to the old centroid), so
    # this codepath is no longer reachable through kmeans() itself --
    # only when calling mean() directly, as here.
    with pytest.raises(IndexError):
        mean([])


# ---------- kmeans (integration) ----------
# Note: kmeans_mine.py's init is `centroids.append(data[i])` for i in
# range(k) -- i.e. it always starts from the FIRST k points of `data`,
# not a random sample. So these tests are fully deterministic and the
# data below is deliberately ordered so the first k points are good
# starting representatives of each group.

def test_kmeans_separates_two_obvious_clusters():
    data = [
        [0, 0], [10, 10],   # one representative of each group first
        [1, 1], [0, 1], [1, 0],
        [10, 9], [9, 10],
    ]
    centroids, clusters = kmeans(data, 2)

    assert len(centroids) == 2
    assert len(clusters) == 2
    assert sum(len(c) for c in clusters) == len(data)
    # the two groups must end up in different clusters
    low_cluster = [c for c in clusters if [0, 0] in c][0]
    high_cluster = [c for c in clusters if [10, 10] in c][0]
    assert low_cluster is not high_cluster
    assert [10, 9] in high_cluster and [1, 1] in low_cluster


def test_kmeans_k_equals_1_returns_mean_of_all_points():
    data = [[0, 0], [2, 0], [0, 2], [2, 2]]
    centroids, clusters = kmeans(data, 1)
    assert centroids[0] == pytest.approx([1.0, 1.0])
    assert clusters[0] == data


def test_kmeans_k_equals_number_of_distinct_points():
    data = [[0, 0], [5, 5], [10, 10]]
    centroids, clusters = kmeans(data, 3)
    assert len(centroids) == 3
    assert sorted(len(c) for c in clusters) == [1, 1, 1]


def test_kmeans_handles_duplicate_points_without_collision():
    # duplicates within a single group are fine as long as the first k
    # points still represent distinct groups
    data = [[1, 1], [9, 9], [1, 1], [1, 1], [9, 9]]
    centroids, clusters = kmeans(data, 2)
    assert len(centroids) == 2
    assert sorted(len(c) for c in clusters) == [2, 3]


def test_kmeans_duplicate_initial_points_no_longer_crashes_on_empty_cluster():
    # FIXED BUG: initialization takes data[0..k-1] with no distinctness
    # check, so when the first k points contain duplicates, two centroids
    # start out identical. nearest_centroid's tie-break always favors the
    # lower index, so on the first iteration every point funnels into
    # cluster 0 and cluster 1 is left empty. This used to crash inside
    # mean([]) with IndexError; kmeans() now detects the empty cluster
    # and keeps its previous centroid instead of recomputing a mean,
    # letting the algorithm keep iterating instead of blowing up.
    data = [[0, 0], [0, 0], [0, 0], [100, 100]]
    centroids, clusters = kmeans(data, 2)  # must not raise

    assert len(centroids) == 2
    assert sum(len(c) for c in clusters) == len(data)
    # it still converges to the sensible split: the outlier alone, and
    # the three duplicates together
    outlier_cluster = [c for c in clusters if [100, 100] in c][0]
    dup_cluster = [c for c in clusters if [0, 0] in c][0]
    assert outlier_cluster == [[100, 100]]
    assert dup_cluster == [[0, 0], [0, 0], [0, 0]]


def test_kmeans_k_greater_than_len_data_raises_valueerror():
    # FIXED BUG: kmeans() now validates k <= len(data) up front and
    # raises a clear ValueError instead of an IndexError from indexing
    # past the end of `data` during initialization.
    with pytest.raises(ValueError):
        kmeans([[0, 0], [1, 1]], 5)


def test_kmeans_is_deterministic_across_runs():
    # no randomness anywhere in this implementation, so two calls with
    # the same input must return identical results
    data = [[0, 0], [10, 10], [1, 1], [11, 9]]
    result1 = kmeans(data, 2)
    result2 = kmeans(data, 2)
    assert result1 == result2
