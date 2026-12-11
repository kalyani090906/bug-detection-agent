import ast
from pathlib import Path

import pandas as pd
import pytest

MODULE_PATH = Path(__file__).with_name("knn_mine.py")


def _load_module_members():
    """Load only the defs (and the SORT_FUNCTIONS dict they depend on)
    from knn_mine.py.

    The bottom of the file is driver script code: it does
    pd.read_csv("Lab-05/eeg_features.csv") and builds X/y from it. That
    file doesn't exist in this project, so a plain `import knn_mine`
    would crash before any function became importable. Instead we parse
    the source with ast, keep only function/class/import nodes plus the
    module-level `SORT_FUNCTIONS = {...}` assignment (which
    sort_by_distance depends on as a global), and exec those into an
    isolated namespace. The original file is never modified.
    """
    source = MODULE_PATH.read_text()
    tree = ast.parse(source, filename=str(MODULE_PATH))

    def keep(node):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            return True
        if isinstance(node, ast.Assign) and all(
            isinstance(t, ast.Name) and t.id == "SORT_FUNCTIONS" for t in node.targets
        ):
            return True
        return False

    tree.body = [node for node in tree.body if keep(node)]
    namespace = {}
    exec(compile(tree, str(MODULE_PATH), "exec"), namespace)
    return namespace


_ns = _load_module_members()
encode_if_categorical = _ns["encode_if_categorical"]
impute_column = _ns["impute_column"]
minkowski_distance = _ns["minkowski_distance"]
bubble_sort = _ns["bubble_sort"]
merge_sort = _ns["merge_sort"]
quick_sort = _ns["quick_sort"]
sort_by_distance = _ns["sort_by_distance"]
get_k_neighbors = _ns["get_k_neighbors"]
majority_vote = _ns["majority_vote"]
weighted_vote = _ns["weighted_vote"]
MyKNN = _ns["MyKNN"]
MyWeightedKNN = _ns["MyWeightedKNN"]


# ---------- encode_if_categorical ----------

def test_encode_if_categorical_leaves_numeric_column_unchanged():
    df = pd.DataFrame({"c": [1, 2, 3]})
    assert encode_if_categorical(df, "c").tolist() == [1, 2, 3]


def test_encode_if_categorical_maps_object_dtype_column_by_first_appearance():
    # A genuinely mixed-type column is one of the few things pandas still
    # stores as numpy `object` dtype (see bug note below).
    df = pd.DataFrame({"c": ["cat", 1, "dog", "cat", "dog"]})
    assert df["c"].dtype == object
    encoded = encode_if_categorical(df, "c")
    # first-appearance order: "cat" -> 0, then 1 -> 1, then "dog" -> 2
    assert encoded.tolist() == [0, 1, 2, 0, 2]


def test_encode_if_categorical_encodes_plain_string_columns_on_pandas3():
    # FIXED BUG (environment-dependent): pandas >= 2's "future" string
    # handling (default in pandas 3.x, installed here) gives plain
    # Python-string columns dtype `str`, not numpy `object`, so the old
    # `dtype == object`-only check silently skipped them. The check now
    # also accepts pd.api.types.is_string_dtype(...), which covers both
    # the legacy object dtype and the new default string dtype (and, as
    # a bonus, pandas' `category` dtype).
    df = pd.DataFrame({"c": ["cat", "dog", "cat", "fox"]})
    assert df["c"].dtype != object  # confirms the precondition on this pandas version
    result = encode_if_categorical(df, "c")
    assert result.tolist() == [0, 1, 0, 2]  # now actually encoded


def test_encode_if_categorical_encodes_category_dtype_column():
    df = pd.DataFrame({"c": pd.Categorical(["cat", "dog", "cat"])})
    assert encode_if_categorical(df, "c").tolist() == [0, 1, 0]


# ---------- impute_column ----------

def test_impute_column_mean():
    s = pd.Series([1.0, None, 3.0, None])
    assert impute_column(s, "mean").tolist() == pytest.approx([1.0, 2.0, 3.0, 2.0])


def test_impute_column_median():
    s = pd.Series([1.0, None, 3.0, 100.0])
    # median of the non-null values [1.0, 3.0, 100.0] is 3.0
    assert impute_column(s, "median").tolist()[1] == pytest.approx(3.0)


def test_impute_column_mode():
    s = pd.Series([1.0, 1.0, None, 2.0])
    assert impute_column(s, "mode").tolist() == pytest.approx([1.0, 1.0, 1.0, 2.0])


def test_impute_column_does_not_mutate_original():
    s = pd.Series([1.0, None, 3.0])
    impute_column(s, "mean")
    assert s.isna().sum() == 1  # original untouched, only the copy was filled


def test_impute_column_invalid_method_raises_valueerror():
    s = pd.Series([1.0, None, 3.0])
    with pytest.raises(ValueError):
        impute_column(s, "bogus")


# ---------- minkowski_distance ----------

def test_minkowski_distance_euclidean_p2():
    assert minkowski_distance([0, 0], [3, 4], 2) == 5.0


def test_minkowski_distance_manhattan_p1():
    assert minkowski_distance([0, 0], [3, 4], 1) == 7.0


def test_minkowski_distance_zero_for_identical_points():
    assert minkowski_distance([2, 2, 2], [2, 2, 2], 2) == 0


def test_minkowski_distance_zero_for_duplicate_points_any_p():
    for p in (1, 2, 3):
        assert minkowski_distance([5, 5], [5, 5], p) == 0


# ---------- sorting algorithms ----------

TIED_DISTANCE_ITEMS = [(2, "a"), (1, "b"), (2, "c"), (1, "d")]
EXPECTED_STABLE_SORT = [(1, "b"), (1, "d"), (2, "a"), (2, "c")]


@pytest.mark.parametrize("sort_fn", [bubble_sort, merge_sort, quick_sort])
def test_sort_functions_order_by_distance_ascending(sort_fn):
    assert sort_fn(TIED_DISTANCE_ITEMS) == EXPECTED_STABLE_SORT


@pytest.mark.parametrize("sort_fn", [bubble_sort, merge_sort, quick_sort])
def test_sort_functions_are_stable_on_duplicate_distances(sort_fn):
    # ties (duplicate distances) must preserve original relative order,
    # since that's what later gives majority_vote/weighted_vote a
    # well-defined "nearest among tied" answer
    result = sort_fn(TIED_DISTANCE_ITEMS)
    assert result == EXPECTED_STABLE_SORT


def test_sort_functions_handle_empty_and_single_item_lists():
    for sort_fn in (bubble_sort, merge_sort, quick_sort):
        assert sort_fn([]) == []
        assert sort_fn([(1, "a")]) == [(1, "a")]


def test_sort_by_distance_dispatches_to_named_algorithm():
    assert sort_by_distance(TIED_DISTANCE_ITEMS, "bubble") == EXPECTED_STABLE_SORT
    assert sort_by_distance(TIED_DISTANCE_ITEMS, "merge") == EXPECTED_STABLE_SORT
    assert sort_by_distance(TIED_DISTANCE_ITEMS, "quick") == EXPECTED_STABLE_SORT


def test_sort_by_distance_invalid_algorithm_raises_valueerror():
    with pytest.raises(ValueError):
        sort_by_distance(TIED_DISTANCE_ITEMS, "shell")


# ---------- get_k_neighbors ----------

def test_get_k_neighbors_basic_slice():
    pairs = [(1, "a"), (2, "b"), (3, "c")]
    assert get_k_neighbors(pairs, 2) == [(1, "a"), (2, "b")]


def test_get_k_neighbors_k_larger_than_available_returns_all():
    pairs = [(1, "a"), (2, "b")]
    assert get_k_neighbors(pairs, 5) == pairs


def test_get_k_neighbors_k_zero_returns_empty():
    pairs = [(1, "a"), (2, "b")]
    assert get_k_neighbors(pairs, 0) == []


# ---------- majority_vote ----------

def test_majority_vote_clear_majority():
    neighbors = [(1.0, "A"), (2.0, "A"), (3.0, "B")]
    assert majority_vote(neighbors) == "A"


def test_majority_vote_tie_breaks_to_nearest_among_tied_classes():
    # A: 2 votes (dist 2, 4), B: 2 votes (dist 1, 3) -> tie, but B has the
    # closer neighbor overall, so it should win the tie-break.
    neighbors = [(1.0, "B"), (2.0, "A"), (3.0, "B"), (4.0, "A")]
    assert majority_vote(neighbors) == "B"


def test_majority_vote_duplicate_points_same_label_reinforce_it():
    neighbors = [(0.0, "A"), (0.0, "A"), (5.0, "B")]
    assert majority_vote(neighbors) == "A"


def test_majority_vote_empty_neighbors_raises_clear_valueerror():
    # FIXED: zero neighbors (e.g. an empty training set) used to blow up
    # deep inside with the opaque "max() arg is an empty sequence" from
    # max(votes.values()) on an empty dict. It now fails fast with an
    # explicit, purpose-written message instead.
    with pytest.raises(ValueError, match="cannot vote with zero neighbors"):
        majority_vote([])


# ---------- weighted_vote ----------

def test_weighted_vote_close_point_can_outweigh_more_numerous_far_points():
    # one exact match (distance 0) for "A" vs three far "B"s that would
    # win a plain majority vote (3 vs 1).
    neighbors = [(0.0, "A"), (10.0, "B"), (10.0, "B"), (10.0, "B")]
    assert majority_vote(neighbors) == "B"       # plain majority favors B
    assert weighted_vote(neighbors) == "A"       # distance weighting flips it to A


def test_weighted_vote_duplicate_zero_distance_points_do_not_crash():
    neighbors = [(0.0, "A"), (0.0, "A"), (0.0, "B")]
    assert weighted_vote(neighbors) == "A"


def test_weighted_vote_empty_neighbors_raises_clear_valueerror():
    # FIXED: same clear-error treatment as majority_vote([]) above.
    with pytest.raises(ValueError, match="cannot vote with zero neighbors"):
        weighted_vote([])


# ---------- MyKNN ----------

def _toy_dataset():
    X = [[0, 0], [0, 1], [1, 0], [10, 10], [10, 9], [9, 10]]
    y = ["A", "A", "A", "B", "B", "B"]
    return X, y


def test_myknn_predicts_obvious_classes():
    X, y = _toy_dataset()
    model = MyKNN(k=3)
    model.fit(X, y)
    assert model.predict([[0.5, 0.5], [9.5, 9.5]]) == ["A", "B"]


def test_myknn_score_is_fraction_correct():
    X, y = _toy_dataset()
    model = MyKNN(k=3)
    model.fit(X, y)
    assert model.score([[0.5, 0.5], [9.5, 9.5]], ["A", "B"]) == 1.0
    assert model.score([[0.5, 0.5], [9.5, 9.5]], ["A", "A"]) == pytest.approx(0.5)


def test_myknn_handles_duplicate_training_points():
    X = [[0, 0], [0, 0], [0, 0], [10, 10]]
    y = ["A", "A", "A", "B"]
    model = MyKNN(k=3)
    model.fit(X, y)
    assert model.predict([[0, 0]]) == ["A"]


def test_myknn_k_larger_than_training_set_still_predicts():
    X = [[0, 0], [10, 10]]
    y = ["A", "B"]
    model = MyKNN(k=10)  # more than len(X)
    model.fit(X, y)
    assert model.predict([[0, 0]]) == ["A"]


def test_myknn_predict_on_empty_training_set_raises_clear_valueerror():
    # Predicting with no training data at all propagates majority_vote's
    # now-clear error instead of the old opaque max()-on-empty-dict one.
    model = MyKNN(k=3)
    model.fit([], [])
    with pytest.raises(ValueError, match="cannot vote with zero neighbors"):
        model.predict([[0, 0]])


# ---------- MyWeightedKNN ----------

def test_myweightedknn_predicts_obvious_classes_like_myknn():
    X, y = _toy_dataset()
    model = MyWeightedKNN(k=3)
    model.fit(X, y)
    assert model.predict([[0.5, 0.5], [9.5, 9.5]]) == ["A", "B"]


def test_myweightedknn_can_disagree_with_myknn_on_near_duplicate_outlier():
    # same setup as test_weighted_vote_close_point_can_outweigh..., but
    # exercised through the full model to show the two classifiers can
    # legitimately produce different predictions for the same query point.
    X = [[0, 0], [10, 10], [10, 10], [10, 10]]
    y = ["A", "B", "B", "B"]
    plain = MyKNN(k=4)
    weighted = MyWeightedKNN(k=4)
    plain.fit(X, y)
    weighted.fit(X, y)

    query = [[0, 0]]  # exact match to the single "A" point
    assert plain.predict(query) == ["B"]
    assert weighted.predict(query) == ["A"]
