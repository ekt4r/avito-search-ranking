"""Deterministic fixtures for experiment 40 cross-token features."""
import numpy as np
import polars as pl
from scipy import sparse

from ranking.pairwise_query_title import pairwise_matrix
from ranking.pairwise_query_title_cross import (
    CROSS_FEATURES, augment_pairwise_matrix, canonical_csr_sha256,
    cross_item_matrix, cross_pairwise_matrix, item_cross_features,
    make_cross_hasher,
)


def run():
    assert item_cross_features('а б', 'а б') == {
        'qx_t:а|б': 1.0, 'qx_t:б|а': 1.0,
    }
    assert item_cross_features('red [скрыто] phone', 'red phone case') == {
        'qx_t:red|phone': 1.0,
        'qx_t:red|case': 1.0,
        'qx_t:phone|red': 1.0,
        'qx_t:phone|case': 1.0,
    }

    hasher = make_cross_hasher()
    assert hasher.n_features == CROSS_FEATURES == 2 ** 18
    assert hasher.alternate_sign is False
    assert hasher.dtype == np.float32

    # Sol's oracle confirms these distinct feature keys collide at this bucket;
    # the unsigned hasher must sum them rather than cancel or deduplicate them.
    collision_rows = pl.DataFrame({
        'query': ['как'], 'title': ['term530 term775'],
    })
    collision, incidence = cross_item_matrix(collision_rows, hasher=hasher, batch_size=1)
    assert incidence == 2
    assert collision[0, 224238] == 2.0
    assert collision.nnz == 1

    frame = pl.DataFrame({
        'search_id': ['s', 's'], 'item_id': ['a', 'b'],
        'query': ['а б', 'а б'], 'title': ['а б', 'а'],
        'target': [3, 0],
    })
    base, zero, keep = pairwise_matrix(frame, np.asarray([0]), np.asarray([1]))
    assert zero == 0 and keep.tolist() == [True]
    cross, info = cross_pairwise_matrix(
        frame, np.asarray([0]), np.asarray([1]), hasher=hasher, batch_size=1,
    )
    assert cross.shape == (2, CROSS_FEATURES)
    assert info['pairs_with_nonzero_cross'] == 1
    assert info['raw_cross_incidence_unique_rows'] == 3
    np.testing.assert_allclose((cross[0] + cross[1]).toarray(), 0)
    augmented = augment_pairwise_matrix(base, cross)
    assert augmented.shape == (2, 2 ** 19)
    assert augmented.dtype == np.float32
    np.testing.assert_allclose((augmented[0] + augmented[1]).toarray(), 0)

    # CSR audit canonicalizes a copy and is deterministic without mutating input.
    unsorted = sparse.csr_matrix(
        (np.asarray([1, 2], dtype=np.float32),
         np.asarray([1, 0], dtype=np.int32), np.asarray([0, 2], dtype=np.int32)),
        shape=(1, 3),
    )
    before = unsorted.indices.copy()
    first = canonical_csr_sha256(unsorted)
    assert first == canonical_csr_sha256(unsorted)
    np.testing.assert_array_equal(unsorted.indices, before)
    print('pairwise query/title cross fixtures passed')


if __name__ == '__main__':
    run()
