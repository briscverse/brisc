"""neighbors() and shared_neighbors()."""
import pytest


# neighbors()

@pytest.fixture(scope="session")
def golden_neighbors(sc_pca, sc_neighbors):
    return {
        False: sc_neighbors,
        True: sc_pca.neighbors(num_threads=1, kmeans_barbar=True),
    }


@pytest.mark.parametrize("kmeans_barbar", [False, True],
                         ids=["random_init", "kmeans_barbar_init"])
@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_neighbors(sc_pca, sc_pca_col, golden_neighbors, kmeans_barbar,
                   qc_column, num_threads):
    sc = sc_pca_col if qc_column else sc_pca
    sc = sc.neighbors(num_threads=num_threads, kmeans_barbar=kmeans_barbar)
    if qc_column:
        sc = sc.filter_obs("passed_QC").drop_obs("passed_QC")
    assert sc == golden_neighbors[kmeans_barbar]


# shared_neighbors()

@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_shared_neighbors(sc_neighbors, sc_neighbors_col, sc_snn, qc_column,
                          num_threads):
    sc = sc_neighbors_col if qc_column else sc_neighbors
    sc = sc.shared_neighbors(num_threads=num_threads)
    if qc_column:
        sc = sc.filter_obs("passed_QC").drop_obs("passed_QC")
    assert sc == sc_snn
