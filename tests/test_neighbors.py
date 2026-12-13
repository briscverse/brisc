"""neighbors() and shared_neighbors()."""
import pytest


# neighbors()

@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_neighbors(sc_pca, sc_pca_col, sc_neighbors, qc_column, num_threads):
    sc = sc_pca_col if qc_column else sc_pca
    sc = sc.neighbors(num_threads=num_threads)
    if qc_column:
        sc = sc.filter_obs("passed_QC").drop_obs("passed_QC")
    assert sc == sc_neighbors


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
