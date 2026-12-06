"""pca()."""
import numpy as np
import pytest


@pytest.fixture(scope="session")
def golden_pca(sc_norm, sc_pca):
    return {
        False: sc_norm.pca(scale=False, num_threads=1, match_parallel=True),
        True: sc_pca,
    }


@pytest.mark.parametrize("csc", [False, True], ids=["csr", "csc"])
@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
@pytest.mark.parametrize("scale", [False, True], ids=["center", "scale"])
def test_pca(sc_norm, sc_norm_col, sc_norm_csc, sc_norm_col_csc, golden_pca,
             csc, qc_column, num_threads, scale):
    sc = (sc_norm_col_csc if csc else sc_norm_col) if qc_column else \
        (sc_norm_csc if csc else sc_norm)
    sc = sc.pca(scale=scale, num_threads=num_threads,
                match_parallel=num_threads == 1)
    if qc_column:
        sc = sc.filter_obs("passed_QC")
    assert np.array_equal(sc.obsm["pca"], golden_pca[scale].obsm["pca"])
