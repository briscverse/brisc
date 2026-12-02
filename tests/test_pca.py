"""pca()."""
import numpy as np
import pytest

PCA_KWARGS = {"center": dict(scale=False), "scale": dict(scale=True),
              "clip": dict(scale=True, max_value=10)}


@pytest.fixture(scope="session")
def golden_pca(sc_orig):
    sc = sc_orig.qc(subset=True, allow_float=True, verbose=False)\
                .hvg().normalize()
    return {mode: sc.pca(**kwargs, num_threads=1, match_parallel=True)
            for mode, kwargs in PCA_KWARGS.items()}


@pytest.mark.parametrize("csc", [False, True], ids=["csr", "csc"])
@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
@pytest.mark.parametrize("mode", list(PCA_KWARGS))
def test_pca(sc_orig, golden_pca, csc, qc_column, num_threads, mode):
    sc = sc_orig.qc(allow_float=True, verbose=False, subset=not qc_column)\
                .hvg().normalize()
    if csc:
        sc = sc.tocsc()
    sc = sc.pca(**PCA_KWARGS[mode], num_threads=num_threads,
                match_parallel=num_threads == 1)
    if qc_column:
        sc = sc.filter_obs("passed_QC")
    if csc:
        sc = sc.tocsr()
    assert np.array_equal(sc.obsm["pca"], golden_pca[mode].obsm["pca"])


def test_pca_max_value(golden_pca):
    # The PCs with `max_value` are those of the dense scaled, clipped matrix
    sc = golden_pca["clip"]
    X = sc.X[:, sc.var["highly_variable"].to_numpy()].toarray()\
        .astype(np.float64)
    Z = np.clip((X - X.mean(axis=0)) / X.std(axis=0, ddof=1), -10, 10)
    assert (Z == 10).any()
    Z -= Z.mean(axis=0)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    for PC, reference in zip(sc.obsm["pca"].T, (U * S).T):
        assert abs(np.corrcoef(PC, reference)[0, 1]) > 0.999
    assert not np.allclose(sc.obsm["pca"], golden_pca["scale"].obsm["pca"])


def test_pca_max_value_requires_scale(golden_pca):
    with pytest.raises(ValueError, match="max_value"):
        golden_pca["scale"].pca(scale=False, max_value=10, overwrite=True)
