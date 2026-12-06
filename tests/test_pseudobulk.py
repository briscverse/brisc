"""pseudobulk()."""
import pytest


@pytest.fixture(scope="session")
def golden_pseudobulk(sc_qc):
    return sc_qc.pseudobulk("donor", "cell_type", num_threads=1, verbose=False)


@pytest.mark.parametrize("csc", [False, True], ids=["csr", "csc"])
@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_pseudobulk(sc_qc, sc_qc_col, sc_qc_csc, sc_qc_col_csc,
                    golden_pseudobulk, csc, qc_column, num_threads):
    sc = (sc_qc_col_csc if csc else sc_qc_col) if qc_column else \
        (sc_qc_csc if csc else sc_qc)
    pb = sc.pseudobulk("donor", "cell_type", num_threads=num_threads,
                       verbose=False)
    assert pb == golden_pseudobulk
