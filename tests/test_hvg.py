"""hvg()."""
import pytest


@pytest.mark.parametrize("csc", [False, True], ids=["csr", "csc"])
@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_hvg(sc_qc, sc_qc_col, sc_qc_csc, sc_qc_col_csc, sc_hvg, csc,
             qc_column, num_threads):
    sc = (sc_qc_col_csc if csc else sc_qc_col) if qc_column else \
        (sc_qc_csc if csc else sc_qc)
    sc = sc.hvg(num_threads=num_threads)
    assert sc.var.equals(sc_hvg.var)
