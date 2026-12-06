"""qc_metrics(), qc(), find_doublets(), doublets in/out of qc()."""
import polars as pl
import pytest


# qc_metrics()

@pytest.fixture(scope="session")
def golden_qc_metrics(sc_orig):
    return sc_orig.qc_metrics(num_threads=1, allow_float=True)


@pytest.mark.parametrize("csc", [False, True], ids=["csr", "csc"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_qc_metrics(sc_orig, sc_orig_csc, golden_qc_metrics, csc, num_threads):
    sc = sc_orig_csc if csc else sc_orig
    sc = sc.qc_metrics(num_threads=num_threads, allow_float=True)
    assert sc.obs.equals(golden_qc_metrics.obs)


# qc()

@pytest.mark.parametrize("csc", [False, True], ids=["csr", "csc"])
@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_qc(sc_orig, sc_orig_csc, sc_qc, csc, qc_column, num_threads):
    sc = sc_orig_csc if csc else sc_orig
    sc = sc.qc(remove_doublets=False, num_threads=num_threads,
               allow_float=True, verbose=False, subset=not qc_column)
    if qc_column:
        sc = sc.filter_obs("passed_QC")
    assert sc.obs_names.equals(sc_qc.obs_names)


# find_doublets()

@pytest.fixture(scope="session")
def golden_find_doublets(sc_qc):
    return {
        (bc, frac): sc_qc.find_doublets(batch_column=bc, doublet_fraction=frac,
                                        num_threads=1)
        for bc in (None, "donor")
        for frac in (None, 0.2)
    }


_FIND_DOUBLETS_CASES = [
    (bc, None, csc, qc_col, num_threads)
    for bc in (None, "donor")
    for csc in (False, True)
    for qc_col in (False, True)
    for num_threads in (1, 2)
] + [
    (bc, 0.2, False, qc_col, num_threads)
    for bc in (None, "donor")
    for qc_col in (False, True)
    for num_threads in (1, 2)
]


@pytest.mark.parametrize(
    "batch_column,doublet_fraction,csc,qc_column,num_threads",
    _FIND_DOUBLETS_CASES,
    ids=[f"{bc}-{frac}-{'csc' if csc else 'csr'}-"
         f"{'qc_col' if qc_col else 'subset'}-{num_threads}"
         for bc, frac, csc, qc_col, num_threads in _FIND_DOUBLETS_CASES],
)
def test_find_doublets(sc_qc, sc_qc_col, sc_qc_csc, sc_qc_col_csc,
                       golden_find_doublets, batch_column, doublet_fraction,
                       csc, qc_column, num_threads):
    golden = golden_find_doublets[(batch_column, doublet_fraction)]
    sc = (sc_qc_col_csc if csc else sc_qc_col) if qc_column else \
        (sc_qc_csc if csc else sc_qc)
    sc = sc.find_doublets(batch_column=batch_column,
                          doublet_fraction=doublet_fraction,
                          num_threads=num_threads)
    if qc_column:
        sc = sc.filter_obs("passed_QC")
    assert sc.obs["doublet"].equals(golden.obs["doublet"])
    assert sc.obs["doublet_score"].equals(golden.obs["doublet_score"])


@pytest.mark.parametrize("batch_column,qc_column,num_threads", [
    (None, False, 1),
    ("donor", True, 2),
], ids=["no_batch-subset-1", "donor-qc_col-2"])
def test_find_doublets_no_scores(sc_qc, sc_qc_col, golden_find_doublets,
                                 batch_column, qc_column, num_threads):
    golden = golden_find_doublets[(batch_column, None)]
    sc = sc_qc_col if qc_column else sc_qc
    sc = sc.find_doublets(batch_column=batch_column,
                          doublet_score_column=None,
                          num_threads=num_threads)
    assert "doublet_score" not in sc.obs.columns
    if qc_column:
        sc = sc.filter_obs("passed_QC")
    assert sc.obs["doublet"].equals(golden.obs["doublet"])


# doublet finding inside vs. outside qc()

@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_doublets_inside_vs_outside_qc(sc_orig, qc_column, num_threads):
    a = (sc_orig
         .qc(verbose=False, allow_float=True, subset=not qc_column,
             num_threads=num_threads)
         .find_doublets(batch_column="donor", num_threads=num_threads)
         .filter_obs(~pl.col.doublet))
    b = sc_orig.qc(verbose=False, allow_float=True, remove_doublets=True,
                   batch_column="donor", subset=not qc_column,
                   num_threads=num_threads)
    if qc_column:
        a = a.filter_obs("passed_QC")
        b = b.filter_obs("passed_QC")
    assert a.obs_names.equals(b.obs_names)
