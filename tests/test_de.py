"""Pseudobulk.qc(), library_size(), de() (needs R + limma)."""
import pytest


@pytest.fixture(scope="session")
def pseudobulk_qc(sc_orig):
    return sc_orig.qc(verbose=False, allow_float=True)\
                  .pseudobulk("sample", "cell_type", num_threads=1,
                              verbose=False)\
                  .qc("treatment", verbose=False)


@pytest.fixture(scope="session")
def golden_library_size(pseudobulk_qc):
    return pseudobulk_qc.library_size(num_threads=1)


@pytest.mark.parametrize("num_threads", [1, 2])
def test_library_size(pseudobulk_qc, golden_library_size, num_threads):
    pb = pseudobulk_qc.library_size(num_threads=num_threads)
    assert pb == golden_library_size


# Parse design: each sample is one donor under one treatment (PBS vs cytokine),
# so pseudobulk by sample and contrast stimulation vs control.
@pytest.mark.parametrize("group", [None, "treatment"],
                         ids=["ungrouped", "grouped"])
def test_pseudobulk_qc_library_size_de(sc_orig, require_r, group):
    # de() is single-threaded (no num_threads).
    res = {}
    for num_threads in (1, 2):
        pb = sc_orig.qc(verbose=False, allow_float=True)
        pb = pb.pseudobulk("sample", "cell_type", verbose=False,
                           num_threads=num_threads)
        pb = pb.qc("treatment", verbose=False)\
               .library_size(num_threads=num_threads)
        res[num_threads] = pb.de("~treatment", group=group, verbose=False)
    assert res[1] == res[2]
