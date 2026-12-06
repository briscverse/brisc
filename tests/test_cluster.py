"""cluster()."""
import pytest


@pytest.fixture(scope="session")
def golden_cluster(sc_snn):
    return sc_snn.cluster()


@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_cluster(sc_snn, sc_snn_col, golden_cluster, qc_column, num_threads):
    sc = sc_snn_col if qc_column else sc_snn
    if num_threads == 1:
        sc = sc.cluster()
    else:  # multi-resolution path; alias cluster_0 -> cluster
        sc = sc.cluster(resolution=[1, 0.9])\
               .rename_obs({"cluster_0": "cluster"})
    if qc_column:
        sc = sc.filter_obs("passed_QC")
    assert sc.obs["cluster"].equals(golden_cluster.obs["cluster"])
