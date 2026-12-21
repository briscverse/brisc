"""cluster()."""
import pytest


@pytest.fixture(scope="session")
def golden_cluster(sc_snn):
    return sc_snn.cluster(num_threads=1, match_parallel=True)


@pytest.mark.parametrize("qc_column", [False, True], ids=["subset", "qc_col"])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_cluster(sc_snn, sc_snn_col, golden_cluster, qc_column, num_threads):
    sc = sc_snn_col if qc_column else sc_snn
    sc = sc.cluster(num_threads=num_threads, match_parallel=num_threads == 1)
    if qc_column:
        sc = sc.filter_obs("passed_QC")
    assert sc.obs["cluster"].equals(golden_cluster.obs["cluster"])


@pytest.mark.parametrize("num_threads", [2, 24])
def test_cluster_multi_resolution(sc_snn, num_threads):
    resolutions = [0.5, 1]
    golden = sc_snn.cluster(
        resolution=resolutions, num_threads=1, match_parallel=True)
    got = sc_snn.cluster(resolution=resolutions, num_threads=num_threads)
    for i in range(len(resolutions)):
        assert got.obs[f"cluster_{i}"].equals(golden.obs[f"cluster_{i}"])
