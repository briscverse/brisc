"""Shared fixtures for the brisc test suite."""
import os
from pathlib import Path
import shutil
import urllib.request
import pytest

_FIXTURE = "Parse_10K_PBMC_cytokines.h5ad"
_HF_REPO = "dashingcell/Parse_10K_PBMC_cytokines"


@pytest.fixture(scope="session")
def data_path():
    # Pull the ~0.15 GB fixture from the public HF dataset (cached under
    # ~/.cache/brisc).
    cache_dir = Path.home() / ".cache" / "brisc"
    dest = cache_dir / _FIXTURE
    if not dest.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{_HF_REPO}/resolve/main/{_FIXTURE}"
        tmp = dest.with_suffix(f".tmp.{os.getpid()}")
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dest)
        finally:
            if tmp.exists():
                tmp.unlink()
    return str(dest)


@pytest.fixture(scope="session")
def sc_orig(data_path):
    from brisc import SingleCell
    return SingleCell(data_path)


@pytest.fixture(scope="session")
def sc_orig_csc(sc_orig):
    return sc_orig.tocsc()


@pytest.fixture(scope="session")
def sc_qc(sc_orig):
    return sc_orig.qc(subset=True, remove_doublets=False, num_threads=1,
                      allow_float=True, verbose=False)


@pytest.fixture(scope="session")
def sc_qc_col(sc_orig):
    return sc_orig.qc(subset=False, remove_doublets=False, num_threads=1,
                      allow_float=True, verbose=False)


@pytest.fixture(scope="session")
def sc_qc_csc(sc_qc):
    return sc_qc.tocsc()


@pytest.fixture(scope="session")
def sc_qc_col_csc(sc_qc_col):
    return sc_qc_col.tocsc()


@pytest.fixture(scope="session")
def sc_hvg(sc_qc):
    return sc_qc.hvg(num_threads=1)


@pytest.fixture(scope="session")
def sc_hvg_col(sc_qc_col):
    return sc_qc_col.hvg(num_threads=1)


@pytest.fixture(scope="session")
def sc_norm(sc_hvg):
    return sc_hvg.normalize(num_threads=1)


@pytest.fixture(scope="session")
def sc_norm_col(sc_hvg_col):
    return sc_hvg_col.normalize(num_threads=1)


@pytest.fixture(scope="session")
def sc_norm_csc(sc_norm):
    return sc_norm.tocsc()


@pytest.fixture(scope="session")
def sc_norm_col_csc(sc_norm_col):
    return sc_norm_col.tocsc()


@pytest.fixture(scope="session")
def sc_pca(sc_norm):
    return sc_norm.pca(num_threads=1, match_parallel=True)


@pytest.fixture(scope="session")
def sc_pca_col(sc_norm_col):
    return sc_norm_col.pca(num_threads=1, match_parallel=True)


@pytest.fixture(scope="session")
def sc_neighbors(sc_pca):
    return sc_pca.neighbors(num_threads=1)


@pytest.fixture(scope="session")
def sc_neighbors_col(sc_pca_col):
    return sc_pca_col.neighbors(num_threads=1)


@pytest.fixture(scope="session")
def sc_snn(sc_neighbors):
    return sc_neighbors.shared_neighbors(num_threads=1)


@pytest.fixture(scope="session")
def sc_snn_col(sc_neighbors_col):
    return sc_neighbors_col.shared_neighbors(num_threads=1)


@pytest.fixture(scope="session")
def require_r():
    # R is installed in CI, so a broken ryp/limma should fail loudly, not skip.
    if shutil.which("R") is None and shutil.which("Rscript") is None:
        pytest.skip("R not installed")
    import ryp
    ryp.r("suppressMessages(library(limma))")
    return True
