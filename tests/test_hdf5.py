"""Tests for brisc's standalone HDF5 reader and writer."""

import numpy as np
import os
import polars as pl
import pytest
from brisc import SingleCell
from brisc.sparse import csc_array, csr_array
from brisc.utils import import_cython
import_cython({'hdf5': 'HDF5File'})


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('extension', ['h5ad', 'h5Seurat', 'h5'])
def test_roundtrip(sc_orig, sc_orig_csc, extension, tmp_path, monkeypatch):
    """Save and reload each type of HDF5 file, with 1 and several threads."""
    # Test 4 threads even on machines with fewer cores, where `num_threads`
    # would otherwise exceed `os.cpu_count()`
    cpu_count = os.cpu_count()
    monkeypatch.setattr(os, 'cpu_count', lambda: max(cpu_count, 4))
    if extension == 'h5':
        names = sc_orig.var_names
        sc_orig_csc = SingleCell(
            X=sc_orig_csc.X, obs=pl.DataFrame({'barcodes': sc_orig.obs_names}),
            var=pl.DataFrame({'name': names, 'id': names}).with_columns(
                feature_type=pl.lit('Gene Expression'), genome=pl.lit('hg38')))
    for num_threads in 1, 4:
        path = tmp_path / f'{num_threads}.{extension}'
        # `.h5Seurat` and `.h5` files are always CSR
        sc = sc_orig if extension == 'h5ad' else sc_orig_csc
        sc.save(path, num_threads=num_threads)
        loaded = SingleCell(path, num_threads=num_threads)
        assert loaded.X.equals(sc_orig.X)
        assert loaded.X.indices.dtype == np.uint16
        if extension == 'h5ad':
            loaded.num_threads = sc_orig.num_threads
            assert loaded == sc_orig


def test_convert_indices(sc_orig, tmp_path):
    """Expand and shrink the indices of `X`, `obsp` and `varp`."""
    h5py = pytest.importorskip('h5py')

    def identity(array_type, n):
        return array_type((np.ones(n), np.arange(n, dtype=np.int32),
                           np.arange(n + 1, dtype=np.int32)), shape=(n, n))

    def dtypes(sc):
        return {array.indices.dtype.name for array in (
            sc.X, sc.obsp['graph'], sc.varp['graph'])}

    num_cells, num_genes = sc_orig.shape
    shrunk = SingleCell(
        X=sc_orig.X, obs=sc_orig.obs, var=sc_orig.var,
        obsp={'graph': identity(csr_array, num_cells)},
        varp={'graph': identity(csc_array, num_genes)})\
        .shrink_indices()
    expanded = shrunk.expand_indices()
    assert dtypes(shrunk) == {'uint16'}
    assert dtypes(expanded) == {'int32'}
    assert dtypes(shrunk.copy(deep=True, expand_indices=True)) == {'int32'}
    assert dtypes(expanded.copy(deep=True, shrink_indices=True)) == {'uint16'}

    # `indices` are never saved as `uint16`. When loading with
    # `shrink_indices=False`, they are converted to the data type of `indptr`.
    path = tmp_path / 'test.h5ad'
    shrunk.save(path)
    with h5py.File(path, 'r+') as f:
        for group in f['X'], f['obsp/graph'], f['varp/graph']:
            assert group['indices'].dtype == np.int32
            indptr = group.pop('indptr')[:]
            group['indptr'] = indptr.astype(np.int64)
    for shrink_indices, dtype in (True, 'uint16'), (False, 'int64'):
        loaded = SingleCell(path, shrink_indices=shrink_indices)
        assert dtypes(loaded) == {dtype}
        assert loaded == shrunk

    # Do this last, since when anndata is not installed it skips the rest of
    # the test
    pytest.importorskip('anndata')
    with pytest.raises(TypeError, match='expand_indices'):
        shrunk.to_scanpy()
    assert SingleCell(expanded.to_scanpy()) == shrunk


@pytest.mark.parametrize('libver', ['earliest', 'latest'])
def test_read_hdf5(libver, tmp_path):
    """Compare with h5py on each type of layout, link and attribute."""
    h5py = pytest.importorskip('h5py')
    path = tmp_path / 'test.h5'
    array = np.random.default_rng(0).integers(1000, size=(200_001, 3))
    gzip = {'compression': 'gzip', 'chunks': (1000, 3)}
    with h5py.File(path, 'w', libver=libver) as f:
        for i, options in enumerate((
                {}, {'chunks': (1000, 3)}, {'chunks': (1000, 2)},
                {'chunks': (150_000, 3), 'shuffle': True}, gzip,
                gzip | {'shuffle': True, 'fletcher32': True},
                gzip | {'compression': 'lzf'}, gzip | {'chunks': array.shape},
                gzip | {'chunks': (100, 3)}, gzip | {'maxshape': (None, 3)},
                gzip | {'maxshape': (None, None), 'chunks': (999, 2)})):
            f.create_dataset(f'{i}', data=array, **options)
        f.create_dataset('sparse', shape=array.shape, dtype=int, fillvalue=7,
                         **gzip)
        f['sparse'][5000:7500] = 1
        f.create_dataset('strings', data=[f'string {i}' for i in range(9999)],
                         chunks=(500,), compression='gzip')
        f['group/soft'] = h5py.SoftLink('/0')
        f.attrs.update({f'{i}': np.arange(i) for i in range(1, 30)})
        f.attrs['reference'] = f['1'].ref
    with h5py.File(path) as f, HDF5File(path) as g:
        # Datasets can be opened by reference, as in older AnnData files
        names = [name for name in f if name != 'group'] + \
            ['group/soft', g[g.attrs['reference']].name]
        for num_threads in 1, 4:
            result = g.read_datasets_parallel(names, num_cells=100,
                                              num_threads=num_threads)
            for name in names[:-1]:
                expected = f[name][:]
                if name == 'strings':
                    expected = expected.astype('U')
                assert np.array_equal(result[g[name].name], expected), name
            assert np.array_equal(result[names[-1]], array)
        for i in range(1, 30):
            assert np.array_equal(g.attrs[f'{i}'], np.arange(i))


def test_decompression(tmp_path):
    """Compare with h5py on gzipped integers with a wide range of sizes."""
    h5py = pytest.importorskip('h5py')
    path = tmp_path / 'test.h5'
    rng = np.random.default_rng(0)
    with h5py.File(path, 'w') as f:
        for i in range(2000):
            array = rng.integers(2 ** rng.integers(1, 25),
                                 size=rng.integers(1, 2000),
                                 dtype=rng.choice(['int32', 'int64']))
            if i % 2:
                array.sort()
            f.create_dataset(f'{i}', data=array, chunks=array.shape,
                             compression=int(rng.integers(1, 10)))
    with h5py.File(path) as f, HDF5File(path) as g:
        for name in f:
            assert np.array_equal(g[name][:], f[name][:]), name


def test_corrupted_hdf5(tmp_path):
    """Corrupted files should give Python errors rather than crashes."""
    path = tmp_path / 'test.h5'
    h5py = pytest.importorskip('h5py')
    with h5py.File(path, 'w', libver='latest') as f:
        for i, maxshape in enumerate((None, (None, 9), (None, None))):
            f.create_dataset(f'{i}', data=np.arange(81).reshape(9, 9),
                             chunks=(4, 2), maxshape=maxshape,
                             compression='gzip', shuffle=True)
        f['strings'] = [f'string {i}' for i in range(100)]
    original = np.fromfile(path, dtype=np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(200):
        corrupted = original.copy()
        corrupted[rng.integers(len(original), size=8)] = \
            rng.integers(256, size=8)
        corrupted.tofile(path)
        try:
            with HDF5File(path) as f:
                f.read_datasets_parallel(list(f), num_cells=1, num_threads=2)
        except Exception:
            pass
