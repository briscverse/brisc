"""Tests for brisc's Matrix Market (`.mtx` and `.mtx.gz`) reader and writer."""

import gzip
import numpy as np
import os
import pytest
from brisc import SingleCell


def test_mtx(sc_orig, tmp_path, monkeypatch):
    """Save `.mtx` files, and load them when compressed and ordered in various
    ways, with 1 and several threads."""
    # Test 4 threads even on machines with fewer cores, where `num_threads`
    # would otherwise exceed `os.cpu_count()`
    cpu_count = os.cpu_count()
    monkeypatch.setattr(os, 'cpu_count', lambda: max(cpu_count, 4))
    sc_csr = sc_orig[:300]
    expected = sc_csr.X.astype(np.uint32)
    contents = {}
    for i, (sc, num_threads) in enumerate((
            (sc_csr, 1), (sc_csr, 4), (sc_csr.tocsc(), 4))):
        for extension in 'mtx', 'mtx.gz':
            path = tmp_path / f'{i}' / f'matrix.{extension}'
            path.parent.mkdir(exist_ok=True)
            sc.save(path, num_threads=num_threads)
            for file in path.parent.iterdir():
                assert contents.setdefault(file.name, file.read_bytes()) == \
                    file.read_bytes()
            loaded = SingleCell(path, num_threads=num_threads)
            assert loaded.X.equals(expected if sc.X.dtype.kind in 'iu' else
                                   expected.astype(np.float64))
            assert loaded.obs_names.to_list() == sc_csr.obs_names.to_list()

    # Order lines by gene, or randomly; or within each cell, reverse them
    header, lines = contents['matrix.mtx'].split(b'\n%\n')
    size, *lines = lines.splitlines(keepends=True)
    genes = np.array([int(line.split()[0]) for line in lines])
    cells = np.array([int(line.split()[1]) for line in lines])
    rng = np.random.default_rng(0)
    path = tmp_path / '0' / 'matrix.mtx'
    for order in np.lexsort((cells, genes)), rng.permutation(len(lines)), \
            np.lexsort((-genes, cells)):
        text = b'\n'.join((header, size)) + \
            b''.join([lines[i] for i in order]) + b'\n'
        for contents in text, gzip.compress(text), \
                gzip.compress(text[:99_999]) + gzip.compress(text[99_999:]):
            path.write_bytes(contents)
            for num_threads in 1, 4:
                loaded = SingleCell(path, num_threads=num_threads)
                assert (loaded.X.data == expected.data).all()
                assert (loaded.X.indices == expected.indices).all()
                assert (loaded.X.indptr == expected.indptr).all()

    # Corrupted files should give errors
    text = (b'\n'.join((header, size)) + b''.join(lines))\
        .replace(b' real ', b' integer ')
    for contents, error in (
            (text[:-9], '(lines|corrupted)'),
            (text.replace(b' 1\n', b' 4294967296\n'), 'UINT32_MAX'),
            (text.replace(b' 1\n', b' -1\n'), 'negative'),
            (gzip.compress(text)[:-9], '(truncated|corrupted)')):
        path.write_bytes(contents)
        with pytest.raises((ValueError, OverflowError, EOFError), match=error):
            SingleCell(path, num_threads=4)
