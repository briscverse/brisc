import os
import signal
import sys
import threading

try:
    from ._version import __version__
except ImportError:
    __version__ = '0.0.0+unknown'

# Import threadpoolctl before anything loads an OpenMP runtime, since it sets
# KMP_DUPLICATE_LIB_OK
from .threadpoolctl import brisc_blas

# Ignore Ctrl + C when importing certain modules, to avoid errors due to
# incomplete imports
main_thread = threading.current_thread() is threading.main_thread()
if main_thread:
    original_sigint_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
try:
    import numpy as np
    # With thread pinning enabled, OpenMP pins the main thread to one core as
    # soon as it's loaded, which MKL does when first executed. Polars would
    # then only use one thread, since it checks how many cores are available
    # when imported. Avoid this by running a BLAS function, then letting the
    # main thread use all cores while importing polars. (This works even if
    # cgroups limit the available cores, e.g. on Slurm: the OS will take the
    # intersection of what we asked for and what the cgroup allows.)
    if hasattr(os, 'sched_setaffinity'):
        np.linalg.svd([[0]])
        affinity = os.sched_getaffinity(0)
        os.sched_setaffinity(0, range(os.cpu_count()))
    import polars as pl
finally:
    if main_thread:
        signal.signal(signal.SIGINT, original_sigint_handler)
del main_thread

# Expose the public API
from .single_cell import SingleCell
from .pseudobulk import Pseudobulk
from .de import DE
from .concatenate import concat_obs, concat_var

# With thread pinning enabled, pin the main thread again, since it's part of
# every OpenMP parallel region: otherwise, the OS might run it on the same core
# as one of the pinned threads, and every other thread would have to wait for
# the two to take turns. First, run a query so that polars starts its threads,
# since threads can only use the cores available to the thread starting them.
from .utils import get_omp_proc_bind
if hasattr(os, 'sched_setaffinity') and get_omp_proc_bind():
    # If MKL didn't load OpenMP above, importing brisc's Cython modules did
    affinity = min(affinity, os.sched_getaffinity(0), key=len)
    os.sched_setaffinity(0, range(os.cpu_count()))
    pl.LazyFrame().collect()
    os.sched_setaffinity(0, affinity)

__all__ = 'SingleCell', 'Pseudobulk', 'DE', 'brisc_blas', 'concat_obs', \
    'concat_var'