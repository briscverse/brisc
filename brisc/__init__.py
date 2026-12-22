import os
import signal
import sys
import threading

try:
    from ._version import __version__
except ImportError:
    __version__ = '0.0.0+unknown'

# Ignore Ctrl + C when importing certain modules, to avoid errors due to
# incomplete imports
main_thread = threading.current_thread() is threading.main_thread()
if main_thread:
    original_sigint_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
try:
    import numpy as np
    import polars as pl
finally:
    if main_thread:
        signal.signal(signal.SIGINT, original_sigint_handler)
del main_thread

# Import threadpoolctl before anything loads an OpenMP runtime, since it sets
# KMP_DUPLICATE_LIB_OK
from .threadpoolctl import brisc_blas

# On Linux with thread pinning enabled, MKL BLAS narrows the thread affinity
# mask to one core when first executed, which would make all of brisc run
# single-threaded if not fixed. Fix this now by running a BLAS function, then
# re-expanding the mask to all available cores. (This works even if cgroups
# limit the available cores, e.g. on Slurm: the OS will take the intersection
# of what we asked for and what the cgroup allows.)
if hasattr(os, 'sched_setaffinity'):
    np.linalg.svd([[0]])
    os.sched_setaffinity(0, range(os.cpu_count()))

# Expose the public API
from .single_cell import SingleCell
from .pseudobulk import Pseudobulk
from .de import DE
from .concatenate import concat_obs, concat_var
__all__ = 'SingleCell', 'Pseudobulk', 'DE', 'brisc_blas', 'concat_obs', \
    'concat_var'