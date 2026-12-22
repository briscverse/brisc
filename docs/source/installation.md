---
description: "Install brisc with conda or pip on Linux, macOS or Windows, add the optional packages for AnnData, Seurat and SingleCellExperiment, and pick a fast BLAS."
---

# Installation

brisc supports Linux, macOS, and Windows on Python 3.11+. Install it with conda or pip:

::::{tab-set}
:::{tab-item} conda (recommended)
```bash
conda install -c conda-forge brisc
```
:::
:::{tab-item} pip
```bash
pip install brisc
```
:::
::::

conda is recommended because it ensures that a fast BLAS implementation is installed (covered [below](#blas)); with pip you must handle that yourself. On Windows machines with ARM processors, use pip, since brisc isn't available for them on conda.

## Optional packages

Certain brisc operations need optional packages installed. If you do these operations without having the package, brisc will give an error telling you what to install.

- **Converting to AnnData**: install `anndata`, and ideally `pyarrow` since it makes converting string columns much faster.
- **10x `.mtx` files**: install `scipy`.
- **Math on sparse arrays**, like `sc.X.sum()` or `sc.X + sc.X`: install `scipy`.
- **Working with Seurat or SingleCellExperiment data (including `.rds` files)**: install `scipy`, the [`ryp`](https://github.com/Wainberg/ryp) Python-R bridge, and the `Seurat` or `SingleCellExperiment` R packages. Working with `.h5Seurat` files does not require these optional packages, however.

To install them all now:

::::{tab-set}
:::{tab-item} conda
```bash
conda install -c conda-forge -c bioconda anndata bioconductor-singlecellexperiment pyarrow ryp r-seurat scipy
```
:::
:::{tab-item} pip + R (`ryp` requires R's `arrow` package)
```bash
pip install anndata pyarrow ryp scipy
Rscript -e "options(repos='https://cloud.r-project.org'); install.packages(c('arrow', 'Seurat', 'BiocManager')); BiocManager::install('SingleCellExperiment')"
```
:::
::::

:::{note}
On Windows machines, the conda package `bioconductor-singlecellexperiment` does not exist, so you will need to remove it from the command above and install SingleCellExperiment with R. Windows machines with ARM processors cannot work with Seurat or SingleCellExperiment data through `ryp` at all, since it depends on a package called `pyarrow` that does not support Windows ARM yet.
:::

## BLAS

brisc's speed depends on which BLAS library is installed. Check yours:

```python
from brisc import brisc_blas
print(brisc_blas())
```

- `mkl`: ideal. Only available on x86 processors (most Linux and Windows machines, and old Macs with Intel processors).
- `accelerate`: ideal, but you must set `VECLIB_MAXIMUM_THREADS=1` (see warning box below).
- `flexiblas` or `blis`: less common but acceptable.
- `openblas`: slower, and 3 key steps (nearest-neighbor search, harmonization, and label transfer) will be capped to 64 threads. If your processor supports it, consider switching to a faster BLAS. This is straightforward with conda:
    - x86 processors (most Linux and Windows machines, and old Macs): install MKL with `conda install "libblas=*=*mkl" numpy`
    - Apple Silicon processors (new Macs): install Accelerate BLAS with `conda install "libblas=*=*newaccelerate" numpy`
- `None`: brisc can't tell which BLAS you have. This may occur on macOS < 15 with Accelerate, in which case you must set `VECLIB_MAXIMUM_THREADS=1` (see warning box below). Otherwise, install a BLAS library brisc can recognize, like MKL or Accelerate (see the `openblas` bullet above), for fast, reproducible results.

:::{important}
Mac users with Accelerate BLAS must set `VECLIB_MAXIMUM_THREADS=1` for fast, reproducible results. You can do this by:

- Setting `os.environ['VECLIB_MAXIMUM_THREADS']='1'` before importing NumPy, SciPy or brisc
- Adding `export VECLIB_MAXIMUM_THREADS=1` to your `~/.zshrc`
- Running `conda env config vars set VECLIB_MAXIMUM_THREADS=1` and then reactivating your conda environment
:::
