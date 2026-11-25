.. _installation:

Installation Guide
===========================

Pre-Installation
----------------------------
Before you can install the software, you must first have a working Python distribution with a package manager. For all platforms we recommend that you download and install Anaconda - a professional grade, full-blown scientific Python distribution.

To set up Anaconda, you should:

    * Download and install Anaconda (Python 3.x version, 64 bit installer is recommended) from https://www.continuum.io/downloads
    
    * Update the root Anaconda environment (type in a terminal): 
        
        ``>> conda update --all``
    
    * Activate the Anaconda root environment in a terminal as follows: 
        
        ``>> activate``

It is recommended to create a new environment to install TOPFARM if you have other Python programs. This ensures that the dependencies for the different packages do not conflict with one another. In the command prompt, create and active an environment with::

   conda create --name topfarm "python>=3.11,<3.15"
   conda activate topfarm

Simple Installation
----------------------------

TOPFARM’s base code is open-sourced and freely available on `GitLab 
<https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2>`_ (MIT license).

* Install from PyPi.org (official releases)::

    pip install topfarm

* Install from GitLab  (includes latest updates, use with caution as it may contain bugs)::

    pip install git+https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2.git

* If your workflow requires `tensorflow`, you can install TOPFARM with an extra::

    pip install topfarm[tensorflow]

  On Python 3.14, explicitly allow TensorFlow's 2.22.0rc1 pre-release before installing the extra::

    pip install "tensorflow>=2.22.0rc1,<3"
    pip install topfarm[tensorflow]

Developer Installation
-------------------------------

We highly recommend developers to install TOPFARM into the environment created previously. The commands to clone and install TOPFARM with developer options into the current active environment in an Anaconda Prompt are as follows::

   git clone https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2.git
   cd TopFarm2
   pip install -e .

Please install `pre-commit` hooks to ensure that your code is formatted correctly and passes all linting tests. This can be done by running the following command::

   pip install pre-commit
   pre-commit install

Developer environments with pixi
-------------------------------------

The repository also defines `pixi <https://pixi.sh>`_ environments in ``pyproject.toml``, which the GitLab CI uses and which pin every dependency in ``pixi.lock``. ``py311`` to ``py314`` test one Python version each; ``py314`` and ``default`` (Python 3.13) also contain the optional optimizers (pyoptsparse with IPOPT, pymoo, modopt), and ``default``, which builds the docs, TensorFlow and surrogates_interface for the notebooks with load surrogates. With pixi installed, from the repository root::

   pixi shell -e py314                     # a shell in the Python 3.14 environment
   pixi run test-latest                    # the tests on Python 3.14, as the merge request CI does
   pixi run test-all                       # the tests on Python 3.11 to 3.13
   pixi run -e py312 test                  # the tests in one environment
   pixi run docs                           # execute the notebooks and build docs/build/html, as the docs CI job does
   pixi run -e default pre-commit run --all-files

Each environment installs TOPFARM from the checkout in editable mode, so code changes take effect without reinstalling.

Troubleshooting
-------------------------------

**Pre-commit hook failures**
   Run the formatter manually before committing::

      pre-commit run --all-files

   If autopep8 reformats a file, stage the changes and commit again.

**"DLL load failed while importing _netCDF4: The specified procedure could not be found" (Windows)**
   PyWake imports netCDF4, and this error appears when netCDF4 was installed with conda but h5py with pip, for example by ``conda install netcdf4`` followed by ``pip install topfarm[tensorflow]``. The h5py wheel from pip bundles its own ``hdf5.dll``; Windows keeps only one DLL of that name per process, so if h5py is imported first (directly, or through TensorFlow, keras or modopt), netCDF4 is bound to h5py's HDF5 library, which lacks functions netCDF4 needs. Install both from the same source, either both with conda::

      conda install -c conda-forge netcdf4 h5py

   choosing an h5py version that TensorFlow accepts (``h5py>=3.11,<3.15`` for TensorFlow 2.21; ``h5py>=3.15.1,<3.16`` for TensorFlow 2.22.0rc1 on Python 3.14), so that pip keeps it, or both with pip in an environment where conda hasn't installed them.
