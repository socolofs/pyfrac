==================================================
pyfrac - One-Dimensional Subsurface Fracture Model
==================================================

`pyfrac` is a Python package to simulate the fate and hydraulic properties of
a subsurface fracture. This package includes hydraulic and fate models for
petroleum fluids transiting a marine subsurface fracture.

The equations of state algorithms in the `pyfrac` package utilize modules in
`tamoc`, the Texas A&M Oil spill / outfall Calculator (TAMOC), available on
GitHub::

	 - https//github.com/socolofs/tamoc

The tools in this package assume you have a working `tamoc` distribution
installed. The `tamoc` dependencies include Python 3.8+, Numpy 1.16+, Scipy
1.2.0+, netCDF4, xarray, and matplotlib.

Version 1.0.0: This is the first release of the software. 

Requirements
============

This package requires:

* python 3.10.9 or higher

* tamoc version 3.4.1 or higher

* numpy version 1.23.5 or higher

* scipy version 1.9.3 or higher

* xarray version 2022.11.0 or higher

* matplotlib version 3.6.2 or higher

* pandas version 1.5.2 or higher

* openpyxl version 3.0.10 or higher

* To use the Fortran versions of the equations of state in `tamoc`, a modern
  Fortran compiler is required. Otherwise, the Python verion of the equations
  of state will be used. Fortran versions are presently about 10 times faster.

Quick Start
===========

This is a very simple Python package that should install directly using::

   >>> pip install .

If you prefer to install an editable version of the package, use::

   >>> pip install -e .
  
These commands should be run from the root directory of the `pyfrac` package,
where the file `pyproject.toml` is located. The editable version allows you to
change files in the `pyfrac` package and have those changes appear active in all
your installed versions.

There are two examples included with this distribution:

* ./bin/standard_fracture.py - Demonstrates an example calculation for a
  normal simulation of the package.  This example demonstrates using chemical
  property data output from PVT Sim and simulating a coupled hydraulic and 
  fate simulation.

* ./bin/isotopes_fracture.py - Repeats the calculations in 
  `standard_fracture.py`, but including a given isotopic composition of the
  methane in the system.

Both of these scripts use petroleum fluid data and chemical properties
distributed in the `./pyfrac/data` directory of this package.
