.. _pyfrac-api:

PyFrac API
==========

The PyFrace package contains several different modules, each designed for a slightly different purpose.  In general, these modules are normally used by importing them separately.  For example, if you wanted to use the `eos_tools` module, which creates the `tamoc` `FluidMixture` objects connected to the Peng-Robinson equation of state, you would use::

   from pyfrac import eos_tools

Each of the classes, methods, and functions defined in these modules are documented in the following sections.

API Definition
--------------

The modules currently available in P include the following.

* :doc:`eos_tools` - equations-of-state module
* :doc:`fate_model` - fate simulation model
* :doc:`fate_tools` - tools to help interface data with the fate model
* :doc:`lfm` - numerical calculations for the fate model
* :doc:`siahaan_model` - steady-state hydraulic model
* :doc:`siahaan_tools` - tools to help interface data with the Siahaan model
* :doc:`ssf` - numerical calculations for the steady-state hydraulic model
* :doc:`ut_model` - Unsteady hydraulic model
* :doc:`ut_tools` - tools to help interface data with the UT Fracture Model
* :doc:`utf` - numerical calculations for the unsteady hydraulic model
* :doc:`model_coupling` - module to couple hydraulic and fate simulations

.. toctree::
   :maxdepth: 1
   :hidden:
   :titlesonly:
   
   eos_tools <eos_tools>
   fate_model <fate_model>
   fate_tools <fate_tools>
   lfm <lfm>
   siahaan_model <siahaan_model>
   siahaan_tools <siahaan_tools>
   ssf <ssf>
   ut_model <ut_model>
   ut_tools <ut_tools>
   utf <utf>
   model_coupling <model_coupling>

PyFrac Structure
------------------

A few different types of modules are included in the PyFrac package.  The links above provide access to the documentation of each class, method, and function included in the PyFrac package.  These are organized as follows:

* Simulation class modules. Three simulation models are included in the
  PyFrac package. These are the fate model, Siahaan steady-state model, and
  the UT unsteady fracture model. These models are accessed and used through
  classes defined in the `fate_model`, `siahaan_model`, and `ut_model`
  modules, respectively. A fourth module, the `model_coupling` module defines
  a class that allows dynamically coupled simulations of these hydraulic
  models with the fate model. 

* Numerical solution modules. Each of the models defined above have their
  numerical solutions collected in separate numerical modules. The `lfm`
  module is the numerical solution for the fate model; the `ssf` module is
  the numerical solution for the Siahaan steady-state fracture model; and,
  the `utf` module is the numerical solution for the UT unsteady fracture
  model. Normally, a user would not call any of the functions in these
  modules directly. Rather, they are used by the model modules behind the
  scenes.

* Tools modules. To create all of the inputs needed by each model class and
  to exchange data among models, several helper functions are needed. Each of
  the tools modules provides these helper functions: `eos_tools` interfaces
  with the `tamoc` to create `tamoc.dbm.FluidMixture` objects of the
  equations of state for the present model package; `fate_tools` support the
  fate model and handle the exchange of data between the hydraulic models and
  the fate model when dynamically-coupled simulations are run;
  `siahaan_tools` supports the steady-state hydraulic model; and, `ut_tools`
  supports the UT unsteady fracture model.

* `./examples`. A comprehensive set of example simulations is provided in the
  `./examples` directory. To unsteady how to use these modules, consult these
  examples and also the :ref:`Tutorials ./tutorial/index`.




