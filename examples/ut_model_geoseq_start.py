"""
ut_model_geoseq_start.py
------------------------

This exmple initializes the UT model `ModelGrid` object using data from a
Siahaan model `FractureRock` object. We create the `FractureRock` object using
the rock property data provided in the `./data` directory of `pyfrac`. The
resulting simulation should closely match the simulation in the example
`ut_model_profile_start.py`.

The `pyfrac` package contains several models, but one unified user interface
is provided in the `model_coupling` module. Here, we demonstrate using the UT
unsteady fracture model. This model can be used directly from the `ut_model`
module, but instead, we demonstrate the interface provided in the
`model_coupling` module without loss of capability. Also, because the
`model_coupling` module is used, these hydraulic simualations can be used
directly with fate model calculations immediately.

One aspect to be aware of is that the boundary conditions in the `ut_model`
module have different units than the rest of the `pyfrac` module. Using the
`model_coupling` module, we specify the boundary conditions using the same
units as for the Siahaan steady-state model (m^3/m^2/s). If the user decides
to run the UT fracture model directly from the `ut_model` module, be aware
that the same boundary conditions must be provided as kg/m^2/yr.

This example demonstrates running the hydraulic model alone and
post-processing the data. Because of the highly unsteady nature of the initial
fracture formation, it is not recommended to couple these simulations to the
fate model. If coupled fate simulations are desired, run this model to
steady-state and then save out a hot-start file that can be used by a separate
simulation coupled to the fate model. See the `ut_model_hotstart` script for
an example of starting with a hot-start file, and see the
`ut_model_const_start` example for how to export the model grid and hot-start
files.

Finally, because of the highly unsteady nature of these simulations, the model
time step may need to be adjusted to rather small values to get a converged
simulation. The combination below works well for the given rock properties and
boundary conditions; other situations may need different model time steps.

The external file of rock properties may contain the following data in comma
separated values format.  The first row of each column should contain the variable name and units in the same format as the `rock_profile_data.csv` file
provided in the `./data` directory of `pyfrac`.

    x : float
        Lateral x-coordinate of the fracture path, m
    y : float
        Lateral y-coordinate of the fracture path, m
    z : float
        Vertical z-coordinate of the facture path, m
    Youngs Modulus : float
        Modulus of elasticity, Pa
    shmin : float
        Least principle stress in the rock matrix, Pa
    temperature : float
        Ambient background temperature, Celsius
    salinity : float
        Ambient background salinity, psu
    hydrstat_pressure : float
        Hydrostatic pressure, Pa
    C_frac : float
        Compression factor, equal to 1. / (E * fc), where `E` is the Young's
        modulus and `fc` is the fractional contact area of the asperities.

In this example, we first read these data to create the `siahaan_model` 
`FractureRock` list.  We then create the `ut_model.ModelGrid` from that
data.  In this way, both models could be initialized from a single interface
to the profile data.

""" 
# S. Socolofsky, Texas A&M University, June 2025, <socolofs@tamu.edu>

from pyfrac import eos_tools, ut_tools, siahaan_tools
from pyfrac import model_coupling

import os
import numpy as np

# Here, we demonstrate using the oil property data provided with PyFrac.
# To use different oils, this variable should point to the directory were
# the oil property data is stored, with the property data and solubility
# data stored in similar formats using Excel output from PVT Sim.  See the
# `pyfrac` data directory for details.
DATA_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), '../pyfrac/data'))

# Since the UT Model writes periodic output files, specify a directory 
# where these should be saved
OUT_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), './output'))


if __name__ == '__main__':
    
    # Set the model flow boundary conditions at the top of the fractured rock
    d0 = 0.007        # droplet diameter at seafloor, m
    nd = 33.          # number of droplets per minute at seafloor, #/min
    D0 = 0.0042       # diameter of seep outlet at seafloor, m
    
    # Set the liquid petroleum fluid flux in m^3/m^2/s
    qo = (4./3.) * np.pi * (d0/2.)**3 * nd / 60. / (np.pi / 4. * D0**2)
    fp_type = 1       # 1 : liquid
    
    # Set the gas petroleum flux to zero
    qg = 0.

    # Set the water volume flux to zero
    qw = 0.
    
    # Set the geothermal heat flux at the reservoir
    qt = 40.1e-3      # W/m^2
    
    # Select the properties of the fractured rock layer not included in 
    # the profile of rock properties.  We include seafloor and reservoir
    # so that the user always specifies this data instead of assuming the
    # full profile of rock properties should always be used.
    seafloor = 2610.379    # Depth at top of rock layer, m
    reservoir = 3193.430   # Depth at bottom of rock layer, m
    w0 = 0.001             # Fracture width at top of rock layer, m
    fc = 0.005             # Fractional contact area of asperities, --
    Pcr = 1.e6             # Critical fracture stress, Pa
    tau = 4.6              # Tortuosity -- None = use fate-model default
    rock_type = 1          # 1 : mud
    S_bkg = 35.            # Ambient salinity, psu
    S_res = 35.            # Reservoir salinity, psu
    
    # Choose the model grid parameters
    ngrids = 41            # Number of model grid cells, --
    
    # Use the oil property data provided with PyFrac
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    
    # Select the profile data to use to build the model grid
    profile_fname = os.path.join(DATA_DIR, 'rock_profile_data.csv')
    
    # Choose the simulation reporting and stability parameters...
    # NOTE:  We set N_Max = 30 here to demonstrate the model.  If you want
    # to reach steady state, this number will need to be much larger.
    out_dir = OUT_DIR             # Output directory
    base_name = 'ut_geoseq_start' # Output filename prefix
    dt_ini = 10.                  # Initial model timestep, s
    N_save = 5                    # Number timesteps between saved solutions
    N_show = 5                    # Number timesteps between screen dumps
    N_max = 31                    # Total number of timesteps to simulate
    
    # ------------------------------------------------------------------------
    # The remaining steps in this script set up the model, perform the
    # simulations and output the results.  All model inputs are specified 
    # above.
    # ------------------------------------------------------------------------
        
    # Use the `eos_tools` to create the oil objects
    composition, mass_frac, oil, oil_data, oil_units = \
        eos_tools.get_tamoc_oil(oil_data_file, sol_data_file)    
    
    # Use the `siahaan_tools` module to read the rock property data
    frac_data, frac_vars, frac_units = siahaan_tools.read_fracture_props(
        profile_fname)
    
    # Use these data with another function in `siahaan_tools` to create the
    # associated `FractureRock` object
    rock = siahaan_tools.get_rock_fracture(seafloor, reservoir, w0, 
        frac_data, frac_vars, frac_units, fc=fc, tau=tau)
    geo_sequence = [rock]

    # Create the model grid object using this geo_sequence
    model_grid = ut_tools.grid_from_geo_sequence(
        geo_sequence, 
        ngrids, 
        oil, 
        mass_frac, 
        profile=None, 
        Pcr_0=Pcr
    )
    
    # Create the coupled model object
    model = model_coupling.CoupledUTModel(model_grid, oil, mass_frac,
        fp_type, qw, qg, qo, qt)
    
    # Make sure the output directory exists
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)
        
    # Run the model simulation from an unfractured rock condition (e.g., IC)
    model.simulate_from_IC(
        out_dir=out_dir + '/', 
        base_name=base_name,  
        dt_ini=dt_ini, 
        N_save=N_save, 
        N_show=N_show, 
        N_max=N_max
    )
    
    # Plot the default output figures
    model.plot_hydr_model(fig=30, clf=True)
    
    # And plot the rock profile data
    model.plot_rock_profiles(fig=50, clf=True)