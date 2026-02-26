"""
siahaan_profile_rock.py
-----------------------

This example uses the Siahaan steady-state model with some rock properties specified as a function of depth and read from a CSV file.

The `pyfrac` package contains several models, but one unified user interface
is provided in the `model_coupling` module. Here, we demonstrate using the
Siahaan steady-state hydraulic model. This model can be used directly from the
`siahaan_model` module, but instead, we demonstrate the interface provided in
the `model_coupling` module without loss of capability. Also, because the
`model_coupling` module is used, these hydraulic simualations can be used
directly with fate model calculations immediately.

This example demonstrates running the hydraulic model alone and
post-processing the data followed by the same simulation repeated with
coupling to the fate model.  See `siahaan_const_rock` for an example that
uses constant rock properties instead of those from the CSV file.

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

"""
# S. Socolofsky, Texas A&M University, June 2025, <socolofs@tamu.edu>

from pyfrac import eos_tools, siahaan_tools
from pyfrac import siahaan_model, model_coupling

import os
import numpy as np

# Here, we demonstrate using the rock and oil property data provided with
# PyFrac. To use different oils, this variable should point to the directory
# were that data is stored.  The oild property data and solubility data 
# should be stored in similar formats using Excel output from PVT Sim; the
# rock property data should also be stored similarly, with column headers
# giving the variable name and units and commas separating the columns.  See
# the `pyfrac` data directory for details.
DATA_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), '../pyfrac/data'))


if __name__ == '__main__':
    
    # Set the model flow boundary conditions at the top of the fractured rock
    d0 = 0.007        # droplet diameter at seafloor, m
    nd = 33.          # number of droplets per minute at seafloor, #/min
    D0 = 0.0042       # diameter of seep outlet at seafloor, m
    
    # Set the petroleum fluid flux in m^3/m^2/s
    qp = (4./3.) * np.pi * (d0/2.)**3 * nd / 60. / (np.pi / 4. * D0**2)

    # Set the fluid type to liquid
    fp_type = 1

    # Set the water volume flux to zero
    qw = 0.
    
    # Specify the rock profile data to use
    profile_fname = os.path.join(DATA_DIR, 'rock_profile_data.csv')
    
    # Select remaining properties of the rock layer
    seafloor = 2610.379    # Depth at top of rock layer, m
    reservoir = 3193.430   # Depth at bottom of rock layer, m
    w0 = 0.001             # Fracture width at top of rock layer, m
    fc = 0.005             # Fractional contact area of apserities, --

    # Choose the model grid size to use
    delta_s = 8.           # Grid length along fracture path, m
    
    # Use the oil property data provided with PyFrac
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    
    # Choose some parameters for the fate model
    t_diss = 95.           # Dissolution time-scale in days
    tau = None             # Tortuosity -- None = use fate-model default
    
    # Decide whether you want all model message to print, or only critical
    # steps to be reported
    full_echo = False
    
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
        frac_data, frac_vars, frac_units, fc=fc)
    geo_sequence = [rock]
    
    # Create the coupled model object
    model = model_coupling.CoupledSHModel(geo_sequence, oil, mass_frac,
        fp_type, qw, qp, delta_s, t_diss=t_diss, tau=tau, 
        full_echo=full_echo)
    
    # 1.) Run the Siahaan steady-state model alone without coupling to the
    # fate model
    model.run_hydr_model(hydr_init=True)
    
    # Show the default post-processed model results
    model.plot_hydr_model(fig=1, clf=True)
    
    # 2.) Couple the Siahaan steady-state model to the fate model and run
    # until the models converge
    model.simulate()
    
    # Show the hydraulic model results
    model.plot_hydr_model(fig=100, clf=True)
    
    # And show the fate model results
    model.plot_fate_model(fig=120, clf=True)
    
    # And finally the rock properties profiles
    model.plot_rock_profiles(fig=130, clf=True)