"""
ut_from_siahaan.py
------------------

This example uses Siahaan model to find a steady-state solution, saves the
result as a hot-start file for the UT model, and then concludes the simulation
using the UT unsteady fracture model.  When the solution is stable, this is the fastest way to find steady-state solutions in the UT model.

The `pyfrac` package contains several models, but one unified user interface
is provided in the `model_coupling` module. Here, we demonstrate using the UT
unsteady fracture model. This model can be used directly from the `ut_model`
module, but instead, we demonstrate the interface provided in the
`model_coupling` module without loss of capability. Also, because the
`model_coupling` module is used, these hydraulic simualations can be used
directly with fate model calculations immediately.

Because of the sometimes unsteady nature of these simulations,
especially as the fate model is added to the existing hydraulic model
solution, the model time step may need to be adjusted to rather small values
to get a converged simulation. The combination below works well for the given
rock properties and boundary conditions; other situations may need different
model time steps.

"""
# S. Socolofsky, Texas A&M University, June 2025, <socolofs@tamu.edu>

from pyfrac import eos_tools, siahaan_tools, ut_tools
from pyfrac import siahaan_model, model_coupling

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
    
    # Set the petroleum fluid flux in m^3/m^2/s
    qo = (4./3.) * np.pi * (d0/2.)**3 * nd / 60. / (np.pi / 4. * D0**2)
    fp_type = 1
    
    # Set the gas petroleum flux to zero
    qg = 0.

    # Set the water volume flux to zero
    qw = 0.
    
    # Set the geothermal heat flux at the reservoir
    qt = 40.1e-3      # W/m^2
    
    # Select the properties of the fractured rock layer
    seafloor = 2610.379    # Depth at top of rock layer, m
    reservoir = 3193.430   # Depth at bottom of rock layer, m
    w0 = 0.001             # Fracture width at top of rock layer, m
    beta = 0.0197e6        # Bulk weight of rock, N/m^3
    E = 2.4e9              # Modulus of elasticity, Pa
    fc = 0.005             # Fractional contact area of asperities, --
    ph_0 = 2.62921e7       # Hydrostatic pressure at top of rock, Pa
    Tgrad = 0.0327125      # Geothermal temperature gradient, K / m
    T0 = 4.333 + 273.15    # Temperature at top of rock, K
    
    # Choose the model grid size to use
    delta_s = 8.           # Grid length along fracture path, m
    
    # Use the oil property data provided with PyFrac
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    
    # Choose file names to store the UT model ModelGrid and hot-start files
    ut_model_basename = os.path.join(OUT_DIR, 'ut_from_sh')
    
    # Decide how many grid points to have in the UT model
    ngrids = 41
    
    # Choose some parameters for the fate model
    t_diss = 95.           # Dissolution time-scale in days
    tau = None             # Tortuosity -- None = use fate-model default
    
    # Choose the simulation reporting and stability parameters...
    out_dir = OUT_DIR              # Output directory
    base_name = 'ut_from_sh'       # Output filename prefix
    t_init = 1000. * 365. * 86400. # Calendar time of hot-start file, s
    dt_init = 15.                  # Initial timestep to use, s
    N_init = 10000                 # Timestep number of hot-start file, --
    N_save = 5                     # Number timesteps between saved solutions
    N_show = 5                     # Number timesteps between screen dumps
    
    # Choose simulation criteria for adding fate coupling
    N_pre_qsink = 5                # Number of timesteps before running fate
    N_qsink_phase = 5              # Phase-in the fate solution over this 
                                   # number of time steps    
    
    # Decide whether you want all model message to print, or only critical
    # steps to be reported
    full_echo = False
    
    # ------------------------------------------------------------------------
    # The remaining steps in this script set up the model, perform the
    # simulations and output the results.  All model inputs are specified 
    # above.
    # ------------------------------------------------------------------------
    
    # Make sure the output directory exists where we will output the 
    # model results
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)
    
    # Step 1:  Run the Siahaan model to get a converged solution coupled 
    # to the fate model.  These steps copy what was done in 
    # `siahaan_const_rock`
    
    # Use the `eos_tools` to create the oil objects
    composition, mass_frac, oil, oil_data, oil_units = \
        eos_tools.get_tamoc_oil(oil_data_file, sol_data_file)
        
    # Create the sequence of FractureRock objects that provide the spatially
    # variable rock and ambient conditions to the model
    rock = siahaan_model.FractureRock(seafloor, reservoir, w0, beta=beta, 
        E=E, fc=fc, ph_0=ph_0, sigma_0=ph_0, Tgrad=Tgrad, T0=T0)
    geo_sequence = [rock]
    
    # Create the coupled model object for the steady-state Siahaan model
    ss_model = model_coupling.CoupledSHModel(geo_sequence, oil, mass_frac,
        fp_type, qw, qo + qg, delta_s, t_diss=t_diss, tau=tau, 
        full_echo=full_echo)
    
    # Run the model and create the corresponding unsteady UT model
    us_model = ss_model.create_coupled_ut_model(ngrids, qt, use_soln=True,
        include_fate=False, files_basename=ut_model_basename,
        oil_data_file=oil_data_file, sol_data_file=sol_data_file)
    
    # Step 4:  Run the UT model without fate coupling (we only ran the 
    # Siahaan model so far without fate coupling)    
    us_model.simulate_from_file(
        ut_model_basename + '_start.dat', 
        out_dir = out_dir + '/',
        base_name = base_name,
        t_init = t_init,
        dt_init = dt_init,
        N_save = N_save,
        N_show = N_show,
        N_max = N_init + 20,
        N_init = N_init,
        use_variable_phi = True,
        include_fate = False
        )
    
    # Plot the solution
    us_model.plot_hydr_model(fig=1, clf=True)
    
    # and the rock property data
    us_model.plot_rock_profiles(fig=20, clf=True)
    
    