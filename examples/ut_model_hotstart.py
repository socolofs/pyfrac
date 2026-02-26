"""
ut_model_const_start.py
-----------------------

This example uses the UT unsteady fracture model with rock properties
specified by user-selected constant values to run a simulation initialized
from a hot-start file. The UT model can pick up where a previous simulation
stopped. This example does that will a hot-start file that was near the
steady-state fracture state.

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

This example demonstrates running the hydraulic model alone from a hot-start
file and re-running the simulation coupled to the fate model.  In this 
example, we assume that no grid-file exists, and we specify the rock properties
to match those of the hot-start file.  If a grid-file exists, we could
create the `ModelGrid` directly from that instead and not need to know or
restate the rock properties.

Finally, because of the sometimes unsteady nature of these simulations,
especially as the fate model is added to the existing hydraulic model
solution, the model time step may need to be adjusted to rather small values
to get a converged simulation. The combination below works well for the given
rock properties and boundary conditions; other situations may need different
model time steps.

"""
# S. Socolofsky, Texas A&M University, June 2025, <socolofs@tamu.edu>

from pyfrac import eos_tools, ut_tools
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
    D0 = 0.002        # diameter of seep outlet at seafloor, m
    
    # Set the liquid petroleum fluid flux in m^3/m^2/s
    qo = (4./3.) * np.pi * (d0/2.)**3 * nd / 60. / (np.pi / 4. * D0**2)
    fp_type = 1       # 1 : liquid
    
    # Set the gas petroleum flux to zero
    qg = 0.

    # Set the water volume flux to zero
    qw = 0.
    
    # Set the geothermal heat flux at the reservoir
    qt = 40.1e-3      # W/m^2
    
    # Select the properties of the fractured rock layer to match the hot-start
    # simulation
    seafloor = 2000.       # Depth at top of rock layer, m
    beta = 20320.7283      # Bulk weight of rock, N/m^3
    C_frac = 1.23e-7       # Compression factor, 1/Pa
    fc = 0.005             # Fractional contact area of asperities, --
    Pcr = 1.e6             # Critical fracture stress, Pa
    tau = 4.166666666666667# Tortuosity -- None = use fate-model default
    rock_type = 1          # 1 : mud
        
    # Use the oil property data provided with PyFrac
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    
    # Specify the hot-start file name.  Here, we use the hot-start file 
    # provided in the data directory of `pyfrac`
    hotstart_file = os.path.join(DATA_DIR, 'ut_model_hotstart.dat')
    
    # Choose the simulation reporting and stability parameters
    out_dir = OUT_DIR              # Output directory
    base_name = 'ut_hotstart'      # Output filename prefix
    t_init = 1000. * 365. * 86400. # Calendar time of hot-start file, s
    dt_init = 30. * 60.            # Initial timestep to use, s
    N_init = 10000                 # Timestep number of hot-start file, --
    N_save = 5                     # Number timesteps between saved solutions
    N_show = 5                     # Number timesteps between screen dumps
    
    # Choose simulation criteria for adding fate coupling
    N_pre_qsink = 5                # Number of timesteps before running fate
    N_qsink_phase = 5              # Phase-in the fate solution over this 
                                   # number of time steps    
    
    # Decide whether you want all model messages to print, or only critical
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
    
    # Compute E from C_frac
    E = 1. / (C_frac * fc)
    
    # Use the `ut_tools` module to create the ModelGrid object from getting
    # help from data in the hot-start file
    model_grid = ut_tools.grid_from_hotstart(hotstart_file, oil, mass_frac, 
        seafloor, beta=beta, E=E, fc=fc, Pcr=Pcr, tau=tau, 
        rock_type=rock_type)
    
    # Create the coupled model object
    model = model_coupling.CoupledUTModel(model_grid, oil, mass_frac,
        fp_type, qw, qg, qo, qt, tau=tau)
    
    # Make sure the output directory exists
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)
        
    # 1.) Run the model simulation from the hot-start file without coupling
    # to the fate model
    model.simulate_from_file(
        hotstart_file, 
        out_dir=OUT_DIR + '/',         
        base_name=base_name, 
        t_init=t_init, 
        dt_init=dt_init, 
        N_save=N_save, 
        N_show=N_show, 
        N_max=N_init + 31,   # Only run 31 timesteps; adjust as desired
        N_init=N_init, 
        include_fate=False,  # Don't couple to fate model
    )

    # Plot the default output figures
    model.plot_hydr_model(fig=10, clf=True)
    
    # 2.) Run the model simulation from the hot-start file with coupling
    # to the fate model
    model.simulate_from_file(
        hotstart_file, 
        out_dir=OUT_DIR + '/',       
        base_name=base_name + '_fate', 
        t_init=t_init, 
        dt_init=dt_init, 
        N_save=N_save, 
        N_show=N_show, 
        N_max=N_init + 31,   # Only run 31 timesteps; adjust as desired
        N_init=N_init, 
        include_fate=True,  # Do couple to fate model
        N_pre_qsink=N_pre_qsink,
        N_qsink_phase=N_qsink_phase
    )
    
    # Plot the default output figures for the hydraulic model
    model.plot_hydr_model(fig=100, clf=True)
    
    # Plot the state space solution for the fate model
    model.plot_fate_model(fig=120, clf=True)
    
    # And finally, plot the rock properties
    model.plot_rock_profiles(fig=130, clf=True)
    
    
    
    
    
    