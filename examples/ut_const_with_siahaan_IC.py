"""
ut_model_const_start.py
-----------------------

This example uses the UT unsteady fracture model with rock properties
specified by user-selected constant values to run a simulation initialized
from unfractured rock. The UT fracture model can simulate formation of the
initial fracture and evolution toward steady-state. This example demonstrates
such a simulation.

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
an example of starting with a hot-start file, and see last lines of this example for how to export the model grid and hot-start files.

Finally, because of the highly unsteady nature of these simulations, the model
time step may need to be adjusted to rather small values to get a converged
simulation. The combination below works well for the given rock properties and
boundary conditions; other situations may need different model time steps.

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
    D0 = 0.00424      # diameter of seep outlet at seafloor, m
    
    # Set the liquid petroleum fluid flux in m^3/m^2/s
    qo = (4./3.) * np.pi * (d0/2.)**3 * nd / 60. / (np.pi / 4. * D0**2)
    fp_type = 1       # 1 : liquid petroleum
    
    # Set the gas petroleum flux to zero
    qg = 0.

    # Set the water volume flux to zero
    qw = 0.
    
    # Set the geothermal heat flux at the reservoir
    qt = 40.1e-3      # W/m^2
    
    # Select the desired properties of the fractured rock layer 
    seafloor = 2610.379    # Depth at top of rock layer, m
    reservoir = 3193.430   # Depth at the base of rock layer, m
    w0 = 0.001             # Fracture width at zero stress, m
    beta = 19700.0         # Bulk weight of rock, N/m^3
    E = 8.5e8              # Elastic modulus, Pa
    fc = 0.005             # Fractional contact area of asperities, --
    ph_0 = 2.62921e7       # Hydrostatic pressure at top of rock, Pa
    tau = 4.6              # Tortuosity -- None = use fate-model default
    Pcr = 1.e6             # Critical rock stress, Pa
    rock_type = 1          # 1 : mud
    T0 = 277.483           # Temperature at top of rock, K
    grad_T = 0.0327125     # Geothermal temperature gradient, K/m
    S_bkg = 35.            # Ambient salinity, psu
    S_res = 35.            # Reservoir salinity, psu
    t_diss = 95.           # Doissolution time-scale in days
    
    # Select the number of model grid points
    ngrids = 74
    
    # The UT model has more than one option for the relative permeability
    # model.  The Siahaan model only has one option, which is equivalent to
    # perm_model = 1 in the UT model.  We set perm_model = 1 here to have 
    # maximum stability.  Other options should also work.
    perm_model = 1
    
    # Use the oil property data provided with PyFrac
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    
    # Set the model stability and time-stepping.  These values work well
    # for this set of data, but other cases may have very different
    # stability requirements
    out_dir = OUT_DIR
    base_name = 'ut_const_with_siahaan_IC'
    t_init = 0.            # Seconds since simulations start, s
    dt_init = 1.           # Model time-step, s
    N_save = 5             # Timesteps between output files
    N_show = 5             # Timesteps between screen dumps
    N_max = 61             # Number of timesteps to simulate
    N_pre_qsink = 0        # Timesteps before adding fate
    N_qsink_phase = 15     # Timestep to phase in fate
    
    # ------------------------------------------------------------------------
    # The remaining steps in this script set up the model, perform the
    # simulations and output the results.  All model inputs are specified 
    # above.
    # ------------------------------------------------------------------------
    # Use the `eos_tools` to create the oil objects
    composition, mass_frac, oil, oil_data, oil_units = \
        eos_tools.get_tamoc_oil(oil_data_file, sol_data_file)    
    
    # Compute the model space step
    dz = (reservoir - seafloor) / np.float64(ngrids - 1)
    
    # Use the `ut_tools` module to create the ModelGrid object from these
    # constant parameter values
    model_grid = ut_tools.grid_from_data(
        oil,
        mass_frac,
        seafloor, 
        ngrids, 
        dz, 
        T0 - 273.15,      # UT model and tools in deg C
        w0,
        tau,
        E,
        fc,
        Pcr,
        beta,
        rock_type,
        grad_T,
        None,             # Compute from grad_T and depth
        S_res / 1000.,    # UT model and tools in kg/kg
        S_bkg / 1000.,    # UT model and tools in kg/kg         
        None,             # No profile data for this case
        perm_model=perm_model
    )
    
    # Create the CoupledUTModel object
    model = model_coupling.CoupledUTModel(
        model_grid,
        oil, 
        mass_frac, 
        fp_type, 
        qw, 
        qg, 
        qo, 
        qt,
        t_diss = t_diss
    )
    
    # Make sure the output directory exists where we will output the 
    # UT model simulation file data
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)
        
    # Run the Siahaan steady-state model and write the initial conditions to
    # a UT model hot-start file.  In this case, we do not include fate-model
    # coupling.
    coupled_sh_model = model.get_steady_state_IC(OUT_DIR + '/' + base_name,
        oil_data_file, sol_data_file, include_fate=True)

    # Update the UT model flow boundary conditions that match fate
    model.update_qp_from_dm(coupled_sh_model.dm[-1])

    # Run the UT unsteady model with the hot-start saved from the Siahaan
    # steady-state simulation and no fate coupling
    hotstart_fname = OUT_DIR + '/' + base_name + '_start.dat'
    model.simulate_from_file(
       hotstart_fname, 
       out_dir = OUT_DIR + '/',
       base_name = base_name,
       dt_init= dt_init,
       N_save = N_save,
       N_show = N_show,
       N_max = N_max,               # Run to a confirmed steady-state... 
       use_variable_phi = True,
       include_fate = True,
       N_pre_qsink = N_pre_qsink,
       N_qsink_phase = N_qsink_phase,
    )    

    # Plot unsteady model hydraulic solution
    model.plot_hydr_model(fig=1, clf=True)

    # Plot the steady-state solution for comparison with future UT unsteady
    # model simulation results
    coupled_sh_model.plot_hydr_model(fig=101, clf=True)
   
    # Plot the rock property data
    model.plot_rock_profiles(fig=20, clf=True)
    
    # Demonstrate how to save the model grid and solution to re-start
    # another simulation later
    grid_file = os.path.join(OUT_DIR, 'ut_const_grid.yml')
    start_file = os.path.join(OUT_DIR, 'ut_const_start.dat')
    model.save_grid(grid_file, oil_data_file, sol_data_file)
    model.save_hotstart(start_file)
    