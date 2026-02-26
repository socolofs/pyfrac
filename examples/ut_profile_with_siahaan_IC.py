"""
ut_model_profile_start.py
-------------------------

This example uses the UT unsteady fracture model model with some rock
properties specified as a function of depth and read from a CSV file. The
model takes initial conditions for a steady-state solution from the Siahaan
model and runs simulations first without fate-model coupling and then with
fate-model coupling.

The `pyfrac` package contains several models, but one unified user interface
is provided in the `model_coupling` module. Here, we demonstrate using the UT
unsteady fracture model. This model can be used directly from the `ut_model`
module, but instead, we demonstrate the interface provided in the
`model_coupling` module without loss of capability. Also, because the
`model_coupling` module is used, we can seemlessly transfer solution results
from the steady-state Siahaan model to the initial conditions of the UT
unsteady model, and these hydraulic simualations can be used directly with
fate model calculations immediately.

One aspect to be aware of is that the boundary conditions in the `ut_model`
module have different units than the rest of the `pyfrac` module. Using the
`model_coupling` module, we specify the boundary conditions using the same
units as for the Siahaan steady-state model (m^3/m^2/s). If the user decides
to run the UT fracture model directly from the `ut_model` module, be aware
that the same boundary conditions must be provided as kg/m^2/yr.

Because of the highly unsteady nature of these simulations, the model time
step may need to be adjusted to rather small values to get a converged
simulation. The combination below works well for the given rock properties and
boundary conditions; other situations may need different model time steps.

The external file of rock properties may contain the following data in comma
separated values (CSV) format. The first row of each column should contain the
variable name and units in the same format as the `rock_profile_data.csv` file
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

To use these data, we read them using `ut_tools.get_fracture_profile`, and
then we create the `ModelGrid` of the UT model using `ut_tools.grid_from_IC`.
With the `ModelGrid`, we initialize the `CoupledUTModel`.  We run the Siahaan steady-state model using `get_steady_state_IC`, which saves
a hot-start file for the UT unsteady model. Finally, we run the UT unsteady
fracture model with that hot-start file using the `simulate_from_file` method.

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
    
    # The UT model has more than one option for the relative permeability
    # model.  The Siahaan model only has one option, which is equivalent to
    # perm_model = 1 in the UT model.  We set perm_model = 1 here to have 
    # maximum stability.  Other options should also work.
    perm_model = 1
    
    # Use the oil property data provided with PyFrac
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    
    # Select the profile data to use to build the model grid.  Here, we also
    # use data provided with PyFrac.
    profile_fname = os.path.join(DATA_DIR, 'rock_profile_data.csv')
    
    # Choose the simulation reporting and stability parameters...
    # NOTE:  We set N_Max = 30 here to demonstrate the model.  If you want
    # to reach steady state, this number will need to be much larger.
    out_dir = OUT_DIR                 # Output directory
    base_name = 'ut_profile_with_siahaan_IC'  # Output filename prefix
    dt_init = 1.                      # Initial model timestep, s
    N_save = 5                        # Timesteps between saved solutions
    N_show = 5                        # Timesteps between screen dumps
    N_max = 101                       # Total number of timesteps to simulate
                                      # with fate coupling
    N_pre_qsink = 10                  # Timesteps before adding fate
    N_qsink_phase = 10                # Timesteps over which to phase in fate
    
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
    
    # Use the 'ut_tools' to read the profile data
    profile = ut_tools.get_fracture_profile(profile_fname, fc=fc, Pcr=Pcr, 
        S_bkg=S_bkg / 1000.)
    T_seabed = profile.get_values(seafloor, 'temperature') - 273.15

    # Create the model grid object using these profile data
    dz = (reservoir - seafloor) / np.float64(ngrids - 1)
    model_grid = ut_tools.grid_from_profile(
        oil, 
        mass_frac, 
        seafloor, 
        ngrids, 
        dz, 
        T_seabed, 
        w0=w0, 
        tau=tau, 
        fc=fc, 
        Pcr=Pcr, 
        rock_type=rock_type, 
        S_res=S_res / 1000., 
        S_bkg=S_bkg / 1000., 
        profile=profile, 
        perm_model=perm_model
    )   
        
    # Create the coupled model object
    model = model_coupling.CoupledUTModel(model_grid, oil, mass_frac,
        fp_type, qw, qg, qo, qt)

    # Make sure the output directory exists
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)
    
    # Run the Siahaan steady-state model and write the initial conditions to
    # a UT model hot-start file.  In this case, we do not include fate-model
    # coupling.
    coupled_sh_model = model.get_steady_state_IC(OUT_DIR + '/' + base_name,
        oil_data_file, sol_data_file, include_fate=False)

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
        N_max = 500,               # Run to a new steady-state 
        use_variable_phi = True,
        include_fate = False
    )
    
    # Save the present solution as the new hot-start file
    model.save_grid(
        OUT_DIR + '/' + '_grid.yml',
        oil_data_file,
        sol_data_file
    )
    model.save_hotstart(
        OUT_DIR + '/' + '_start.dat'
    )
    
    # Run the steady-state model with fate coupling to determine the increased
    # mass needed to still match the measured boundary conditions.
    coupled_sh_model.simulate()
    
    # Update the UT model flow boundary conditions
    model.update_qp_from_dm(coupled_sh_model.dm[-1])
    
    # Run the UT unsteady model with the latest hot-start file and coupling
    # to fate
    hotstart_fname = OUT_DIR + '/' + base_name + '_start.dat'
    model.simulate_from_file(
        hotstart_fname, 
        out_dir = OUT_DIR + '/',
        base_name = base_name,
        dt_init= dt_init,
        N_save = N_save,
        N_show = N_show,
        N_max = N_max,
        use_variable_phi = True,
        include_fate = True,
        N_pre_qsink = N_pre_qsink,
        N_qsink_phase = N_qsink_phase        
    )
    
    # Plot unsteady model hydraulic solution
    model.plot_hydr_model(fig=1, clf=True)
    
    # Plot the steady-state solution for comparison with future UT unsteady
    # model simulation results
    coupled_sh_model.plot_hydr_model(fig=101, clf=True)
    
    # Plot the default output figures
    #model.plot_hydr_model(fig=20, clf=True)
    
    # And the rock property data
    #model.plot_rock_profiles(fig=30, clf=True)