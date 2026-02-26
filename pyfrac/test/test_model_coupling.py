"""
test_model_coupling.py
----------------------

Test the `model_coupling` module to ensure first, that the individual models
continue to pass their original unit tests after being initialized within
the `CoupledModel` object, and second, that the coupled model runs match
expected results

"""
# S. Socolofsky, Texas A&M University, May 2025, <socolofs@tamu.edu>
from pyfrac import model_coupling, ut_tools

from pyfrac.test import test_eos_tools
from pyfrac.test import test_siahaan_tools
from pyfrac.test import test_siahaan_model
from pyfrac.test import test_fate_model
from pyfrac.test import test_ut_model

import os
import numpy as np
from numpy.testing import assert_approx_equal

DATA_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), '../data'))
OUT_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), './output'))


# ===========================================================================
# Functions to get the information needed by the tests
# ===========================================================================

def gas_oil_flux(qp, fp_type):
    """
    Set the gas and liquid volume fluxes from the total petroleum flux and
    the `fp_type`.
    
    Parameters
    ----------
    qp : float
        Total petroleum volume flux, m^3/m^2/s
    fp_type : float
        A flag indicating the dominant phase of the mixture:  0 = gas,
        1 = liquid.  Any other value will be evaluated as a mixture.  Here,
        the flux will be returned in the liquid phase, and the models will
        utilize in situ flash calculations to determine the gas and liquid
        fractions.

    Returns
    -------
    qg : float
        Flux of petroleum gas, m^3/m^2/s
    qo : float
        Flux of petroleum liquid, m^3/m^2/s

    """
    if fp_type == 0:
        # This is single-phase gas
        qg = qg
        qo = 0.

    elif fp_type == 0:
        # This is single-phase oil
        qg = 0.
        qo = qp

    else:
        # This is mixed-phase petroleum...assume the user specified liquid 
        # volume flux
        qg = 0.
        qo = qp

    return (qg, qo)

def get_shmodel_inputs(case):
    """
    Get the input parameters needed to create a coupled model of the 
    Siahaan steady-state model.  The Siahaan steady-state model can be 
    initialized from a set of constant input value or from a file of 
    rock profile data.  This functions facilitates getting user input
    for either case through the `constants` boolean flag:  `True` = 
    data from constant user input and `False` = gets model data from
    the profile of rock properties distribtued in the `../data` directory.

    Parameters
    ----------
    case : str
        A flag indicating whether to select the models that are initialized
        from constant user input (`constants) or from a profile of rock 
        property data (`file`)

    Returns
    -------
    geo_sequence : list
        A list containing one or more `FractureRock` or `Reservoir` objects
        from the `siahaan_model` module.  These objects define the rock 
        properties in a structure accessible by the `siahaan_model`.  
    oil : dbm.FluidMixture
        A `dbm` module `FluidMixture` object that contains the equations of 
        state for the oil
    mass_frac : ndarray
        An array of mass fractions for each component of the petroleum fluid
        mixture, --    
    fp_type : float
        A flag indicating the dominant phase of the mixture:  0 = gas,
        1 = liquid.  Any other value will be evaluated as a mixture.  Here,
        the flux will be returned in the liquid phase, and the models will
        utilize in situ flash calculations to determine the gas and liquid
        fractions.
    qw : float
        Volume flux of water at the seabed, m^3/m^2/s
    qg : float
        Flux of petroleum gas, m^3/m^2/s
    qo : float
        Flux of petroleum liquid, m^3/m^2/s
    delta_s : float
        Step size to use in creating the numerical grid for the hydraulic
        model, m
    dx : float
        Grid size in the horizontal direction along the face of the fracture,
        m
    dy : float
        Grid size mutually orthogonal to `delta_s` and `dx`, mfp_type : int
        A flag indicating the fluid phase to track:  0 = gas, 1 = liquid
    t_diss : float
        The time scale for the mass transfer model, d; if `None`, the 
        default value in the `ModelParams` will be used
    tau : float
        The tortuosity, --; if `None`, the default value in the `ModelParams`
        object will be used.
    full_echo : bool
        A flag indicating whether to print all possible message to the screen
        (`True`), or only key messages (`False`).

    """
    # Get the oil object
    composition, mass_frac, oil, oil_data, oil_units = \
        test_eos_tools.get_oil_model()

    # Get the model boundary conditions
    qp, qw, fp_type = \
        test_siahaan_model.siahaan_boundary_conditions()

    if case == 'constants':
        # Create a TwoPhaseModel object from constant input data
        seafloor, reservoir, w0, beta, E, fc, ph_0, Tgrad, T0 = \
            test_siahaan_model.siahaan_constant_params()
        geo_sequence, delta_s, dx, dy = \
            test_siahaan_model.get_input_data_from_constants(seafloor, 
                reservoir, w0, beta, E, fc, ph_0, Tgrad, T0)
    elif case == 'file':
        # Create a TwoPhaseModel object from file profile data
        seafloor, reservoir, w0, fc, profile_fname = \
            test_siahaan_tools.siahaan_file_params()
        geo_sequence, delta_s, dx, dy = \
            test_siahaan_tools.get_input_data_from_file(seafloor, reservoir, 
            w0, fc, profile_fname)

    # Get the corresponding inputs to the fate model 
    t_diss, tau = test_fate_model.get_input_options()
    full_echo = False

    # Get fluxes for gas and liquid petroleum
    qg, qo = gas_oil_flux(qp, fp_type)

    return (geo_sequence, oil, mass_frac, fp_type, qw, qg, qo, delta_s, dx, 
        dy, t_diss, tau, full_echo)

def coupled_sim_results():
    """
    Record the results for a coupled model simulation.  Here, we only test
    model coupling when initializing the hydraulic model from a profile of
    rock properties, and we set relatively course model convergence 
    criteria

    """
    shc_results = {
        'err_bc' : 6.987162949260242e-05,
        'iter_bc' : 3,
        'err_coupled' : 0.,
        'iter_coupled' : 2,
        'dm' : 0.00020034059087912842,
        'dq' : 3.8448806638502475e-10,
        'pw_r' : 36380620.25711874,
        'pp_r' : 36380754.48328819,
        'w_r' : 0.0005215078422035934,
        'Sw_r' : 0.10000000020304722,
        'Ta_r' : 297.2578072123076,
        'Sa_r' : 35.,
        'comp_masses_r' : np.array(
           [4.61565953e-07, 3.37368032e-05, 2.90873865e-04, 2.49367316e-05,
       1.00866893e-05, 6.65947027e-06, 6.31861844e-06, 4.55326812e-06,
       5.40979019e-06, 1.49665123e-05, 1.20582592e-05, 2.99975028e-07,
       1.22774830e-05, 2.94355958e-05, 2.26733041e-06, 7.77690314e-06,
       3.98753036e-06, 2.15989983e-08, 2.36049730e-04, 1.60377996e-03,
       8.19521873e-04, 2.48001480e-03
       ]),
        'mp_r' : 0.005605494352821485,
        'mw_r' : 9.08752536264282e-43,
        'z_r' : 3193.43,
        'soln_index' : 5,
        't' : 1979.6401937134306,
        'y' : np.array(
           [3.63139139e-02, 1.54538746e-07, 1.12946469e-05, 9.73887887e-05,
       8.34927236e-06, 3.37721027e-06, 2.22971692e-06, 2.11559323e-06,
       1.52452072e-06, 1.81130060e-06, 5.01107299e-06, 4.03733454e-06,
       1.00437345e-07, 4.11073484e-06, 9.85559741e-06, 7.59145351e-07,
       2.60385510e-06, 1.33510102e-06, 7.23175549e-09, 7.90339396e-05,
       5.36976037e-04, 2.74391512e-04, 8.30356131e-04, 1.11507287e+03
        ])
    }
    fate_ic_results = {
        'y0' : np.array(
           [0.00000000e+00, 1.54541061e-07, 1.12957235e-05, 9.73901031e-05,
       8.34929208e-06, 3.37721546e-06, 2.22971732e-06, 2.11559365e-06,
       1.52452078e-06, 1.81130066e-06, 5.01107302e-06, 4.03733454e-06,
       1.00437345e-07, 4.11073484e-06, 9.85559741e-06, 7.59145351e-07,
       2.60385510e-06, 1.33510102e-06, 7.23175549e-09, 7.90339396e-05,
       5.36976037e-04, 2.74391512e-04, 8.30356131e-04, 1.11507717e+03
       ]),
        'm0_dot' : 0.005605494352821484
    }

    return shc_results, fate_ic_results

def ut_start_soln():
    """
    Create a dictionary of key model results after simulating ten steps
    of the `ut_model` initialized from a cold start of constant input
    data.  We test the data normally displayed in the table of model results
    during a simulation and compare the results at the first and last grid
    cell.
    
    This solution is very slightly different from the equivalent solution in 
    the `test_ut_model` script.  This is because in the `test_ut_model` 
    script, the fluid density is computed from a different hydrostatic 
    pressure than is used in the actual model simulation; whereas, in the
    `coupled_model` module, boundary conditions are volume flux, and the
    mass flux is computed using a fluid density that matches that used in
    the model.  

    """
    ut_soln = {
        'T' : np.array([ 4.333     , 23.40605583750005]),
        'pw' : np.array([26760169.79955   , 33000215.797158808]),
        'pc' : np.array([144., 222.9583222177981]),
        'frac' : np.array([1, 1]), 
        'ap' : np.array([0.001, 0.0006458606190054336]),
        'sw' : np.array([1., 0.8024287864970253]),
        'sg' : np.array([0., 0.]),
        'so' : np.array([0., 0.1975712135029747]),
        'cl' : np.array([0.035, 0.035]),
        'cm' : np.array([0.        , 0.0028236751884626408]),
        'dno' : np.array([0., 850.4638583620338]),
        'dng' : np.array([0., 0.]),
        'kx_oil' : np.array([9.057971014492754e-12, 3.778405246214509e-12]),
        'indc2' : np.array([1, 3])
    }

    return ut_soln

def ut_hotstart_soln():
    """
    Create a dictionary of key model results after simulating 31 steps
    of the `ut_model` initialized from a hotstart file.  We test the data 
    normally displayed in the table of model results during a simulation and 
    compare the results at the first and last grid cell.

    This solution is very slightly different from the equivalent solution in 
    the `test_ut_model` script.  This is because in the `test_ut_model` 
    script, the fluid density is computed from a different hydrostatic 
    pressure than is used in the actual model simulation; whereas, in the
    `coupled_model` module, boundary conditions are volume flux, and the
    mass flux is computed using a fluid density that matches that used in
    the model.  
    
    """
    ut_soln = {
        'T' : np.array([ 4.33, 30.5 ]),
        'pw' : np.array([20502900.        , 29376850.030970395]),
        'pc' : np.array([144.        , 357.050457913892]),
        'frac' : np.array([1, 1]), 
        'ap' : np.array([0.001    , 0.00040330434202867686]),
        'sw' : np.array([1.        , 0.20010482640424976]),
        'sg' : np.array([0., 0.]),
        'so' : np.array([0.        , 0.7998951735957502]),
        'cl' : np.array([0.035     , 0.035]),
        'cm' : np.array([0.        , 0.0024713984561337593]),
        'dno' : np.array([0., 843.3004991011699]),
        'dng' : np.array([0., 0.]),
        'kx_oil' : np.array([1.00000000e-11, 1.6265439229918394e-12]),
        'indc2' : np.array([1, 3])
    }

    return ut_soln



def ut_coupled_soln():
    """
    Create a dictionary of key model results after simulating 21 steps
    of the `ut_model` initialized from a hotstart file and coupled to the
    fate model.  

    """
    ut_soln = {
        'T' : np.array([ 4.33, 30.5 ]),
        'pw' : np.array([20502900.        , 29413975.138488285]),
        'pc' : np.array([144.        , 355.42374383792327]),
        'frac' : np.array([1, 1]), 
        'ap' : np.array([0.001   , 0.00040515019746588854]),
        'sw' : np.array([1.        , 0.20010367099043758]),
        'sg' : np.array([0., 0.]),
        'so' : np.array([0.        , 0.7998963290095624]),
        'cl' : np.array([0.035     , 0.035]),
        'cm' : np.array([0.        , 0.002472956119374096]),
        'dno' : np.array([0., 843.3254625820963]),
        'dng' : np.array([0., 0.]),
        'kx_oil' : np.array([1.00000000e-11, 1.641466825066485e-12]),
        'indc2' : np.array([1, 3])
    }

    return ut_soln


# ===========================================================================
# Functions to implement repeated tests
# ===========================================================================

def check_CoupledSHModel_attr(model, geo_sequence, oil, mass_frac, fp_type, 
        qw, qg, qo, delta_s, dx, dy, t_diss, tau, full_echo):
    """
    Check that the model attributes are initialized correctly for the 
    `CoupledSHModel`.
    
    Parameters
    ----------
    model : CoupledSHModel
        A `CoupledSHModel` object that has been initialized for running 
        coupled simulations of the Siahaan steady-state model and the 
        fate model
    geo_sequence : list
        A list containing one or more `FractureRock` or `Reservoir` objects
        from the `siahaan_model` module.  These objects define the rock 
        properties in a structure accessible by the `siahaan_model`.  
    oil : dbm.FluidMixture
        A `dbm` module `FluidMixture` object that contains the equations of 
        state for the oil
    mass_frac : ndarray
        An array of mass fractions for each component of the petroleum fluid
        mixture, --    
    fp_type : float
        A flag indicating the dominant phase of the mixture:  0 = gas,
        1 = liquid.  Any other value will be evaluated as a mixture.  Here,
        the flux will be returned in the liquid phase, and the models will
        utilize in situ flash calculations to determine the gas and liquid
        fractions.
    qw : float
        Volume flux of water at the seabed, m^3/m^2/s
    qg : float
        Flux of petroleum gas, m^3/m^2/s
    qo : float
        Flux of petroleum liquid, m^3/m^2/s
    delta_s : float
        Step size to use in creating the numerical grid for the hydraulic
        model, m
    dx : float
        Grid size in the horizontal direction along the face of the fracture,
        m
    dy : float
        Grid size mutually orthogonal to `delta_s` and `dx`, mfp_type : int
        A flag indicating the fluid phase to track:  0 = gas, 1 = liquid
    t_diss : float
        The time scale for the mass transfer model, d; if `None`, the 
        default value in the `ModelParams` will be used
    tau : float
        The tortuosity, --; if `None`, the default value in the `ModelParams`
        object will be used.
    full_echo : bool
        A flag indicating whether to print all possible message to the screen
        (`True`), or only key messages (`False`).

    """
    # Check that all attributes are initialized correctly
    if fp_type == 0:
        assert model.qg == qg + qo
        assert model.qo == 0.
    else:
        assert model.qg == 0.
        assert model.qo == qg + qo
    assert isinstance(model.qt, type(None))
    assert isinstance(model.geo_sequence[0], type(geo_sequence[0]))
    assert model.qp == qg + qo
    assert model.delta_s == delta_s
    assert model.dx == dx
    assert model.dy == dy
    assert isinstance(model.oil, type(oil))
    for i in range(len(model.res_mass_frac)):
        assert model.res_mass_frac[i] == mass_frac[i]
    assert model.fp_type == fp_type
    assert model.qw == qw
    assert model.t_diss == t_diss
    assert model.tau == tau
    assert model.full_echo == full_echo
    assert not model.hydr_sim_stored
    assert not model.fate_sim_stored

    # Check that the ModelParams object for the fate model is set up
    # correctly
    test_fate_model.check_ModelParams(model.p_fate)

    # Check that the `FateModel` object inside the `CoupledSHModel` is 
    # initialized correctly
    fate_model = model.fate_model
    assert isinstance(fate_model.oil, type(oil))
    for i in range(len(fate_model.mass_frac)):
        assert fate_model.mass_frac[i] == mass_frac[i]
    assert fate_model.fp_type == fp_type
    assert not fate_model.full_echo
    test_fate_model.check_ModelParams(fate_model.p)
    assert fate_model.t0 == 0.
    assert isinstance(fate_model.s_max, type(None))
    assert not fate_model.random_walk
    assert not fate_model.sim_stored


def check_CoupledSHModel_constant(model, geo_sequence, oil, mass_frac, fp_type, 
        qw, qg, qo, delta_s, dx, dy, t_diss, tau, full_echo):
    """
    Check that the `CoupledSHModel` based on constant user input to the 
    hydraulic model is set up correctly 

    Parameters
    ----------
    model : CoupledSHModel
        A `CoupledSHModel` object that has been initialized for running 
        coupled simulations of the Siahaan steady-state model and the 
        fate model
    geo_sequence : list
        A list containing one or more `FractureRock` or `Reservoir` objects
        from the `siahaan_model` module.  These objects define the rock 
        properties in a structure accessible by the `siahaan_model`.  
    oil : dbm.FluidMixture
        A `dbm` module `FluidMixture` object that contains the equations of 
        state for the oil
    mass_frac : ndarray
        An array of mass fractions for each component of the petroleum fluid
        mixture, --    
    fp_type : float
        A flag indicating the dominant phase of the mixture:  0 = gas,
        1 = liquid.  Any other value will be evaluated as a mixture.  Here,
        the flux will be returned in the liquid phase, and the models will
        utilize in situ flash calculations to determine the gas and liquid
        fractions.
    qw : float
        Volume flux of water at the seabed, m^3/m^2/s
    qg : float
        Flux of petroleum gas, m^3/m^2/s
    qo : float
        Flux of petroleum liquid, m^3/m^2/s
    delta_s : float
        Step size to use in creating the numerical grid for the hydraulic
        model, m
    dx : float
        Grid size in the horizontal direction along the face of the fracture,
        m
    dy : float
        Grid size mutually orthogonal to `delta_s` and `dx`, mfp_type : int
        A flag indicating the fluid phase to track:  0 = gas, 1 = liquid
    t_diss : float
        The time scale for the mass transfer model, d; if `None`, the 
        default value in the `ModelParams` will be used
    tau : float
        The tortuosity, --; if `None`, the default value in the `ModelParams`
        object will be used.
    full_echo : bool
        A flag indicating whether to print all possible message to the screen
        (`True`), or only key messages (`False`).

    """
    # Check all of the initialization attributes
    check_CoupledSHModel_attr(model, geo_sequence, oil, mass_frac, fp_type, 
        qw, qg, qo, delta_s, dx, dy, t_diss, tau, full_echo)

    # Get the inputs to the hydraulic model for checking the FractureRock
    # object (geo_sequence elements)
    seafloor, reservoir, w0, beta, E, fc, ph_0, Tgrad, T0 = \
        test_siahaan_model.siahaan_constant_params()
    geo_sequence, delta_s, dx, dy = \
        test_siahaan_model.get_input_data_from_constants(seafloor, reservoir, 
            w0, beta, E, fc, ph_0, Tgrad, T0)

    fr_results = test_siahaan_model.return_fr_constant_results()

    # Check that the FractureRock object is correct...in the main model
    # object
    test_siahaan_tools.check_FractureRock(model.geo_sequence[0], fr_results, 
        seafloor, reservoir, w0, beta=beta, E=E, fc=fc, ph_0=ph_0, 
        sigma_0=ph_0, Tgrad=Tgrad, T0=T0)

    # And in the model.hydr_model object
    test_siahaan_tools.check_FractureRock(model.hydr_model.geo_sequence[0], 
        fr_results, seafloor, reservoir, w0, beta=beta, E=E, fc=fc, 
        ph_0=ph_0, sigma_0=ph_0, Tgrad=Tgrad, T0=T0)
    assert not model.hydr_model.sim_stored

    # Run a simulation of the hydraulic model and check the results
    model.run_hydr_model(hydr_init=True)
    ic_results = test_siahaan_model.model_ic(qg + qo, qw,
        geo_sequence[0].w0, dy, geo_sequence[0].Swirr)
    sim_results = test_siahaan_model.model_constant_sim()
    test_siahaan_model.check_model_ic(model.hydr_model, seafloor, reservoir,
        delta_s, qw, qg + qo, mass_frac, oil, fp_type, dx, dy, ic_results)
    test_siahaan_model.check_model_sim(sim_results, model.hydr_model)

    # Run a simulation again using a different entry point from the 
    # CoupledSHModel object
    model.single_coupled_pass(hydr_init=True, dm_fate=0.)
    test_siahaan_model.check_model_ic(model.hydr_model, seafloor, reservoir,
        delta_s, qw, qg + qo, mass_frac, oil, fp_type, dx, dy, ic_results)
    test_siahaan_model.check_model_sim(sim_results, model.hydr_model)

    # Run the fate model using input from a simulation of the hydraulic model
    model.run_fate_model(dm_fate=0.)

    ic_results, soln_results = test_fate_model.sim_results_from_constants()
    test_fate_model.check_Model_sim_from_siahaan(model.fate_model.model, 
        ic_results, soln_results, 0., model.fate_model.model.s0, oil, 
        mass_frac, 0., 296.55605584, model.p_fate)

    # Run a simulation again using a different entry point from the 
    # CoupledSHModel object
    model.single_coupled_pass(hydr_init=True, dm_fate=0.)
    test_fate_model.check_Model_sim_from_siahaan(model.fate_model.model, 
        ic_results, soln_results, 0., model.fate_model.model.s0, oil, 
        mass_frac, 0., 296.55605584, model.p_fate)

def check_CoupledSHModel_file(model, geo_sequence, oil, mass_frac, fp_type, 
        qw, qg, qo, delta_s, dx, dy, t_diss, tau, full_echo):
    """
    Check that the `CoupledSHModel` based on a profile of rock properties as 
    input to the hydraulic model is set up correctly 

    Parameters
    ----------
    model : CoupledSHModel
        A `CoupledSHModel` object that has been initialized for running 
        coupled simulations of the Siahaan steady-state model and the 
        fate model
    geo_sequence : list
        A list containing one or more `FractureRock` or `Reservoir` objects
        from the `siahaan_model` module.  These objects define the rock 
        properties in a structure accessible by the `siahaan_model`.  
    oil : dbm.FluidMixture
        A `dbm` module `FluidMixture` object that contains the equations of 
        state for the oil
    mass_frac : ndarray
        An array of mass fractions for each component of the petroleum fluid
        mixture, --    
    fp_type : float
        A flag indicating the dominant phase of the mixture:  0 = gas,
        1 = liquid.  Any other value will be evaluated as a mixture.  Here,
        the flux will be returned in the liquid phase, and the models will
        utilize in situ flash calculations to determine the gas and liquid
        fractions.
    qw : float
        Volume flux of water at the seabed, m^3/m^2/s
    qg : float
        Flux of petroleum gas, m^3/m^2/s
    qo : float
        Flux of petroleum liquid, m^3/m^2/s
    delta_s : float
        Step size to use in creating the numerical grid for the hydraulic
        model, m
    dx : float
        Grid size in the horizontal direction along the face of the fracture,
        m
    dy : float
        Grid size mutually orthogonal to `delta_s` and `dx`, mfp_type : int
        A flag indicating the fluid phase to track:  0 = gas, 1 = liquid
    t_diss : float
        The time scale for the mass transfer model, d; if `None`, the 
        default value in the `ModelParams` will be used
    tau : float
        The tortuosity, --; if `None`, the default value in the `ModelParams`
        object will be used.
    full_echo : bool
        A flag indicating whether to print all possible message to the screen
        (`True`), or only key messages (`False`).
        
    """
    # Check all of the initialization attributes
    check_CoupledSHModel_attr(model, geo_sequence, oil, mass_frac, fp_type, 
        qw, qg, qo, delta_s, dx, dy, t_diss, tau, full_echo)

    # Get the inputs to the hydraulic model for checking the FractureRock
    # object (geo_sequence elements)
    seafloor, reservoir, w0, fc, profile_fname = \
        test_siahaan_tools.siahaan_file_params()
    geo_sequence, delta_s, dx, dy = \
        test_siahaan_tools.get_input_data_from_file(seafloor, reservoir, w0, 
        fc, profile_fname)

    # Set the expected results for each method
    fr_results = test_siahaan_tools.return_fr_file_results()

    # Check that the FractureRock object is correct...in the main model
    # object
    test_siahaan_tools.check_FractureRock(geo_sequence[0], fr_results, 
        seafloor, reservoir, w0, fc=fc, s_f='s', m_f='m', Shmin_f='shmin', 
        E='Youngs Modulus', Tz_f='temperature')

    # And in the model.hydr_model object
    test_siahaan_tools.check_FractureRock(geo_sequence[0], fr_results, 
        seafloor, reservoir, w0, fc=fc, s_f='s', m_f='m', Shmin_f='shmin', 
        E='Youngs Modulus', Tz_f='temperature')
    assert not model.hydr_model.sim_stored

    # Run a simulation of the hydraulic model and check the results
    model.run_hydr_model(hydr_init=True)
    ic_results = test_siahaan_model.model_ic(qg + qo, qw,
        geo_sequence[0].w0, dy, geo_sequence[0].Swirr)
    sim_results = test_siahaan_model.model_file_sim()
    test_siahaan_model.check_model_ic(model.hydr_model, seafloor, reservoir,
        delta_s, qw, qg + qo, mass_frac, oil, fp_type, dx, dy, ic_results)
    test_siahaan_model.check_model_sim(sim_results, model.hydr_model)

    # Run a simulation again using a different entry point from the 
    # CoupledSHModel object
    model.single_coupled_pass(hydr_init=True, dm_fate=0.)
    test_siahaan_model.check_model_ic(model.hydr_model, seafloor, reservoir,
        delta_s, qw, qg + qo, mass_frac, oil, fp_type, dx, dy, ic_results)
    test_siahaan_model.check_model_sim(sim_results, model.hydr_model)

    # Run the fate model using input from a simulation of the hydraulic model
    model.run_fate_model(dm_fate=0.)
    ic_results, soln_results = test_fate_model.sim_results_from_file()
    test_fate_model.check_Model_sim_from_siahaan(model.fate_model.model, 
        ic_results, soln_results, 0., model.fate_model.model.s0, oil, 
        mass_frac, 0., 297.25780721, model.p_fate)

    # Run a simulation again using a different entry point from the 
    # CoupledSHModel object
    model.single_coupled_pass(hydr_init=True, dm_fate=0.)
    test_fate_model.check_Model_sim_from_siahaan(model.fate_model.model, 
        ic_results, soln_results, 0., model.fate_model.model.s0, oil, 
        mass_frac, 0., 297.25780721, model.p_fate)

def check_CoupledSHModel_convergence(model, results):
    """
    Check the model convergence criteria for a coupled model run of the 
    Siahaan steady-state model initialized with rock profile data

    Parameters
    ----------
    model : CoupledSHModel
        The coupled model object that contains the simulation
    results : dict
        A dictionary of expected model results

    """
    # Check that the convergence statistics match the expected results
    assert_approx_equal(model.err_bc, results['err_bc'], significant = 6)
    assert model.iter_bc == results['iter_bc']
    assert_approx_equal(model.err_coupled, results['err_coupled'], 
        significant = 6)
    assert model.iter_coupled == results['iter_coupled']
    assert_approx_equal(model.dm[-1], results['dm'], significant = 6)
    assert_approx_equal(model.dq[-1], results['dq'], significant = 6)


# ===========================================================================
# Unit tests
# ===========================================================================

def test_individual_SHModels():
    """
    Test running a single simulation for the hydraulic and fate models using
    the interface in the `CoupledSHModel` object.  We initialize the 
    hydraulic model using both the constant user input and a file of rock
    profile data provided in the `../data` diretory.

    To the extent possible, this function uses expected model results and
    assertion statements in the `test_siahaan_model` and `test_fate_model`
    files to check the results are accurate.

    """
    # Test initializing the hydraulic model either with constant user input
    # or with a profile of rock properties
    cases = ['constants', 'file']

    for case in cases:
        # Get the model initialization data 
        geo_sequence, oil, mass_frac, fp_type, qw, qg, qo, delta_s, dx, \
            dy, t_diss, tau, full_echo = get_shmodel_inputs(case)

        # Create the coupled model object
        sh_model = model_coupling.CoupledSHModel(geo_sequence, oil, mass_frac, 
            fp_type, qw, qg + qo, delta_s, dx, dy, t_diss, tau, full_echo)

        # Check the initialization and simulations
        if case == 'constants':

            # Check the object and simulations
            check_CoupledSHModel_constant(sh_model, geo_sequence, oil, 
                mass_frac, fp_type, qw, qg, qo, delta_s, dx, dy, t_diss, tau, 
                full_echo)

        elif case == 'file':

            # Check the object and simulation
            model = check_CoupledSHModel_file(sh_model, geo_sequence, oil, 
                mass_frac, fp_type, qw, qg, qo, delta_s, dx, dy, t_diss, tau, 
                full_echo)

def test_individual_UTModels():
    """
    Test running simulations of the UT unsteady fracture model using the
    interface in the `CoupledUTModel` object.  We test running the model 
    from a cold or hot start.  In this set of tests, we do not run any fate
    simulations; rather, we repeat the tests from the `test_ut_model` file.

    """
    # To initialize a `CoupledUTModel`, we need fate model parameters
    # event though we are not planning to run the fate model here...
    # Get those from the `test_fate_model` script
    t_diss, tau = test_fate_model.get_input_options()
    full_echo = False
    fp_type = 2

    # Make sure the output directory exists where we will output the 
    # UT model simulation file data
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)

    # Test simulating the UT model either from a cold or hot start
    cases = ['cold_start', 'hot_start']
    for case in cases:

        # Get the model initialization data
        if case == 'cold_start':
            ut_start, ut_sim_inputs = test_ut_model.ut_model_constant_inputs(
                conv2mass_flux=False
            )

            # The CoupledUTModel has a different interface to the inputs; hence,
            # we need a few more fundamental variables
            seafloor, reservoir, w0, beta, E, fc, ph_0, grad_T, T_seabed = \
                test_siahaan_model.siahaan_constant_params()
            qt, ngrids, delta_s, dy, dx, rock_type, row, slope, S_bkg, S_res, \
                Pcr, tau = test_ut_model.ut_model_from_constants(seafloor, 
                reservoir)

        elif case == 'hot_start':
            ut_start, ut_sim_inputs = test_ut_model.ut_model_file_inputs(
                conv2mass_flux=False
            )

            # Kehua You's hot-start file is based on default values of the
            # rock properties in the `ut_model`
            w0 = 0.001
            beta = 2071.43 * 9.81
            fc = 0.005
            tau = 4.166666666666667

        # Compute the Modulus of elasticity that should be used (the UT
        # model is initialized by C_frac)
        E = 1. / (ut_start['C_frac_0'] * fc)
        
        # Create the model grid object
        if case == 'cold_start':
            # Use specified initial conditions
            model_grid = ut_tools.grid_from_data(
                ut_start['fluids'].fluid,
                ut_start['mass_frac'],
                ut_start['seafloor'], 
                ut_start['col'], 
                ut_start['dx_0'], 
                ut_start['surf_T'],
                w0,
                tau,
                E,
                fc,
                ut_start['Pcr_0'],
                beta,
                ut_start['rock_type'],
                ut_start['Tgrad'],
                ut_start['T_res'],
                ut_start['S_res'],
                ut_start['S_bkg'],          
                ut_start['profile']       
            )
        
        elif case == 'hot_start':
            # Use some data from the hot-start file
            model_grid = ut_tools.grid_from_hotstart(
                ut_sim_inputs['load_file'], 
                ut_start['fluids'].fluid,
                ut_start['mass_frac'],
                ut_start['seafloor'],
                tau,
                E,
                fc,
                ut_start['Pcr_0'],
                beta,
                ut_start['rock_type'],
                ut_start['Tgrad'],
                ut_start['profile']  
            )

        # Create the coupled model object...note that the Model does
        # not initialize the ModelGrid object until inside the simulate()
        # function; hence, we cannot test the build_results here...assume 
        # they are fine if the simulation results are correct
        ut_model = model_coupling.CoupledUTModel(
            model_grid,
            ut_start['fluids'].fluid, 
            ut_start['mass_frac'], 
            fp_type, 
            ut_sim_inputs['qw'], 
            ut_sim_inputs['qg'], 
            ut_sim_inputs['qo'] * 2.5e-4 / (0.001 * 0.9), 
            ut_sim_inputs['qt'],
            t_diss = t_diss, 
            tau = tau, 
            full_echo = full_echo
        )
        
        # Make sure the output directory exists where we will output the 
        # UT model simulation file data
        if not os.path.exists(OUT_DIR):
            os.mkdir(OUT_DIR)
        
        # Run a simulation
        if case == 'cold_start':
            # From specified initial conditions
            ut_model.simulate_from_IC(
                out_dir=ut_sim_inputs['out_dir'],
                base_name='ut_nofate_cold_start',
                t_init=ut_sim_inputs['curr_t'],
                dt_ini=ut_sim_inputs['dt_ini'],
                N_save=ut_sim_inputs['N_save'], 
                N_show=ut_sim_inputs['N_show'], 
                N_max=ut_sim_inputs['N']
            )
            # Get the expected solution for testing.
            ut_soln = ut_start_soln()

        elif case == 'hot_start':
            # From a hot-start file
            ut_model.simulate_from_file(
                ut_sim_inputs['load_file'], 
                out_dir=ut_sim_inputs['out_dir'],
                base_name='ut_nofate_hot_start',
                t_init=ut_sim_inputs['curr_t'], 
                dt_init=ut_sim_inputs['dt_ini'], 
                N_init=ut_sim_inputs['curr_timestep'], 
                N_save=ut_sim_inputs['N_save'], 
                N_show=ut_sim_inputs['N_show'], 
                N_max=ut_sim_inputs['N'], 
                include_fate=False
            )

            # Get the expected solution for testing
            ut_soln = ut_hotstart_soln()

        # Check if the simulation results are correct
        test_ut_model.check_ut_sim(
            ut_model.hydr_model, 
            ut_model.hydr_model.col, 
            ut_soln
        )

def test_CoupledSHModel_sim():
    """
    Test the converged, coupled solution of the Siahaan steady-state hydraulic
    model and the fate model.  Other tests throughtout this testing package
    thorough test initializing the fate model from both constant user input
    and from a profile of rock properties.  Here, we only test the case of
    initializing the hydraulic model from the profile of rock properties 
    provided in the `../data` directory.

    We impose course convergence tolerances and a limited number of iterations
    to converge the models in order to ensure the tests do not take too long
    to complete.  As long as the model iterates through each nested loop at 
    least once, we have adequately tested the model coupling.  If the final
    model results match the expected model results, then we have also ensured
    that the iterations and convergence are also working as expected.  For 
    actual simulations where we desire better converged data, we would allow
    more iterations and set stricter convergence criteria

    """
    # Get the model initialization data 
    geo_sequence, oil, mass_frac, fp_type, qw, qg, qo, delta_s, dx, \
        dy, t_diss, tau, full_echo = get_shmodel_inputs('file')

    # Create the coupled model object
    sh_model = model_coupling.CoupledSHModel(geo_sequence, oil, mass_frac, 
        fp_type, qw, qg + qo, delta_s, dx, dy, t_diss, tau, full_echo)

    # Run a coupled moddel simulation
    max_iter_bc = 4
    toler_bc = 1.e-2
    max_iter_coupled = 10
    toler_coupled = 1.e-2
    sh_model.simulate(max_iter_bc, toler_bc, max_iter_coupled, toler_coupled)

    # Get the expected results
    shc_results, fate_ic_results = coupled_sim_results()

    # Since we used the same dictionary labels as in the other tests, we can
    # reuse the checking functions from the test_fate_model and 
    # test_siahaan_model scripts
    check_CoupledSHModel_convergence(sh_model, shc_results)
    test_siahaan_model.check_model_sim(shc_results, sh_model.hydr_model)
    test_fate_model.check_Model_sim_from_siahaan(sh_model.fate_model.model,
        fate_ic_results, shc_results, 0., sh_model.fate_model.s0, oil, 
        mass_frac, 0., sh_model.fate_model.T0, sh_model.p_fate)

def test_CoupledUTModel_sim():
    """
    Test the solution of the UT unsteady fracture model coupled to the fate
    model.  This is only implemented for the hot-start case, as it would be 
    too unstable to couple fate with the initiation of a fracture from a 
    solid matrix initial condition.

    We use the hotstart file provided by Kehua You for the steady-state 
    fracture before coupling the fate model.  We allow the hydraulic model
    to run some few time-steps after hot start, but for initializing the 
    fate model, and we phase the fate model solution in over a finite 
    number of time steps.  This runs long enough that the fully coupled 
    system runs at least 10 time steps before stopping.

    """
    # Get the parameter values for the fate model
    t_diss, tau = test_fate_model.get_input_options()
    full_echo = False
    fp_type = 2

    # Make sure the output directory exists where we will output the 
    # UT model simulation file data
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)

    # Get the hydraulic model parameters corresponding to the hotstart file
    ut_start, ut_sim_inputs = test_ut_model.ut_model_file_inputs(
        conv2mass_flux=False
    )

    # The CoupledUTModel interface is different from the ut_model; hence,
    # we need to specify a few more inputs.  Use the values corresponding
    # to the hotstart file
    w0 = 0.001
    beta = 2071.43 * 9.81
    fc = 0.005
    tau = 4.166666666666667
    E = 1. / (ut_start['C_frac_0'] * fc)
    
    # Get the model grid from the hot-start file
    model_grid = ut_tools.grid_from_hotstart(
        ut_sim_inputs['load_file'], 
        ut_start['fluids'].fluid,
        ut_start['mass_frac'],
        ut_start['seafloor'],
        tau,
        E,
        fc,
        ut_start['Pcr_0'],
        beta,
        ut_start['rock_type'],
        ut_start['Tgrad'],
        ut_start['profile']  
    )
    
    # Create the coupled model object
    model = model_coupling.CoupledUTModel(
        model_grid,
        ut_start['fluids'].fluid, 
        ut_start['mass_frac'], 
        fp_type, 
        ut_sim_inputs['qw'], 
        ut_sim_inputs['qg'], 
        ut_sim_inputs['qo'] * 2.5e-4 / (0.001 * 0.9), 
        ut_sim_inputs['qt'], 
        t_diss = t_diss, 
        tau = tau, 
        full_echo = full_echo
    )    
    
    # Make sure the output directory exists where we will output the 
    # UT model simulation file data
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)
    
    # Run the model with fate model coupling
    model.simulate_from_file(
        ut_sim_inputs['load_file'], 
        out_dir=ut_sim_inputs['out_dir'],
        base_name='ut_fate_hotstart',
        t_init=ut_sim_inputs['curr_t'], 
        dt_init=30*60.,
        N_init=ut_sim_inputs['curr_timestep'], 
        N_save=ut_sim_inputs['N_save'], 
        N_show=ut_sim_inputs['N_show'], 
        N_max=ut_sim_inputs['curr_timestep'] + 24, 
        include_fate=True,
        N_pre_qsink=2,
        N_qsink_phase=5
    )
    
    # Get the expected solution for testing
    ut_soln = ut_coupled_soln()

    # Check if the simulation results are correct
    test_ut_model.check_ut_sim(
        model.hydr_model, 
        model.hydr_model.col, 
        ut_soln
    )

def test_SH_to_UT():
    """
    Test creating UT simulation objects from the Siahaan model. 
    
    The Siahaan model can be used to create two types of input to the UT 
    model.  First, the `geo_sequence`, which contains a `FractureRock` object
    can be used to create a `ut_model.ModelGrid` object.  After that, a 
    `ut_model` simulation could be run from initial conditions.  Second, a
    converged Siahaan model solution can be written to a `ut_model` hot-start
    file, which can be used to continue the simulation in the `ut_model`.
    This function tests performing these functions, but does not check all
    results.
    
    We apply these test to the Siahaan model simulation that uses a profile
    of rock properties, which is provided in the `../data` directory.
    
    """
    # Recall the chemical property files
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    
    # Get the model initialization data 
    geo_sequence, oil, mass_frac, fp_type, qw, qg, qo, delta_s, dx, \
        dy, t_diss, tau, full_echo = get_shmodel_inputs('file')
    qt = 40.1e-3
    
    # Create the coupled model object
    sh_model = model_coupling.CoupledSHModel(geo_sequence, oil, mass_frac, 
        fp_type, qw, qg + qo, delta_s, dx, dy, t_diss, tau, full_echo)
    
    # Converge the Siahaan and fates models
    sh_model.simulate()
        
    # Create a UT Model ModelGrid using the geo_sequence
    get_ut_grid = False
    try:
        ut_model = ut_tools.grid_from_geo_sequence(sh_model.geo_sequence,
            41, oil, mass_frac, Pcr_0=1.)
        get_ut_grid = True
        get_ut_grid = True
    except:
        pass
    assert get_ut_grid
        
    # Create a UT Model ModelGrid using the Siahaan model solution
    get_ut_grid = False
    try:
        grid_file = os.path.join(OUT_DIR, 'ut_start_from_fate.yml')
        start_file = os.path.join(OUT_DIR, 'ut_start_from_fate.dat')
        ut_model = sh_model.write_ut_start_files(grid_file, start_file, 41,
            oil_data_file, sol_data_file)
        get_ut_grid = True
    except:
        pass
    assert get_ut_grid
    
    # Save the corresponding grid file
    get_ut_grid = False
    try:
        fname = os.path.join(OUT_DIR, 'grid_from_fate.yml')
        ut_model.save_grid(fname, oil_data_file, sol_data_file)
        get_ut_grid = True
    except:
        pass
    assert get_ut_grid
    
    # Try running the UT model with the Siahaan model hot-start file
    










