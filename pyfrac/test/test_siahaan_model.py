"""
test_siahaan_model.py
---------------------

Unit tests for the Siahaan model.

"""
# S. Socolofsky, Texas A&M University, May 2025, <socolofs@tamu.edu>

from pyfrac import eos_tools, siahaan_tools
from pyfrac import siahaan_model
from pyfrac.test import test_eos_tools
from pyfrac.test import test_siahaan_tools

import os
import numpy as np
from numpy.testing import assert_approx_equal


DATA_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), '../data'))

# ===========================================================================
# Functions to get the information needed by the tests
# ===========================================================================

def siahaan_boundary_conditions():
    """
    Define the boundary conditions for a simulation of the Siahaan model
    
    Returns
    -------
    qp : float
        Volume flux of petroleum fluid at the seabed, m^3/m^2/s
    qw : float
        Volume flux of water at the seabed, m^3/m^2/s
    fp_type : int
        A flag indicating the fluid phase to track:  0 = gas, 1 = liquid

    """
    # Get the petroleum volume flux
    d0 = 0.007        # droplet diameter at seafloor, m
    nd = 33.          # number of droplets per minute at seafloor, #/min
    D0 = 0.002        # diameter of seep outlet at seafloor, m
    qp = (4./3.) * np.pi * (d0/2.)**3 * nd / 60. /(np.pi * 0.0005 * 0.009)    

    # Set the fluid type to liquid
    fp_type = 1

    # Set the water volume flux to zero
    qw = 0.

    # Return the relevant boundary condition parameters
    return (qp, qw, fp_type)

def siahaan_constant_params():
    """
    Set up constant parameter input values for the Siahaan model

    Returns
    -------
    seafloor : float
        Depth of the seabed, m
    reservoir : float
        Depth of the top of the reservoir, m
    w0 : float
        Asperity at zero stress, m
    beta : float
        Gradient of the least principle axial stress, Pa/m
    E : float
        Young's modulus, Pa
    fc : float
        Fractional contact area of apserities, --
    ph_0 : float
        Hydrostatic pressure at the seafloor, Pa
    Tgrad : float
        Geothermal temperature gradient, K/m
    T0 : float
        Ambient temperature at the seabed, K

    """
    # Set selected input parameters...all other values will be filled by 
    # default values in the `FractureRock` class
    seafloor = 2610.379
    reservoir = 3193.430
    w0 = 0.001
    beta = 0.0197e6
    E = 1.2e8
    fc = 0.005
    ph_0 = 2.62921e7
    Tgrad = 0.0327125
    T0 = 4.333 + 273.15

    return (seafloor, reservoir, w0, beta, E, fc, ph_0, Tgrad, T0)

def get_input_data_from_constants(seafloor, reservoir, w0, beta, E, fc, ph_0, 
        Tgrad, T0):
    """
    Set input parameters for the Siahaan model from constants
    
    Parameters
    ----------
    seafloor : float
        Depth of the seabed, m
    reservoir : float
        Depth of the top of the reservoir, m
    w0 : float
        Asperity at zero stress, m
    beta : float
        Gradient of the least principle axial stress, Pa/m
    E : float
        Young's modulus, Pa
    fc : float
        Fractional contact area of apserities, --
    ph_0 : float
        Hydrostatic pressure at the seafloor, Pa
    Tgrad : float
        Geothermal temperature gradient, K/m
    T0 : float
        Ambient temperature at the seabed, K

    Returns
    -------
    geo_sequence : list
        A list containing one or more `FractureRock` or `Reservoir` objects
        from the `siahaan_model` module.  These objects define the rock 
        properties in a structure accessible by the `siahaan_model`.  
    delta_s : float
        Step size to use in creating the numerical grid for the hydraulic
        model, m
    dx : float
        Grid size in the horizontal direction along the face of the fracture,
        m
    dy : float
        Grid size mutually orthogonal to `delta_s` and `dx`, m
    
    """
    # Get the constant parameter inputs
    seafloor, reservoir, w0, beta, E, fc, ph_0, Tgrad, T0 = \
        siahaan_constant_params()

    # Create a FractureRock object with these properties
    rock = siahaan_model.FractureRock(seafloor, reservoir, w0, beta=beta, E=E, 
    fc=fc, ph_0=ph_0, sigma_0=ph_0, Tgrad=Tgrad, T0=T0)
    
    # Create a geo_sequence with these data
    geo_sequence = [rock]
    
    # Choose the grid size
    delta_s = 8.
    dx = 1.
    dy = 1.
    
    # Return these properties
    return (geo_sequence, delta_s, dx, dy)

def return_fr_constant_results():
    """
    Create a dictionary of expected results for the `FractureRock` methods
    when initialized from constant data.

    """
    # Set the expected results for each method
    fr_results = {
        's' : 350.,
        'Sw' : 0.3,
        'z' : 2960.379,
        'm' : np.inf,
        'x' : 0.,
        'y' : 0.,
        'Ta' : 288.93237500000004,
        'Sa' : 35.,
        'p_hyd' : 29817762.24340045,
        'S_hmin' : 33187100.0,
        'E' : 120000000.,
        'w' : 3.6407596368437914e-06,
        'kz' : 2.6510240258349667e-13,
        'krw' : 0.0015999999999999994,
        'krp' : 0.48999999999999994,
        'Pc' : 19226.756771200548
    }

    return fr_results

def model_ic(qp, qw, w0, dy, Swirr):
    """
    Get the model initial conditions based on the constant set of user input

    Parameters
    ----------
    qp : float
        Total petroleum volume flux, m^3/m^2/s
    qw : float
        Total water volume flux, m^3/m^2/s
    w0 : float
        Fracture aperture, m
    dy : float
        Horizontal length along the fracture face, m
    Swirr : float
        Irreducible water saturation, --
    
    Returns
    -------
    ic_results : dict
        A dictionary of model initial conditions for the mass flux of 
        petroleum (`md_p`) and water (`md_w`) in kg/m^2/s

    """
    # Record the constant densities at the seabed for this case
    rho_p = 859.55288553
    rho_w = 1039.636339859963

    # Compute the petroleum and water mass flux, kg/m^2/s
    md_p = qp * rho_p * w0 * dy * (1. - Swirr)
    md_w = qw * rho_w * w0 * dy * Swirr

    # Store the results in the initial conditions dictionary
    ic_results = {
        'md_p' : md_p,
        'md_w' : md_w
    }

    return ic_results

def model_constant_sim():
    """
    Record the simulation results for the Siahaan model when initialzied from 
    constant user input.  These results are extracted for the last grid cell
    in the simulation domain (at the reservoir).

    """
    # Store the results in a dictionary
    sim_results = {
        'pw_r' : 37181028.423093826,
        'pp_r' : 37181217.80943027,
        'w_r' : 0.00036961483765733606,
        'Sw_r' : 0.10000000000047593,
        'Ta_r' : 296.5560558375,
        'Sa_r' : 35.,
        'comp_masses_r' : np.array(
           [4.45069675e-07, 3.25310563e-05, 2.80478089e-04, 2.40454976e-05,
           9.72619300e-06, 6.42146208e-06, 6.09279223e-06, 4.39053519e-06,
           5.21644533e-06, 1.44316120e-05, 1.16272993e-05, 2.89253978e-07,
           1.18386881e-05, 2.83835733e-05, 2.18629646e-06, 7.49895812e-06,
           3.84501679e-06, 2.08270543e-08, 2.27613358e-04, 1.54646117e-03,
           7.90232319e-04, 2.39137955e-03
        ]),
        'mp_r' : 0.005405155061831039,
        'mw_r' : 3.9306246928835613e-53,
        'z_r' : 3193.43
    }

    return sim_results

def model_file_sim():
    """
    Record the simulation results for the Siahaan model when initialzied from
    a profile of rock properties.  These results are extracted for the last
    grid cell in the simulation domain (at the reservoir).

    """
    # Store the results in a dictionary
    sim_results = {
        'pw_r' : 36363848.76694599,
        'pp_r' : 36363984.09287309,
        'w_r' : 0.0005172696873390418,
        'Sw_r' : 0.10000000014268617,
        'Ta_r' : 297.2578072123076,
        'Sa_r' : 35.,
        'comp_masses_r' : np.array(
           [4.45069568e-07, 3.25310485e-05, 2.80478022e-04, 2.40454918e-05,
            9.72619066e-06, 6.42146054e-06, 6.09279076e-06, 4.39053413e-06,
            5.21644407e-06, 1.44316086e-05, 1.16272965e-05, 2.89253908e-07,
            1.18386852e-05, 2.83835665e-05, 2.18629593e-06, 7.49895631e-06,
            3.84501587e-06, 2.08270492e-08, 2.27613303e-04, 1.54646080e-03,
            7.90232129e-04, 2.39137897e-03
        ]),
        'mp_r' : 0.0054051537619423575,
        'mw_r' : 2.1163937419279698e-43,
        'z_r' : 3193.43
    }

    return sim_results

# ===========================================================================
# Functions to implement repeated tests
# ===========================================================================

def check_model_ic(model, seafloor, reservoir, delta_s, qw, qp, mass_frac, 
        oil, fp_type, dx, dy, ic_results):
    """
    Check that the `TwoPhaseModel` was initialized correctly in preparation
    for a model simulation.

    Parameters
    ----------
    model : siahaan_model.TwoPhaseModel
        The `TwoPhaseModel` object that has been initialized for a simulation
    seafloor : float
        Depth at the top of this rock layer, m
    reservoir : float
        Depth at the bottom of this rock layer, m
    delta_s : float
        Step size to use in creating the numerical grid for the hydraulic
        model, m
    qw : float
        Volume flux of water at the seabed, m^3/m^2/s
    qp : float
        Volume flux of petroleum fluid at the seabed, m^3/m^2/s
    mass_frac : ndarray
        An array of mass fractions for each component of the petroleum fluid
        mixture, --
    oil : dbm.FluidMixture
        A `dbm` module `FluidMixture` object that contains the equations of 
        state for the oil
    fp_type : int
        A flag indicating the fluid phase to track:  0 = gas, 1 = liquid
    dx : float
        Grid size along the horizontal axis of the fracture, m
    dy : float
        Grid size mutually orthogonal to `delta_s` and `dx`, m
    ic_results : dict
        A dictionary of expected model results

    """
    # Check the constant model attributes
    assert model.delta_s == delta_s
    assert model.qw_0 == qw
    assert model.qp_0 == qp
    assert isinstance(model.oil, type(oil))
    assert model.fp_type == fp_type
    assert model.dx == dx
    assert model.dy == dy

    # Check the model grid
    assert model.s[0] == model.geo_sequence[0].s_min
    assert model.s[-1] == model.geo_sequence[-1].s_max
    ngrids = len(model.s)
    assert model.s_min == model.s[0]
    assert model.s_max == model.s[-1]
    assert len(model.pw) == ngrids
    assert len(model.pp) == ngrids
    assert len(model.w) == ngrids
    assert len(model.Sw) == ngrids
    assert len(model.Ta) == ngrids
    assert len(model.Sa) == ngrids

    # Check the mass fractions
    for i in range(len(mass_frac)):
        assert mass_frac[i] == model.mass_frac[i]

    # Check the model values that are fixed along the model grid
    s0 = model.s[0]
    rock = model.geo_sequence[0]
    for i in range(len(model.s)):
        assert model.g_idx[i] == 0
        if i == 0:
            pw0 = rock.p_hydrostatic(s0)
            w0 = rock.fracture_width(s0, pw0)
            pp0 = pw0 + rock.capillary_pressure(w0)
            assert_approx_equal(model.pw[i], pw0, significant = 6)
            assert_approx_equal(model.pp[i], pp0, significant = 6)
            assert_approx_equal(model.w[i], w0, significant = 6)
            assert_approx_equal(model.Sw[i], rock.Swirr, significant = 6)
            assert_approx_equal(model.Ta[i], rock.T_ambient(s0), 
                significant = 6)
            assert_approx_equal(model.Sa[i], rock.S_ambient(s0), 
                significant = 6)
        elif not model.sim_stored:
            assert model.pw[i] == 0.
            assert model.pp[i] == 0.
            assert model.w[i] == 0.
            assert model.Sw[i] == 0.
            assert model.Ta[i] == 0.
            assert model.Sa[i] == 0.

    # Check the petroleum and water mass fluxes
    for i in range(len(model.s)):
        assert_approx_equal(model.md_p[i], ic_results['md_p'], significant = 6)
        assert_approx_equal(model.md_w[i], ic_results['md_w'], significant = 6)
 
    # Check the depth coordinate
    assert model.z[0] == seafloor
    assert model.z[-1] == reservoir

def check_model_sim(sim_results, model):
    """
    Check that the model simulation results match expected results

    Parameters
    ----------
    sim_results : dict
        A dictionary of expected simulation results
    model : `siahaan_model.Model`
        A model object containing the simualtion results

    """
    # Check the model results at the last grid cell
    assert_approx_equal(sim_results['pw_r'], model.pw[-1], significant = 6)
    assert_approx_equal(sim_results['pp_r'], model.pp[-1], significant = 6)
    assert_approx_equal(sim_results['w_r'], model.w[-1], significant = 6)
    assert_approx_equal(sim_results['Sw_r'], model.Sw[-1], significant = 6)
    assert_approx_equal(sim_results['Ta_r'], model.Ta[-1], significant = 6)
    assert_approx_equal(sim_results['Sa_r'], model.Sa[-1], significant = 6)
    assert_approx_equal(sim_results['mp_r'], model.mp[-1], significant = 6)
    # The water mass flux is supposed to be zero...here, the values are 
    # extremely small and are essentially round-off noise
    assert model.mw[-1] < 1.e-16
    assert_approx_equal(sim_results['z_r'], model.z[-1], significant = 6)
    for i in range(len(model.comp_masses[-1,:])):
        assert_approx_equal(sim_results['comp_masses_r'][i], 
            model.comp_masses[-1,i], significant = 6)

    # Check the simulation flag
    assert model.sim_stored


# ===========================================================================
# Unit tests
# ===========================================================================

def test_FractureRock():
    """
    Test the FractureRock object

    Test that the FractureRock object is created correctly whether initialized
    from a set of constants or from a file of profile data.  This unit test
    uses the `check_FractureRock` function to compare the expected results to
    the actual results.

    """
    # Create the list of FractureRock objects from constants
    seafloor, reservoir, w0, beta, E, fc, ph_0, Tgrad, T0 = \
        siahaan_constant_params()
    geo_sequence, delta_s, dx, dy = get_input_data_from_constants(seafloor,
        reservoir, w0, beta, E, fc, ph_0, Tgrad, T0)

    fr_results = return_fr_constant_results()

    # Check that the FractureRock object is created correctly
    test_siahaan_tools.check_FractureRock(geo_sequence[0], fr_results, 
        seafloor, reservoir, w0, beta=beta, E=E, fc=fc, ph_0=ph_0, 
        sigma_0=ph_0, Tgrad=Tgrad, T0=T0)

    # Create a list of FractureRock objects from a file of profile data
    seafloor, reservoir, w0, fc, profile_fname = \
        test_siahaan_tools.siahaan_file_params()
    geo_sequence, delta_s, dx, dy = \
        test_siahaan_tools.get_input_data_from_file(seafloor, reservoir, w0, 
        fc, profile_fname)

    # Set the expected results for each method
    fr_results = test_siahaan_tools.return_fr_file_results()

    # Check that the FractureRock object is created correctly
    test_siahaan_tools.check_FractureRock(geo_sequence[0], fr_results, 
        seafloor, reservoir, w0, fc=fc, s_f='s', m_f='m', Shmin_f='shmin', 
        E='Youngs Modulus', Tz_f='temperature')

def test_TwoPhaseModel_object():
    """
    Test that the `TwoPhaseModel` object is created correctly

    This test only checks that a siahaan_model.Model object is initialized
    correctly and that the stored attributes continue to function properly.
    For example, the `Model` object stores a `geo_sequence`.  Other tests in
    this package test the `geo_sequence` object. Here, we call those tests 
    from the `Model` object to ensure they still pass.

    """
    # Create a TwoPhaseModel object from constant input data
    seafloor, reservoir, w0, beta, E, fc, ph_0, Tgrad, T0 = \
        siahaan_constant_params()
    geo_sequence, delta_s, dx, dy = get_input_data_from_constants(seafloor,
        reservoir, w0, beta, E, fc, ph_0, Tgrad, T0)
    model = siahaan_model.TwoPhaseModel(geo_sequence)

    # Check that the geo_sequence in the model object still works
    fr_results = return_fr_constant_results()
    test_siahaan_tools.check_FractureRock(model.geo_sequence[0], fr_results, 
        seafloor, reservoir, w0, beta=beta, E=E, fc=fc, ph_0=ph_0, 
        sigma_0=ph_0, Tgrad=Tgrad, T0=T0)

    # Check model simulation flag
    assert not model.sim_stored

    # Check a simulation initializing from constant data

    # Create a TwoPhaseModel object from file profile data
    seafloor, reservoir, w0, fc, profile_fname = \
        test_siahaan_tools.siahaan_file_params()
    geo_sequence, delta_s, dx, dy = \
        test_siahaan_tools.get_input_data_from_file(seafloor, reservoir, w0, 
        fc, profile_fname)
    model = siahaan_model.TwoPhaseModel(geo_sequence)

    # Check that the geo_sequence in the model object still works
    fr_results = test_siahaan_tools.return_fr_file_results()
    test_siahaan_tools.check_FractureRock(geo_sequence[0], fr_results, 
        seafloor, reservoir, w0, fc=fc, s_f='s', m_f='m', Shmin_f='shmin', 
        E='Youngs Modulus', Tz_f='temperature')

    # Check model simulation flag
    assert not model.sim_stored

def test_TwoPhaseModel_sim():
    """
    Test a single simulation of the `TwoPhaseModel

    Run one simulation of the `siahaan_model.Model` and check that the model
    results in the last grid cell of the model match expected values.  We 
    run the model twice, once initialized from constant data and once 
    initialized from a data file of profile rock properties.

    """
    # Get the model boundary conditions
    qp, qw, fp_type = siahaan_boundary_conditions()

    # Get the oil object
    composition, mass_frac, oil, oil_data, oil_units = \
        test_eos_tools.get_oil_model()

    # Create a TwoPhaseModel object from constant input data
    seafloor, reservoir, w0, beta, E, fc, ph_0, Tgrad, T0 = \
        siahaan_constant_params()
    geo_sequence, delta_s, dx, dy = get_input_data_from_constants(seafloor,
        reservoir, w0, beta, E, fc, ph_0, Tgrad, T0)
    model = siahaan_model.TwoPhaseModel(geo_sequence)

    # Initialize the model withouth using fate model data
    mass_frac = mass_frac / np.sum(mass_frac)
    model.initialize_for_constant_masses(delta_s, qw, qp, mass_frac, oil,
        fp_type, dx, dy)

    # Get the model initial conditions results
    ic_results = model_ic(qp, qw, w0, dy, geo_sequence[0].Swirr)

    # Check the model initialization
    check_model_ic(model, seafloor, reservoir, delta_s, qw, qp, mass_frac, 
        oil, fp_type, dx, dy, ic_results)

    # Run a simulation
    model.simulate()

    # Compare the model results to given results at the last grid cell
    sim_results = model_constant_sim()
    check_model_sim(sim_results, model)

    # Create a TwoPhaseModel object from file profile data
    seafloor, reservoir, w0, fc, profile_fname = \
        test_siahaan_tools.siahaan_file_params()
    geo_sequence, delta_s, dx, dy = \
        test_siahaan_tools.get_input_data_from_file(seafloor, reservoir, w0, 
        fc, profile_fname)
    model = siahaan_model.TwoPhaseModel(geo_sequence)

    # Initialize the model withouth using fate model data
    model.initialize_for_constant_masses(delta_s, qw, qp, mass_frac, oil,
        fp_type, dx, dy)

    # Get the model initial conditions results
    ic_results = model_ic(qp, qw, w0, dy, geo_sequence[0].Swirr)

    # Check the model initialization
    check_model_ic(model, seafloor, reservoir, delta_s, qw, qp, mass_frac, 
        oil, fp_type, dx, dy, ic_results)

    # Run a simulation
    model.simulate()

    # Compare the model results to given results at the last grid cell
    sim_results = model_file_sim()
    check_model_sim(sim_results, model)





