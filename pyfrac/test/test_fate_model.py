"""
test_fate_model.py
------------------

Units tests for the fate model.

"""
# S. Socolofsky, Texas A&M University, May 2025, <socolofs@tamu.edu>
from pyfrac.test import test_eos_tools
from pyfrac import fate_tools
from pyfrac import fate_model, lfm

import os
import numpy as np
from numpy.testing import assert_approx_equal


DATA_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), '../data'))

# ===========================================================================
# Functions to get the information needed by the tests
# ===========================================================================

def get_input_options():
    """
    Get the input options for the fate model

    Returns
    -------
    t_diss : float
        The time scale for the mass transfer model, d; if `None`, the 
        default value in the `ModelParams` will be used
    tau : float
        The tortuosity, --; if `None`, the default value in the `ModelParams`
        object will be used.

    """
    t_diss = 95.
    tau = None

    return (t_diss, tau)

def get_SlotFracture_from_siahaan(fname):
    """
    Create a SlotFracture object using data output from the Siahaan steady-
    state hydraulic model.
    
    Returns
    -------
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains the profile data along the
        fracture pathway (temperature, salinity, pressure, aperture, etc.)
        loaded from the Siahaan model output
    x0 : ndarray
        Array of initial horizontal coordinates for the fracture origin
        at the reservoir (m)
    s_grid : ndarray
        Array of positions along the fracture path from the seafloor to the
        reservoir that correspond with the numerical grid of the hydraulic
        model (m)
    H : float
        The water depth (m) at the seafloor
    Ls : float
        Length of the fracture pathway (m) through the rock layer
    Lx : float
        Width of the fracture normal to the pathline (m)
    slot : SlotFracture
        The `SlotFracture` object that contains the Siahaan steady-state
        model output

    """
    # Get a path to the hydraulic model output file
    siahaan_data_file = os.path.join(DATA_DIR, fname)

    # Read the hydraulic model output
    profile, x0, s_grid, H, Hs, Ls, Lx = \
        fate_tools.load_siahaan_fracture_data(siahaan_data_file)

    # Get the grid spacing
    delta_s = s_grid[-2] - s_grid[-1]

    # Initialize the SlotFracture
    slot = fate_model.SlotFracture(profile, x0, H, Hs, Ls, Lx, delta_s, 
        random_walk=False, full_echo=False)

    return (profile, x0, s_grid, H, Hs, Ls, Lx, slot)


def sf_results_from_constants():
    """
    Report the expected results for the SlotFracture object when initialized
    using Siahaan model output initalized from profile data

    """
    sf_results = {
        'x0' : np.array([0., 0.]),
        'H' : 2610.38,
        'Hs' : 583.0509999999999,
        'Ls' : 583.0509999999999,
        'Lx' : 1.,
        'delta_s' : 7.050999999999931,
        'lc' : 0.1,
        'Cv' : 0.2,
        'Du' : 2.0100000000000002,
        's_max' : 583.0509999999999,
        's0' : 350.,
        'Vg' : 0.,
        'Vo' : 5.e-5,
        'x0_m' : 0.,
        'y0_m' : 0.,  
        'z0_m' : 2843.431,
        'Ax' : 0.0003373641677221903, 
        'ws' : 0.0003373641677221903, 
        'As' : np.array([0.1482078, 0.1483078]),
        'xs' : np.array([0., 0., 2843.431]),
        'Ax_ra' : 0.0003373641677221903, 
        'ws_ra' : 0.0003373641677221903,
        'As_ra' : np.array([0.1482078, 0.1483078])
    }

    return sf_results

def sf_results_from_file():
    """
    Report the expected results for the SlotFracture object when initialized
    using Siahaan model output initalized from profile data

    """
    sf_results = {
        'x0' : np.array([-127.9710088, -312.0113102]),
        'H' : 2610.38,
        'Hs' : 583.0509999999999,
        'Ls' : 688.6909217104305,
        'Lx' : 1.,
        'delta_s' : 0.6909217104305299,
        'lc' : 0.1,
        'Cv' : 0.2,
        'Du' : 2.0100000000000002,
        's_max' : 688.6909217104305,
        's0' : 350.,
        'Vg' : 0.,
        'Vo' : 5.e-5,
        'x0_m' : -97.16389234,
        'y0_m' : -179.21517123,  
        'z0_m' : 2877.8075317,
        'Ax' : 0.0004131140093374722, 
        'ws' : 0.0004131140093374722, 
        'As' : np.array([0.12103196, 0.12113196]),
        'xs' : np.array([-97.16389234, -179.21517123, 2877.8075317]),
        'Ax_ra' : 0.0004131140093374722, 
        'ws_ra' : 0.0004131140093374722,
        'As_ra' : np.array([0.12103196, 0.12113196])
    }

    return sf_results

def sim_results_from_constants():
    """
    Report the expected results for the fate model simulation when 
    initialized with Siahaan model output data initialized from constant
    inputs

    """
    # Store the initial condition data for comparing
    ic_results = {
        'y0' : np.array(
           [0.00000000e+00, 7.77112902e-08, 5.68007775e-06, 4.89728135e-05,
            4.19845868e-06, 1.69823974e-06, 1.12121794e-06, 1.06383061e-06,
            7.66608406e-07, 9.10816260e-07, 2.51982837e-06, 2.03018197e-06,
            5.05051256e-08, 2.06709146e-06, 4.95590741e-06, 3.81737800e-07,
            1.30935389e-06, 6.71358289e-07, 3.63650311e-09, 3.97423790e-05,
            2.70019504e-04, 1.37978336e-04, 4.17546287e-04, 5.59395131e+02
        ]),
        'm0_dot' : 0.0054051537619423575
    }
    soln_results = {
        'soln_index' : 5,
        't' : 1995.1698162951943,
        'y' : np.array(
           [4.97298039e-02, 7.77096517e-08, 5.67930998e-06, 4.89718856e-05,
            4.19844536e-06, 1.69823634e-06, 1.12121784e-06, 1.06383049e-06,
            7.66608493e-07, 9.10816367e-07, 2.51982876e-06, 2.03018231e-06,
            5.05051339e-08, 2.06709181e-06, 4.95590823e-06, 3.81737863e-07,
            1.30935411e-06, 6.71358400e-07, 3.63650371e-09, 3.97423855e-05,
            2.70019548e-04, 1.37978359e-04, 4.17546356e-04, 5.59391132e+02
        ]),
    }

    return (ic_results, soln_results)

def sim_results_from_file():
    """
    Report the expected results for the fate model simulation when 
    initialized with Siahaan model output data initialized from profile
    data

    """
    # Store the initial condition data for comparing
    ic_results = {
        'y0' : np.array(
           [0.00000000e+00, 1.52037748e-07, 1.11127512e-05, 9.58125423e-05,
            8.21404716e-06, 3.32251008e-06, 2.19359954e-06, 2.08132448e-06,
            1.49982603e-06, 1.78196054e-06, 4.92990181e-06, 3.97193631e-06,
            9.88104243e-08, 4.04414764e-06, 9.69595280e-06, 7.46848434e-07,
            2.56167690e-06, 1.31347456e-06, 7.11461284e-09, 7.77537187e-05,
            5.28277901e-04, 2.69946817e-04, 8.16905715e-04, 1.09701474e+03
        ]),
        'm0_dot' : 0.0054051537619423575
    }
    soln_results = {
        'soln_index' : 5,
        't' : 2026.5318051465836,
        'y' : np.array(
           [3.61395603e-02, 1.52035397e-07, 1.11116580e-05, 9.58112076e-05,
            8.21402713e-06, 3.32250481e-06, 2.19359913e-06, 2.08132406e-06,
            1.49982597e-06, 1.78196048e-06, 4.92990178e-06, 3.97193631e-06,
            9.88104243e-08, 4.04414764e-06, 9.69595280e-06, 7.46848434e-07,
            2.56167690e-06, 1.31347456e-06, 7.11461284e-09, 7.77537187e-05,
            5.28277901e-04, 2.69946817e-04, 8.16905715e-04, 1.09701047e+03
        ]),
    }

    return (ic_results, soln_results)

def le_results_from_file():
    """
    Report the expected results for the LagParcel using solution data when 
    initialized with Siahaan model output data initialized from profile
    data

    """
    # Check the LagElement object
    le_results = {
        't' : 2026.5318051465836,
        'y' : np.array(
           [3.61395603e-02, 1.52035397e-07, 1.11116580e-05, 9.58112076e-05,
            8.21402713e-06, 3.32250481e-06, 2.19359913e-06, 2.08132406e-06,
            1.49982597e-06, 1.78196048e-06, 4.92990178e-06, 3.97193631e-06,
            9.88104243e-08, 4.04414764e-06, 9.69595280e-06, 7.46848434e-07,
            2.56167690e-06, 1.31347456e-06, 7.11461284e-09, 7.77537187e-05,
            5.28277901e-04, 2.69946817e-04, 8.16905715e-04, 1.09701047e+03
        ]),
        's' : 0.0361395603,
        'm' : np.array(
           [1.52035397e-07, 1.11116580e-05, 9.58112076e-05, 8.21402713e-06,
       3.32250481e-06, 2.19359913e-06, 2.08132406e-06, 1.49982597e-06,
       1.78196048e-06, 4.92990178e-06, 3.97193631e-06, 9.88104243e-08,
       4.04414764e-06, 9.69595280e-06, 7.46848434e-07, 2.56167690e-06,
       1.31347456e-06, 7.11461284e-09, 7.77537187e-05, 5.28277901e-04,
       2.69946817e-04, 8.16905715e-04
        ]),
        'h' : 1097.01047,
        'D' : np.array(
           [1.25000902e-09, 1.19792797e-09, 1.19042531e-09, 9.68649878e-10,
       7.97016223e-10, 5.93173437e-10, 6.83936338e-10, 5.40239545e-10,
       6.07895185e-10, 4.80478118e-10, 6.01907080e-10, 6.84353698e-10,
       6.10950090e-10, 4.82088344e-10, 6.07895185e-10, 5.49664631e-10,
       4.74563096e-10, 4.81281454e-10, 4.39380281e-10, 2.86402788e-10,
       2.07247141e-10, 1.78197459e-10
        ]),
        'kh' : 1.4567063329694678e-07,
        'beta' : np.array(
           [6.96246400e-09, 6.81587696e-09, 6.79449941e-09, 6.12900258e-09,
       5.55955422e-09, 4.79619947e-09, 5.15008301e-09, 4.57719669e-09,
       4.85535223e-09, 4.31661382e-09, 4.83137909e-09, 5.15165414e-09,
       4.86753694e-09, 4.32384090e-09, 4.85535223e-09, 4.61695122e-09,
       4.28996127e-09, 4.32022090e-09, 4.12787627e-09, 3.33269071e-09,
       2.83498434e-09, 2.62879756e-09
        ]), 
        'beta_T' : 0., 
        'K_T' : 0.,
        'k_bio' : np.array(
           [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 
            0., 0., 0., 0., 0., 0.
        ]),
        'Te' : 297.25704597221096,
        'Pe' : 36363534.369152606,
        'me' : np.array(
          [[0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
            0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
            0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
            0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
            0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
            0.00000000e+00, 0.00000000e+00],
           [1.52035397e-07, 1.11116580e-05, 9.58112076e-05, 8.21402713e-06,
        3.32250481e-06, 2.19359913e-06, 2.08132406e-06, 1.49982597e-06,
        1.78196048e-06, 4.92990178e-06, 3.97193631e-06, 9.88104243e-08,
        4.04414764e-06, 9.69595280e-06, 7.46848434e-07, 2.56167690e-06,
        1.31347456e-06, 7.11461284e-09, 7.77537187e-05, 5.28277901e-04,
        2.69946817e-04, 8.16905715e-04
        ]]),
        'flash' : True,
        'rho_g' : 0.,
        'rho_o' : 851.9479472272218,
        'alpha' : 0.,
        'Cs' : np.array(
           [5.93952420e-03, 2.82141334e+00, 3.45591826e+00, 5.74806952e-02,
       1.66686775e-02, 1.49538080e-03, 1.43812592e-03, 2.23029820e-04,
       2.24107357e-04, 1.11165786e-04, 2.76742569e-15, 6.92151310e-14,
       1.04542942e-14, 1.23871663e-17, 3.56947070e-16, 1.36819724e-18,
       3.03889275e-19, 7.72264036e-21, 4.56669115e-24, 4.00404241e-40,
       6.78596413e-59, 3.98939797e-71
        ]),
        'ws' : np.array([0., 0.0004653685264153648]),
        'Ax' : np.array([0., 0.0004653685264153648]),
        'As' : np.array([2.8026495584517907e-05, 2.8052580882419414e-05]),
        'us' : 8.204370591251043e-05,
        'ug' : 0.,
        'uo' : 8.204370591251043e-05,
        'dtpdt' : np.array([0., 1.]),
        'rho' : 851.9479472272218,
        'qp' : 0.013633187459496224
    }
    m0_dot = 0.0054051537619423575

    return (le_results, m0_dot)

# ===========================================================================
# Functions to implement repeated tests
# ===========================================================================

def check_ModelParams(p):
    """
    Check that the ModelParams object contains all the correct model parameter
    values

    """
    # Get the model input parameters
    t_diss, tau = get_input_options()

    # Check the values
    assert p.dz_equil == 5.
    assert p.cp == 1998.7
    assert p.fdis == 1.e-6
    assert p.t_diss == t_diss * 86400.
    assert p.K == 1.
    assert p.K_T == 1.
    assert p.no_bio
    assert p.tortuosity == 4.6


def check_SlotFracture_from_siahaan(sf_results, profile, x0, s_grid, H, Hs, 
        Ls, Lx, slot):
    """
    Check that the SlotFracture object created from the Siahaan model output
    data matches expected results

    Parameters
    ----------
    sf_results : dict
        A dictionary of expected resutls
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains the profile data along the
        fracture pathway (temperature, salinity, pressure, aperture, etc.)
        loaded from the Siahaan model output
    x0 : ndarray
        Array of initial horizontal coordinates for the fracture origin
        at the reservoir (m)
    s_grid : ndarray
        Array of positions along the fracture path from the seafloor to the
        reservoir that correspond with the numerical grid of the hydraulic
        model (m)
    H : float
        The water depth (m) at the seafloor
    Ls : float
        Length of the fracture pathway (m) through the rock layer
    Lx : float
        Width of the fracture normal to the pathline (m)
    slot : SlotFracture
        The `SlotFracture` object that contains the Siahaan steady-state
        model output

    """
    # Check that the object attributes match the input data
    assert isinstance(slot.profile, type(profile))
    assert slot.x0[0] == sf_results['x0'][0]
    assert slot.x0[1] == sf_results['x0'][1]
    assert slot.H == sf_results['H']
    assert slot.Hs == sf_results['Hs']
    assert slot.Ls == sf_results['Ls']
    assert slot.Lx == sf_results['Lx']
    assert slot.delta_s == sf_results['delta_s']
    assert slot.lc == sf_results['lc']
    assert slot.Cv == sf_results['Cv']
    assert not slot.random_walk
    assert not slot.full_echo
    assert isinstance(slot.derivs, type(lfm.slot_derivs))
    assert slot.Du == sf_results['Du']
    assert slot.s_max == sf_results['s_max']
    assert not slot.sim_stored

    # For the attributes associate with the interpolation objects, check 
    # one representative point
    s0 = sf_results['s0']
    Vg = sf_results['Vg']
    Vo = sf_results['Vo']
    x0, y0, z0 = slot.get_x(s0)
    assert_approx_equal(x0, sf_results['x0_m'], significant = 6)
    assert_approx_equal(y0, sf_results['y0_m'], significant = 6)
    assert_approx_equal(z0, sf_results['z0_m'], significant = 6)
    assert_approx_equal(slot.get_xsec_area(s0)[1], sf_results['Ax'], 
        significant = 6)
    assert_approx_equal(slot.get_width(s0)[1], sf_results['ws'], 
        significant = 6)
    Ag, Ao = slot.get_surface_area(s0, Vg, Vo)
    assert_approx_equal(Ag, sf_results['As'][0], significant = 6)
    assert_approx_equal(Ao, sf_results['As'][1], significant = 6)

    # Check the return-all function
    xs, ws, Ax, As = slot.return_all(s0, Vg, Vo)
    assert_approx_equal(xs[0], sf_results['xs'][0], significant = 6)
    assert_approx_equal(xs[1], sf_results['xs'][1], significant = 6)
    assert_approx_equal(xs[2], sf_results['xs'][2], significant = 6)
    assert_approx_equal(Ax[1], sf_results['Ax_ra'], 
        significant = 6)
    assert_approx_equal(ws[1], sf_results['ws_ra'], significant = 6)
    assert_approx_equal(As[0], sf_results['As_ra'][0], significant = 6)
    assert_approx_equal(As[1], sf_results['As_ra'][1], significant = 6)

def check_LagElement(le_results, t0, y0, m0_dot, fracture, fluid, profile, p,
        fp_type):
    """
    Check that the Lagrangian element object is initialized properly and 
    operates as expected.

    Here, we assume that all of the model attributes are set correctly if 
    the LagElement reproduces expected results

    """
    # Create a LagElement with these input values
    le = fate_model.LagParcel(t0, y0, m0_dot, fracture, fluid, profile, p,
        fp_type)

    # Check the model attributes after the update method
    le.update(le_results['t'], le_results['y'])
    assert_approx_equal(le.t, le_results['t'] , significant = 6)
    for i in range(len(le.y)):
        assert_approx_equal(le.y[i], le_results['y'][i], significant = 6)
    for i in range(len(le.m)):
        assert_approx_equal(le.m[i], le_results['m'][i], significant = 6)
    assert_approx_equal(le.h, le_results['h'], significant = 6)
    for i in range(len(le.composition)):
        assert_approx_equal(le.D[i], le_results['D'][i], significant = 6)
        assert_approx_equal(le.beta[i], le_results['beta'][i], 
            significant = 6)
        assert_approx_equal(le.k_bio[i], le_results['k_bio'][i], 
            significant = 6)
        assert_approx_equal(le.Cs[i], le_results['Cs'][i], significant = 6)
    for i in range(2):
        for j in range(len(le.composition)):
            assert_approx_equal(le.me[i,j], le_results['me'][i,j], 
                significant = 6)
    assert_approx_equal(le.kh, le_results['kh'], significant = 6)
    assert_approx_equal(le.beta_T, le_results['beta_T'], significant = 6)
    assert_approx_equal(le.K_T, le_results['K_T'], significant = 6)
    assert_approx_equal(le.Te, le_results['Te'], significant = 6)
    assert_approx_equal(le.Pe, le_results['Pe'], significant = 6)
    assert_approx_equal(le.rho_g, le_results['rho_g'], significant = 6)
    assert_approx_equal(le.rho_o, le_results['rho_o'], significant = 6)
    assert_approx_equal(le.alpha, le_results['alpha'], significant = 6)
    assert_approx_equal(le.ug, le_results['ug'], significant = 6)
    assert_approx_equal(le.uo, le_results['uo'], significant = 6)
    assert_approx_equal(le.rho, le_results['rho'], significant = 6)
    assert_approx_equal(le.qp, le_results['qp'], significant = 6)
    assert le.flash 
    for i in range(2):
        assert_approx_equal(le.ws[i], le_results['ws'][i], significant = 6)
        assert_approx_equal(le.Ax[i], le_results['Ax'][i], significant = 6)
        assert_approx_equal(le.As[i], le_results['As'][i], significant = 6)
        assert_approx_equal(le.dtpdt[i], le_results['dtpdt'][i], 
            significant = 6)
    
def check_Model_sim_from_siahaan(model, ic_results, soln_results, t0, s0, oil, 
        mass_frac, d_mdot, T0, p):
    """
    Check the model results after running the fate model with boundary 
    conditions taken from the Siahaan steady-state model.

    Parameters
    ----------
    model : Model
        The fate `Model` object with the solution stored
    ic_results : dict
        A dictionary containing the expected model initial conditions
    soln_results : dict
        A dictionary conttaining model simulations results for one time
        step
    t0 : float
        The initial simualtion time
    s0 : float
        The s-coordinate at the model solution starting point, which should
        be at the position of the reservoir.  In the s-ccorindate system, 
        s = 0 at the seabed.
    oil : dbm.FluidMixture
        A discrete bubblemodel `FluidMixture` object containing the equations
        of state of the petroluem fluid
    mass_frac : ndarray
        An array of mass fractions for each component of the fluid mixture
    d_mdot : float
        A mass flux to add to the initial condition at the reservoir in 
        order to try to match boundary condition data at the seabed, kg/s
    T0 : float
        Temperature of petroleum fluid at the reservoir, K
    p : ModelParams
        Fate model parameters object


    """
    # Check that the object attributes were stored correctly
    assert model.t0 == t0
    assert model.s0 == s0
    for i in range(len(mass_frac)):
        assert model.mass_frac[i] == mass_frac[i]
    assert model.d_mdot == d_mdot
    assert_approx_equal(model.T0, T0, significant = 6)
    assert isinstance(model.fluid, type(oil))
    assert model.dt_max == 86400.
    assert model.s_max == model.fracture.s_max
    assert isinstance(model.fp_type, type(None))
    assert not model.full_echo

    # Check the model initial conditions
    for i in range(len(model.y0)):
        assert_approx_equal(model.y0[i], ic_results['y0'][i], significant = 6)
    assert_approx_equal(model.m0_dot, ic_results['m0_dot'], significant = 6)

    # Check the model solution at one time step
    idx = soln_results['soln_index']
    assert_approx_equal(model.t[idx], soln_results['t'])
    for i in range(len(model.y[idx,:])):
        assert_approx_equal(model.y[idx,i], soln_results['y'][i])


# ===========================================================================
# Unit tests
# ===========================================================================

def test_ModelParams():
    """
    Test the `ModelParams` object to ensure model parameters are stored
    correctly

    """
    # Get the model input parameters
    t_diss, tau = get_input_options()

    # Create the ModelParams object
    p = fate_model.ModelParams(t_diss, tau)

    # Check that the model parameters all have their correct values
    check_ModelParams(p)

def test_SlotFracture_from_siahaan():
    """
    Test creating a SlotFracture object from hydraulic model output data and
    compare the results to an expected set of answers

    """
    # Get the SlotFracture object from a Siahaan data file based on simulations
    # from constant data
    profile, x0, s_grid, H, Hs, Ls, Lx, slot = \
        get_SlotFracture_from_siahaan('siahaan_from_constants.dat')
    sf_results = sf_results_from_constants()

    # Check that the SlotFracture object is correct
    check_SlotFracture_from_siahaan(sf_results, profile, x0, s_grid, H, Hs, 
        Ls, Lx, slot)

    # Get the SlotFracture object from a Siahaan data file based on simulations
    # from profile data
    profile, x0, s_grid, H, Hs, Ls, Lx, slot = \
        get_SlotFracture_from_siahaan('siahaan_from_file.dat')
    sf_results = sf_results_from_file()

    # Check that the SlotFracture object is correct
    check_SlotFracture_from_siahaan(sf_results, profile, x0, s_grid, H, Hs, 
        Ls, Lx, slot)    

def test_Model_object_from_siahaan():
    """
    Test that the `Model` object is created correctly when using model output
    data from the Siahaan steady-state model

    """
    # Get the model input parameters
    t_diss, tau = get_input_options()

    # Create the model parameters object
    p = fate_model.ModelParams(t_diss, tau)

    # Create a SlotFracture object
    profile, x0, s_grid, H, Hs, Ls, Lx, slot = \
        get_SlotFracture_from_siahaan('siahaan_from_file.dat')

    # Create the Model object
    model = fate_model.Model(profile, slot, p)

    # Check that the model attributes are correct
    assert isinstance(model.profile, type(profile))
    assert isinstance(model.fracture, type(slot))
    for i in range(len(model.x0)):
        assert model.x0[i] == slot.x0[i]
    check_ModelParams(model.p)
    sf_results = sf_results_from_file()
    check_SlotFracture_from_siahaan(sf_results, profile, x0, s_grid, H, Hs, 
        Ls, Lx, model.fracture)
    assert not model.sim_stored

def test_Model_sim_from_siahaan():
    """
    Test that the `Model` simulation produces the expected results when 
    using model output from the Siahaan steady-state model as boundary
    conditions.

    """
    # Get the oil object
    composition, mass_frac, oil, oil_data, oil_units = \
        test_eos_tools.get_oil_model()

    # Set the model initial conditions
    t0 = 0.
    s_max = None
    d_mdot = 0.
    mass_frac = mass_frac / np.sum(mass_frac)

    # Set the model parameters
    t_diss, tau = get_input_options()
    p = fate_model.ModelParams(t_diss, tau)

    # Test simulations initialized from Siahaan constant input data and 
    # from profile data
    files = ['new_siahaan_from_constants.dat', 'new_siahaan_from_file.dat']
    T0 = np.array([296.55605584, 297.25780721])

    for i in range(2):

        # Create the model object using Siahaan constant input data
        profile, x0, s_grid, H, Hs, Ls, Lx, slot = \
            get_SlotFracture_from_siahaan(files[i])
        model = fate_model.Model(profile, slot, p)

        # Run the model simulation
        model.simulate(
            t0,
            s_grid[-1],
            mass_frac,
            d_mdot,
            T0[i],
            oil,
            full_echo=False
        )

        # Get the solution data
        if i == 0:
            ic_results, soln_results = sim_results_from_constants()
        else:
            ic_results, soln_results = sim_results_from_file()

        # Check the model solution
        check_Model_sim_from_siahaan(model, ic_results, soln_results, t0, 
            s_grid[-1], oil, mass_frac, d_mdot, T0[i], p) 

    # Get the LagParcel results
    le_results, m0_dot = le_results_from_file()

    # Check the LagParcel object
    check_LagElement(le_results, t0, ic_results['y0'], m0_dot, slot, oil, 
        profile, p, None)

