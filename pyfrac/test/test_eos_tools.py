"""
test_eos_tools.py
-----------------

Test the functions that were developed to read in oil property data and
create oil objects from the `tamoc` `dbm` module.

"""
# S. Socolofsky, Texas A&M University, May 2025, <socolofs@tamu.edu>

from pyfrac import eos_tools

import os
import numpy as np
from numpy.testing import assert_approx_equal

DATA_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), '../data'))


# ===========================================================================
# Functions to get the information needed by the tests
# ===========================================================================

def get_oil_model():
    """
    Create an oil equation of state object

    Use the Texas A&M Oil spill / outfall calculator to create an oil object
    from the `dbm` model of `tamoc`.  Here, we provide oil properties from
    a file that includes pseudo-component properties, the composition, and
    solubility data.

    Returns
    -------
    composition : list
        A list of string names of each component included in the petroleum 
        fluid composition.  This may also include atmospheric gases if the
        model is to track their exchange with ambient water
    mass_frac : ndarray
        An array of mass fractions for each component of the petroleum fluid
        mixture, --
    oil : dbm.FluidMixture
        A `dbm` module `FluidMixture` object that contains the equations of 
        state for the oil
    oil_data : dict
        A dictionary of oil property data read from the property data file
        and converted to the standard units used in `tamoc`
    oil_units : dict
        A dictionary of unit names for each parameter in the `oil_data`
        dictionary

    """
    # Select the oil data files to read
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')

    # Use the eos_tools to create the oil object
    composition, mass_frac, oil, oil_data, oil_units = \
        eos_tools.get_tamoc_oil(oil_data_file, sol_data_file)

    return (composition, mass_frac, oil, oil_data, oil_units)
 

# ===========================================================================
# Functions to implement repeated tests
# ===========================================================================

def check_eos(n_comps, rho_g, rho_o, rho_eos, Cs, Cs_eos, m, xi, K, m_eos,
    xi_eos, K_eos):
    """
    Check that the equation of state is returning the expected results

    Parameters
    ----------
    n_comps : int
        Number of components in the mixture, --
    rho_g : float
        Expected density of gas, kg/m^3
    rho_o : float
        Expected density of oil, kg/m^3
    rho_eos : ndarray
        Density returned by the equations of state, kg/m^3
    Cs : ndarray
        Array of expected solubilities in which row 0 is the results for gas, 
        row 1 is the results for liquid, and each column corresponds to one
        component of the petroleum mixture, kg/m^3
    Cs_eos : ndarray
        Solubilities returned by the equations of state, kg/m^3
    m : ndarray
        Array of masses of each component of the mixture within each phase
        of the fluid; row 0 is the gas composition, and row 1 is the liquid
        composition, kg
    xi : ndarray
        Array of mole fractions of each component of the mixture within each
        phase of the fluid; row 0 is the gas composition, and row 1 is the
        liquid composition, --
    K : ndarray
        Array of partition coefficieints expressed as K-factor, --.  A single-
        phase fluid will have K-factors of `np.nan`.
    m_eos : ndarray
        Equilibrium mass composition returned by the equations of state, kg
    xi_eos : ndarray
        Equilibrium mole fractions returned by the equations of state, --
    K_eos : ndarray
        Equilibrium partition coefficients returned by the equations of 
        state, --

    """
    # Check the density
    assert_approx_equal(rho_g, rho_eos[0,0], significant = 6)
    assert_approx_equal(rho_o, rho_eos[1,0], significant = 6)

    # Check the solubility and equilibrium
    for i in range(2):
        for j in range(n_comps):

            # Solubility
            assert_approx_equal(Cs[i,j], Cs_eos[i,j], significant = 6)

            # Equilibrium
            assert_approx_equal(m[i,j], m_eos[i,j], significant = 6)
            assert_approx_equal(xi[i,j], xi_eos[i,j], significant = 6)
            if i == 0:
                assert_approx_equal(K[j], K_eos[j], significant = 6)


# ===========================================================================
# Unit tests
# ===========================================================================

def test_eos_tools():
    """
    Create a `tamoc` oil and test its properties

    Use the `eos_tools` and data provided in the `pyfrac` package to create 
    an oil object.  `pyfrac` relies on the density, solubility, and 
    equilibrium calculations being correct.  If these work, then all of the
    parameter values of the oil must also be correct.  Here, we test the 
    output from these calculations for typical reservoir and seabed 
    conditions.

    """
    # Get the oil objects
    composition, mass_frac, oil, oil_data, oil_units = get_oil_model()

    # Check the composition data
    comp =[
    
        'N2', 'CO2', 'C1', 'C2', 'C3', 'iC4', 'nC4', 'iC5', 'nC5', 'C6', 
        'm-c-C5', 'Benzene', 'c-C6', 'm-c-C6', 'Toluene', 'et-Benzene', 
        'm&p-Xylene', 'o-Xylene', 'C7-C10', 'C11-C20', 'C21-C29', 'C30+'
    ] 
    for i in range(len(comp)):
        assert (comp[i] == composition[i])

    # Check the mass fractions
    masses = np.array([8.23417034e-05, 6.01852416e-03, 5.18908498e-02, 
        4.44862308e-03, 1.79942904e-03, 1.18802551e-03, 1.12721877e-03, 
        8.12286630e-04, 9.65087082e-04, 2.66997189e-03, 2.15115000e-03, 
        5.35144644e-05, 2.19025874e-03, 5.25120426e-03, 4.04483578e-04, 
        1.38737151e-03, 7.11361052e-04, 3.85318349e-06, 4.21104214e-02, 
        2.86108567e-01, 1.46199750e-01, 4.42425707e-01])
    for i in range(len(masses)):
        assert_approx_equal(masses[i], mass_frac[i], significant = 6)

    # Test the equations of state at single-phase liquid conditions
    Tr = 296.6
    Sr = 35.
    Pr = 32.8e6

    # Density
    rho_g = 850.31491352
    rho_o = 850.31491352
    rho_eos = oil.density(mass_frac, Tr, Pr)

    # Solubility
    Cs = np.array([
       [5.92415779e-03, 2.81591197e+00, 3.44736810e+00, 5.77943762e-02,
        1.69198691e-02, 1.50914876e-03, 1.44330396e-03, 2.24792818e-04,
        2.24927456e-04, 1.11477494e-04, 2.81098395e-15, 7.01050781e-14,
        1.06549666e-14, 1.27385349e-17, 3.61365211e-16, 1.38226388e-18,
        3.07746835e-19, 7.84510975e-21, 4.57269216e-24, 4.11926002e-40,
        7.46379392e-59, 8.56245548e-71],
       [5.92415779e-03, 2.81591197e+00, 3.44736810e+00, 5.77943762e-02,
        1.69198691e-02, 1.50914876e-03, 1.44330396e-03, 2.24792818e-04,
        2.24927456e-04, 1.11477494e-04, 2.81098395e-15, 7.01050781e-14,
        1.06549666e-14, 1.27385349e-17, 3.61365211e-16, 1.38226388e-18,
        3.07746835e-19, 7.84510975e-21, 4.57269216e-24, 4.11926002e-40,
        7.46379392e-59, 8.56245548e-71]
    ])
    Cs_eos = oil.solubility(mass_frac, Tr, Pr, Sr)

    # Equilibrium
    m = np.array([
        [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00],
        [8.23417034e-05, 6.01852416e-03, 5.18908498e-02, 4.44862308e-03,
         1.79942904e-03, 1.18802551e-03, 1.12721877e-03, 8.12286630e-04,
         9.65087082e-04, 2.66997189e-03, 2.15115000e-03, 5.35144644e-05,
         2.19025874e-03, 5.25120426e-03, 4.04483578e-04, 1.38737151e-03,
         7.11361052e-04, 3.85318349e-06, 4.21104214e-02, 2.86108567e-01,
         1.46199750e-01, 4.42425707e-01]
    ])
    xi = np.array([
        [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
         0.00000000e+00, 0.00000000e+00],
        [4.51480703e-04, 2.10052392e-02, 4.96815904e-01, 2.27238438e-02,
         6.26779906e-03, 3.13949313e-03, 2.97880437e-03, 1.72924338e-03,
         2.05453393e-03, 4.75882137e-03, 3.92592187e-03, 1.05227519e-04,
         3.99729664e-03, 8.21453680e-03, 6.74271798e-04, 2.00717923e-03,
         1.02916128e-03, 5.57459185e-06, 5.37024300e-02, 2.06834066e-01,
         6.69712630e-02, 9.06079090e-02]
    ])
    K = np.array(
       [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 
        np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 
        np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    ])
    m_eos, xi_eos, K_eos = oil.equilibrium(mass_frac, Tr, Pr)

    # Check the results
    
    # Get the inputs to coefs
    M = oil.M
    Pc = oil.Pc
    Tc = oil.Tc
    omega = oil.omega
    delta = oil.delta
    Aij = oil.Aij
    Bij = oil.Bij
    delta_groups = oil.delta_groups
    calc_delta = oil.calc_delta
    from tamoc import dbm_p as dbm_f
    A, B, Ap, Bp, z_yk = dbm_f.coefs(Tr, Pr, mass_frac, M, Pc, Tc, omega,
        delta, Aij, Bij, delta_groups, calc_delta)
    z, A, B, Ap, Bp, z_yk = \
        dbm_f.z_pr(Tr, Pr, mass_frac, M, Pc, Tc, omega, delta, Aij, Bij,
        delta_groups, calc_delta)
    fug = dbm_f.fugacity(Tr, Pr, mass_frac, M, Pc, Tc, omega, delta, Aij, Bij, 
        delta_groups, calc_delta)
    
    check_eos(len(mass_frac), rho_g, rho_o, rho_eos, Cs, Cs_eos, m, xi, K,
        m_eos, xi_eos, K_eos)

    # Test the equations of state at two-phase liquid conditions
    Tr = 241.5
    Sr = 35.
    Pr = 10.4e6

    # Equilibrium
    m = np.array([
        [5.71026516e-05, 1.35594796e-03, 2.22816445e-02, 6.45564927e-04,
         1.10535276e-04, 4.19430436e-05, 2.85574345e-05, 1.10284519e-05,
         1.02831663e-05, 1.30913539e-05, 7.45056762e-06, 1.22386064e-07,
         5.94269569e-06, 9.40395302e-06, 4.43360083e-07, 7.04695136e-07,
         3.09171046e-07, 1.39993598e-09, 2.42542764e-05, 8.16028748e-07,
         2.94956442e-10, 7.98224650e-12],
        [2.52390517e-05, 4.66257620e-03, 2.96092053e-02, 3.80305816e-03,
         1.68889377e-03, 1.14608246e-03, 1.09866133e-03, 8.01258178e-04,
         9.54803916e-04, 2.65688053e-03, 2.14369943e-03, 5.33920783e-05,
         2.18431604e-03, 5.24180031e-03, 4.04040218e-04, 1.38666681e-03,
         7.11051881e-04, 3.85178356e-06, 4.20861672e-02, 2.86107751e-01,
         1.46199750e-01, 4.42425707e-01]
    ])
    xi = np.array([
        [1.40788678e-03, 2.12800554e-02, 9.59277057e-01, 1.48281927e-02,
         1.73130406e-03, 4.98408939e-04, 3.39347826e-04, 1.05573150e-04,
         9.84386804e-05, 1.04922683e-04, 6.11438002e-05, 1.08213695e-06,
         4.87693041e-05, 6.61495247e-05, 3.32340142e-06, 4.58444502e-06,
         2.01133438e-06, 9.10738445e-09, 1.39086437e-04, 2.65270390e-06,
         6.07563750e-10, 7.35094205e-12],
        [1.77962475e-04, 2.09266458e-02, 3.64558740e-01, 2.49818851e-02,
         7.56517064e-03, 3.89480479e-03, 3.73365055e-03, 2.19358944e-03,
         2.61394872e-03, 6.08976870e-03, 5.03119218e-03, 1.35011584e-04,
         5.12651803e-03, 1.05448570e-02, 8.66153281e-04, 2.57989222e-03,
         1.32291122e-03, 7.16623946e-06, 6.90207672e-02, 2.65984841e-01,
         8.61240700e-02, 1.16520453e-01]
    ])
    K = np.array(
       [7.91114410e+00, 1.01688802e+00, 2.63133743e+00, 5.93557797e-01,
        2.28851951e-01, 1.27967630e-01, 9.08890163e-02, 4.81280353e-02,
        3.76589944e-02, 1.72293379e-02, 1.21529447e-02, 8.01514153e-03,
        9.51314398e-03, 6.27315519e-03, 3.83696685e-03, 1.77699091e-03,
        1.52038501e-03, 1.27087359e-03, 2.01513896e-03, 9.97313938e-06,
        7.05451740e-09, 6.30871393e-11
    ])
    m_eos, xi_eos, K_eos = oil.equilibrium(mass_frac, Tr, Pr)

    # Density
    rho_g = 114.49197813
    rho_o = 905.44930096
    rho_eos = np.zeros((2,1))
    rho_eos[0,0] = oil.density(m[0,:], Tr, Pr)[0,0]
    rho_eos[1,0] = oil.density(m[1,:], Tr, Pr)[1,0]

    # Solubility
    Cs = np.array([
       [5.85496543e-03, 7.04436605e+00, 5.39638018e+00, 1.37217864e-01,
        4.26514406e-02, 3.31478221e-03, 3.15560313e-03, 3.61064018e-04,
        4.36987872e-04, 1.95275216e-04, 6.23347509e-15, 1.22437825e-13,
        2.18700191e-14, 6.84414638e-17, 6.59052417e-16, 2.49550879e-18,
        4.46706649e-19, 9.42273024e-21, 5.38731548e-24, 3.81664867e-40,
        5.49270933e-59, 1.14375558e-66],
       [5.85496760e-03, 7.04436694e+00, 5.39638153e+00, 1.37217887e-01,
        4.26514484e-02, 3.31478300e-03, 3.15560377e-03, 3.61064108e-04,
        4.36987976e-04, 1.95275277e-04, 6.23347600e-15, 1.22437806e-13,
        2.18700212e-14, 6.84414770e-17, 6.59052440e-16, 2.49550901e-18,
        4.46706688e-19, 9.42273062e-21, 5.38731754e-24, 3.81665083e-40,
        5.49271266e-59, 1.14375619e-66]
    ])
    Cs_eos = np.zeros((2,len(mass_frac)))
    Cs_eos[0,:] = oil.solubility(m[0,:], Tr, Pr, Sr)[0,:]
    Cs_eos[1,:] = oil.solubility(m[1,:], Tr, Pr, Sr)[1,:]

    # Check the resutls
    check_eos(len(mass_frac), rho_g, rho_o, rho_eos, Cs, Cs_eos, m, xi, K,
        m_eos, xi_eos, K_eos)