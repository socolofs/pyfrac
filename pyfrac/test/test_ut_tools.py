"""
test_ut_tools.py
----------------

Test the tools to read in profile data of rock properties and to use that
data to create an `ambient.Profile` object that can interpolate the data during
creation of the `ut_model` `ModelGrid`.

"""
# S. Socolofsky, Texas A&M University, June 2025, <socolofs@tamu.edu>

from pyfrac import ut_tools

import os
import numpy as np
from numpy.testing import assert_approx_equal
from numpy.testing import assert_array_almost_equal

DATA_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), '../data'))

# ===========================================================================
# Functions to get the information needed by the tests
# ===========================================================================

def get_input_data_from_file():
    """
    Use the `ut_tools` module and the `get_fracture_profile` function to read
    the profile data.

    Returns
    -------
    profile : ambient.Profile
        The `ambient.Profile` object created from the data read from file
    fc : float
        Value passed for the fractional contact area of the asperities, --
    Pcr : float
        Value passed as the critical fracture strength, Pa
    S_bkg : float
        Value passed as the background salinity, kg/kg
    ph_0 : float
        Value passed for the hydrostatic pressure, Pa.  If `None`, then the
        `get_fracture_profile` function should compute the hydrostatic pressure
        profile

    """
    # Set the file name to read
    fname = os.path.join(DATA_DIR, 'rock_const_data.csv')
    
    # Set the parameter values for the function call
    fc = 0.005
    Pcr = 1.
    S_bkg = 0.035
    ph_0 = None
    
    # Read the data from the file
    profile = ut_tools.get_fracture_profile(fname, fc, Pcr, S_bkg, ph_0)
    
    # Return the results
    return (profile, fc, Pcr, S_bkg, ph_0)

def return_file_results():
    """
    Create a dictionary of expected results for comparing to the `profile` 
    object created from the data in the rock properties file.

    Returns
    -------
    profile_results : dict
        A dictionary of expected parameter values to compare to the values
        read from the file and stored in the `profile` object.

    """ 
    # Set the expected results for each method
    profile_results = {
        'fc' : 0.005,
        'Pcr' : 1.,
        'S_bkg' : 0.035,
        'ph_0' : None,
        'hydrstat_pressure' : 29748728.88652498,
        'col' : 41,
        'x' : np.array([0., 0.]),
        'y' : np.array([0., 0.]),
        'z' : np.array([2.610378999999999905e+03, 3.193429999999995744e+03]),
        'E' : np.array([2.4e9, 2.4e9]),
        'total_stress' : np.array([2.676016979955000058e+07, 
            3.824627449954991788e+07]),
        'temperature' : np.array([4.333000000000026830e+00, 
            2.340605583750004826e+01]) + 273.15      
    }

    return profile_results

# ===========================================================================
# Functions to implement repeated tests
# ===========================================================================

def check_ut_profile(profile, profile_results, fc, Pcr, S_bkg, ph_0):
    """
    Check that the data in the `profile` match the expected results
    
    Parameters
    ----------
    profile : ambient.Profile
        The `ambient.Profile` object created from the data read from file
    profile_results : dict
        A dictionary of expected parameter values to compare to the values
        read from the file and stored in the `profile` object.
    fc : float
        Value passed for the fractional contact area of the asperities, --
    Pcr : float
        Value passed as the critical fracture strength, Pa
    S_bkg : float
        Value passed as the background salinity, kg/kg
    ph_0 : float
        Value passed for the hydrostatic pressure, Pa.  If `None`, then the
        `get_fracture_profile` function should compute the hydrostatic pressure
        profile
    
    """
    # Get the coordinates where we are checking results
    zp = profile_results['z']
    
    # Check that the profile spans the correct range of depths
    assert profile.z_min == profile_results['z'][0]
    assert profile.z_max == profile_results['z'][1]
    
    # Get data from the profile object
    xp = profile.get_values(zp, 'x').flatten()
    yp = profile.get_values(zp, 'y').flatten()
    Ep = profile.get_values(zp, 'E').flatten()
    sigma_p = profile.get_values(zp, 'total_stress').flatten()
    Tp = profile.get_values(zp, 'temperature').flatten()    
    
    # Check that the correct data are returned
    assert_array_almost_equal(xp, profile_results['x'], decimal=6)
    assert_array_almost_equal(yp, profile_results['y'], decimal=6)
    assert_array_almost_equal(Ep, profile_results['E'], decimal=6)
    assert_array_almost_equal(sigma_p, profile_results['total_stress'],
        decimal=6)
    assert_array_almost_equal(Tp, profile_results['temperature'],
        decimal=6)
    
    # Check remaining values
    zc = np.mean(zp)
    Pcr = profile.get_values(zc, 'Pcr')[0]
    C_frac = profile.get_values(zc, 'C_frac')[0]
    Sc = profile.get_values(zc, 'salinity')[0]
    pc = profile.get_values(zc, 'hydrstat_pressure')[0]
    
    assert_approx_equal(Pcr, profile_results['Pcr'], significant=6)
    assert_approx_equal(C_frac, 1. / (Ep[0] * profile_results['fc']), 
        significant=6)
    assert_approx_equal(Sc, profile_results['S_bkg'])
    assert_approx_equal(pc, profile_results['hydrstat_pressure'])

# ===========================================================================
# Unit tests
# ===========================================================================

def test_file_read():
    """
    Test getting an `ambient.Profile` object from the data stored in 
    `../data/rock_const_data.csv` using the `ut_tool` function
    `get_fracture_profile`.
    
    """
    # Read the data from the file
    profile, fc, Pcr, S_bkg, ph_0 = get_input_data_from_file()
    
    # Get the expected results
    profile_results = return_file_results()
    
    # Check that the profile contains the expected results
    check_ut_profile(profile, profile_results, fc, Pcr, S_bkg, ph_0)
    
    
    
