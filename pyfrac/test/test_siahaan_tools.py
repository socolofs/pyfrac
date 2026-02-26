"""
test_siahaan_tools.py
---------------------

Test the tools to read in profile data of rock properties and to use that
data to create `siahaan_model.FractureRock` objects.

"""
# S. Socolofsky, Texas A&M University, May 2025, <socolofs@tamu.edu>

from pyfrac import siahaan_tools

import os
import numpy as np
from numpy.testing import assert_approx_equal


DATA_DIR = os.path.realpath(os.path.join(
    os.path.dirname(__file__), '../data'))

# ===========================================================================
# Functions to get the information needed by the tests
# ===========================================================================

def siahaan_file_params():
    """
    Set up constant parameter input values and profile file for the Siahaan 
    model

    Returns
    -------
    seafloor : float
        Depth of the seabed, m
    reservoir : float
        Depth of the top of the reservoir, m
    w0 : float
        Asperity at zero stress, m
    fc : float
        Fractional contact area of apserities, --
    profile_fname : os.path
        Absolute real file path to the profile of parameter values

    """
    seafloor = 2610.379      # Depth of the seabed, m
    reservoir = 3193.430     # Depth of the reservoir, m
    w0 = 0.001               # Asperity at zero stress, m
    fc = 0.005               # Fractional contact area of apserities, --
    profile_fname = os.path.join(DATA_DIR, 'rock_profile_data.csv')

    return (seafloor, reservoir, w0, fc, profile_fname)

def get_input_data_from_file(seafloor, reservoir, w0, fc, profile_fname):
    """
    Set input parameters for the Siahaan model from a profile of parameter
    values

    Parameters
    ----------
    seafloor : float
        Depth of the seabed, m
    reservoir : float
        Depth of the top of the reservoir, m
    w0 : float
        Asperity at zero stress, m
    fc : float
        Fractional contact area of apserities, --
    profile_fname : os.path
        Absolute real file path to the profile of parameter values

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
    # Read the data from the file
    frac_data, frac_vars, frac_units = siahaan_tools.read_fracture_props(
        profile_fname)
    
    # Create a FractureRock object from these data
    rock = siahaan_tools.get_rock_fracture(seafloor, reservoir, w0, 
        frac_data, frac_vars, frac_units, fc=fc)

    # Create a geo_sequence with these data
    geo_sequence = [rock]
    
    # Choose the grid size
    delta_s = 8.
    dx = 1.
    dy = 1.

    # Return these properties
    return (geo_sequence, delta_s, dx, dy)

def return_fr_file_results():
    """
    Create a dictionary of expected results for the `FractureRock` methods
    when initializied from the file of profile data.

    """ 
    # Set the expected results for each method
    fr_results = {
        's' : 350.,
        'Sw' : 0.3,
        'z' : 2887.280182446231,
        'm' : 1.5324382401313998,
        'x' : -98.94973999987165,
        'y' : -185.12910015815595,
        'Ta' : 286.9212905167097,
        'Sa' : 35.,
        'p_hyd' : 29081961.396364182,
        'S_hmin' : 31250229.05510189,
        'E' : 296203041.27988166,
        'w' : 0.00023129959615357984,
        'kz' : 1.0699892076248166e-09,
        'krw' : 0.0015999999999999994,
        'krp' : 0.48999999999999994,
        'Pc' : 302.637796018982
    }

    return fr_results

# ===========================================================================
# Functions to implement repeated tests
# ===========================================================================

def check_FractureRock(rock, fr_results, z_top, z_bot, w0, profile_data=None, 
        profile_names=None, s_f=None, m_f=None, beta=0.0203e6, sigma_0=None, 
        Shmin_f=None, E=None, C_frac=1.845e-7, fc=4.65e-5, T0=277.48, 
        Tgrad=0.03, Tz_f=None, S_bkg=35., ph_0=None, phi=1.0, tau=4.16667, 
        Swirr=0.1, Spirr=0., gamma=0.035, theta=np.pi):
    """
    Compare `FractureRock` attributes and methods to expected values
    
    Parameters
    ----------
    rock : FractureRock
        A `FractureRock` object for this rock matrix
    fr_results : dict
        A dictionary of inputs and outputs giving the expected results of 
        each of the `FractureRock` object methods
    z_top : float
        Depth at the top of this rock layer, m
    z_bot : float
        Depth at the bottom of this rock layer, m
    w0 : float 
        Fracture asperity length under zero axial stress, m
    profile_data : ndarray, default=None
        An array of data in which the first column is depth and subsequent
        columns may contain data for background temperature, background
        salinity, hydrostatic pressure, least principle rock stress, Young's
        modulus, or compression factor.  Subsequent optional parameters below
        specify whether these data are provided, and in which column.
    profile_names : list, default=None
        A list of string variable names corresponding to the data in 
        `profile_data`
    s_f : str, default=None
        A flag indicating whether the fracture path is meandering.  If a `str`,
        then the value indicates the variable name in `profile_data` that
        contains the position along the path in distance from the seafloor.
        If `None`, then the fracture is assumed to be vertical.
    m_f : str, default=None
        A flag indicating whether the fracture path is sloping.  If a `str`,
        then the value indicates the variable name in `profile_data` that
        contains the slope of the fracture below each depth measurement.
        If `None`, then the fracture is assumed to be vertical.    
    beta: float, default=0.0203e6
        Growth rate of the least principle axial stress of the rock matrix,
        Pa/m.  This value is ignored if `shmin` is provided in the 
        `profile_data`.
    sigma_0 : float, default=None.
        Total stress in rock matrix, Pa, at a depth of `z_top`.  If `None`, 
        then `sigma_0` is set to the local hydrostatic pressure at the 
        seabed.  This value is ignored if `shmin` is provided in the 
        `profile_data`.
    Shmin_f : int, default=None
        Flag indicating whether the `profile_data` contain values for `Shmin`.
        If this parameter is not `None`, the value provided should be the
        string name in `profile_names` that corresponds to this parameter.
    E : float or str, default=`None`
        The value of the Young's modulus, Pa.  If a `float`, then this value
        is assumed constant through the rock layer.  If a `str`, then the 
        value provided should be the string name in `profile_names` that
         corresponds to this parameter.  If `None`, then the model assumes that
        `C_frac` is provided, and `E` is computed from E = fc * C_frac.
    C_frac : float or str, default=1.845e-7
        Parameter of the fracture width model, equal to 1. / (E * fc), where
        E is the Young's modulus and fc is the fractional area of the 
        asperities.  C_frac has units of 1/Pa.  If a `str`, then the 
        value provided should be the string name in `profile_names` that
        corresponds to this parameter.  
    fc : float, default=4.65e-5
        The fractional contact area of the rock asperities, --.  This 
        value is always assumed constant.
    T0 : float, default=277.48
        Temperature at the top of this rock layer, 
    Tgrad: float, default=0.03
        Background geothermal temperature gradient, K/m
    Tz_f : str, default=None
        Flag indicating whether the `profile_data` contain values for 
        background temperature.  If this parameter is not `None`, the value 
        provided should be the string name in `profile_names` that
        corresponds to this parameter.  
    S_bkg : float or str, default=35
        Background salt concentration in water, psu.  If a `str`, then the 
        value provided should be the string name in `profile_names` that
        corresponds to this parameter.  
    ph_0 : float, default=None
        Hydrostatic pressure in the pore water at the top of this rock
        layer, Pa.  If `None`, then the pressure is computed using
        P = Pa + rho_w * g * z_top with Pa = atmospheric pressure and rho_w
        taken as 1045 kg/m^3.
    phi : float, default=1.0
        Porosity of the background rock matrix m^3/m^3
    tau : float, default=4.16667
        Tortuosity of the rock fracture, m/m
    Swirr : float, default=0.1
        Irreducible saturation of water in the fracture, --
    Spirr : float, default=0.
        Irreducible saturation of petroleum in the fracture, --
    gamma: float, default=0.035
        Interfacial tension between petroleum and seawater, N/m
    theta : float, default=np.pi
        Contact angle of petroleum interfacial fluid, rad

    """
    # Check the initialization results
    assert rock.z_top == z_top
    assert rock.z_bot == z_bot
    assert rock.w0 == w0
    assert rock.s_f == s_f
    assert rock.m_f == m_f
    assert rock.beta == beta
    assert rock.sigma_0 == sigma_0
    assert rock.Shmin_f == Shmin_f
    assert rock.C_frac == C_frac
    assert rock.fc == fc
    assert rock.E == E
    assert rock.T0 == T0
    assert rock.Tgrad == Tgrad
    assert rock.Tz_f == Tz_f
    assert rock.S_bkg == S_bkg
    assert rock.ph_0 == ph_0
    assert rock.phi == phi
    assert rock.tau == tau
    assert rock.Swirr == Swirr
    assert rock.Spirr == Spirr
    assert rock.gamma == gamma
    assert rock.theta == theta

    # Check the attributes associated with the profile of properties
    assert rock.s_min == 0.
    if isinstance(rock.s_f, type(None)):
        assert rock.s_max == (z_bot - z_top)
    else:
        assert rock.s_max == rock.s_max

    # Check that the profile object has the right properties names
    ztsp = ['s', 'Ta', 'Sa', 'ph']
    for i in range(len(ztsp)):
        assert ztsp[i] == rock.profile.ztsp[i]
    param_names = ['z', 'm', 'Shmin', 'E', 'x', 'y']
    for i in range(len(param_names)):
        assert param_names[i] in rock.profile.f_names
    atmo_gases = ['nitrogen', 'oxygen', 'argon', 'carbon_dioxide']
    for i in range(len(atmo_gases)):
        assert atmo_gases[i] in rock.profile.f_names

    # Check method results at one depth
    s = fr_results['s']
    Sw = fr_results['Sw']
    assert_approx_equal(fr_results['z'], rock.depth(s), significant = 6)
    assert_approx_equal(fr_results['m'], rock.slope(s), significant = 6)
    assert_approx_equal(fr_results['x'], rock.x_coord(s), significant = 6)
    assert_approx_equal(fr_results['y'], rock.y_coord(s), significant = 6)
    assert_approx_equal(fr_results['Ta'], rock.T_ambient(s), significant = 6)
    assert_approx_equal(fr_results['Sa'], rock.S_ambient(s), significant = 6)
    pw = rock.p_hydrostatic(s)
    assert_approx_equal(fr_results['p_hyd'], pw, significant = 6)
    assert_approx_equal(fr_results['S_hmin'], rock.S_hmin(s), significant = 6)
    assert_approx_equal(fr_results['E'], rock.elastic_modulus(s), 
        significant = 6)
    w = rock.fracture_width(s, pw) 
    assert_approx_equal(fr_results['w'], w, significant = 6)
    assert_approx_equal(fr_results['kz'], rock.bulk_permeability(w), 
        significant = 6)
    krw, krp = rock.relative_permeability(fr_results['Sw'])
    assert_approx_equal(fr_results['krw'], krw, significant = 6)
    assert_approx_equal(fr_results['krp'], krp, significant = 6)
    assert_approx_equal(fr_results['Pc'], rock.capillary_pressure(w), 
        significant = 6)

# ===========================================================================
# Unit tests
# ===========================================================================

def test_FractureRock():
    """
    Test the FractureRock object using profile data

    Test that the FractureRock object is created correctly when initialized 
    from a file of profile data.  

    """
    # Create a list of FractureRock objects from a file of profile data
    seafloor, reservoir, w0, fc, profile_fname = \
        siahaan_file_params()
    geo_sequence, delta_s, dx, dy = get_input_data_from_file(seafloor, 
        reservoir, w0, fc, profile_fname)

    # Set the expected results for each method
    fr_results = return_fr_file_results()

    # Check that the FractureRock object is created correctly
    check_FractureRock(geo_sequence[0], fr_results, seafloor, reservoir, w0, 
        fc=fc, s_f='s', m_f='m', Shmin_f='shmin', E='Youngs Modulus',
        Tz_f='temperature')


