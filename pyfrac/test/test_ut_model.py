"""
test_ut_model.py
----------------

Unit tests for the UT Unsteady Fracture Model.

"""
# S. Socolofsky, Texas A&M University, May 2025, <socolofs@tamu.edu>

from pyfrac import ut_model, ut_tools, eos_tools

from pyfrac.test import test_siahaan_model
from pyfrac.test import test_eos_tools
from pyfrac.test import test_model_coupling
from pyfrac.test import test_ut_tools

from tamoc import seawater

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

def ut_model_from_constants(seafloor, reservoir):
    """
    Define the boundary conditions for a cold start of the UT unsteady
    fracture model.  We select parameter values to try to exactly match
    the values used in the Siahaan steady-state model when initialized form
    constant user data.

    Parameters
    ----------
    seafloor : float
        Water depth at the seabed, m
    reservoir : float
        Depth at the bottom of the rock layer and top of the reservoir, m

    Returns
    -------
    qt : float
        Heat flux, W/m^2, entering the fracture from the reservoir
    ngrids : int
        Number of grid cells in the hydraulic model
    delta_s : float
        Grid size along the fracture trajectory (m)
    dy : float
        The horizontal length along the fracture plane, m
    dx : float
        The horizontal length mutually orthogonal to the s- and y-
        coordiantes, m
    rock_type : int
        Flag indicating the type of sediments (0 = sand, 1 = mud, 2 = silt).
        Used to select default rock parameter values from the `ut_model`
        `Lithology` class object
    row : int
        Number of grid cells in the lateral directions.  Because we only 
        consider a vertical, one-dimensional model, `row` must always be 1.
    slope : float
        The slope of the fracture plane.  The model does not allow for 
        non-vertical fracture planes in the buoyancy term of the `ut_model`;
        hence, `slope` must be 0.
    
    """
    # Set some model constants that must be selected by the user
    qt = 40.1e-3
    ngrids = 41
    rock_type = 1
    dy = 1.
    dx = 1.
    S_bkg = 35.
    S_res = 35.

    # Compute the grid size to match the geometry
    delta_s = (reservoir - seafloor) / np.float64(ngrids - 1)

    # We only consider vertical, one-dimensional models
    row = 1
    slope = 0.

    # Critical tensile stress for fracture formation
    Pcr = 1.

    # Tortuosity
    tau = 4.6

    return (qt, ngrids, delta_s, dy, dx, rock_type, row, slope, S_bkg, 
        S_res, Pcr, tau)

def volume_to_mass_flux(qg, qo, qw, oil, mass_frac, Ta, Sa, Pa):
    """
    The UT Model is initialized from mass flux, but the Siahaan model is 
    initialized from volume flux.  Also, the Siahaan model computes fluxes
    per second; whereas, the UT Model is in per year.  Convert the Siahaan 
    model input parameters to values relevant to the UT fracture model.

    Parameters
    ----------
    qg : float
        Gas volume flux in m^3/m^2/s
    qo : float
        Liquid petroleum flux in m^3/m^2/s
    qw : float
        Water volume flux in m^3/m^2/s
    oil : FluidMixture
        A discrete bubble model `FluidMixture` object with the equations of 
        state for the petroluem fluid
    Ta : float
        Ambient temperature at the seabed, K
    Sa : float
        Ambient salinity at the seabed, psu
    Pa : float
        Ambient pressure at the seabed, Pa

    Returns
    -------
    qg : float
        Gas mass flux in kg/m^2/year
    qo : float
        Oil mass flux in kg/m^2/year
    qw : float
        Water mass flux in kg/m^2/year

    """
    # Compute the petroleum densities at ambient conditions
    dng = eos_tools.petroleum_density(mass_frac, oil, Ta, Pa, 0)
    dno = eos_tools.petroleum_density(mass_frac, oil, Ta, Pa, 1)

    # Compute the water density
    dnw = eos_tools.seawater_density(Ta, Sa, Pa)

    # Compute the mass fluxes
    qg = qg * dng * 86400. * 365.
    qo = qo * dno * 86400. * 365.
    qw = qw * dnw * 86400. * 365.
    print(dno)

    return (qg, qo, qw)

def ut_model_constant_inputs(conv2mass_flux=True):
    """
    Define the expected values for all of the UT unsteady fracture model 
    inputs when starting from user-defined constants.  We select these value
    to try to exactly match the conditions used in the Siahaan steady-state
    model tests initialized from constant input data.
    
    Parameters
    ----------
    conv2mass_flux : bool, default=True
        Convert boundary conditions from volume flux to mass flux.  The UT
        model requires mass flux as the boundary condition, but the Siahaan
        model uses volume flux.  Moreover, we normally measure volume flux, 
        and can only convert to mass flux after knowning fluid densities, 
        which depends on ambient pressure and temperature.  This parameter
        specifies whether the provided volume fluxes should be converted to
        mass fluxes here (`True`), or whether they will be converted
        elsewhere (`False`).
    
    Returns
    -------
    ut_start : dict
        A dictionary containing all of the parameter values that need to be
        provided to create a `ut_model.ModelGrid` object
    ut_sim_inputs : dict
        A dictionary of input values to pass to the `simulate` method to 
        initialize a simulation from constant parameter values (cold start) 

    """
    # Get the model boundary conditions
    qp, qw, fp_type = \
        test_siahaan_model.siahaan_boundary_conditions()
    qg, qo = test_model_coupling.gas_oil_flux(qp, fp_type)

    # Get the oil object
    composition, mass_frac, oil, oil_data, oil_units = \
        test_eos_tools.get_oil_model()

    # Get some of the ambient conditions data
    seafloor, reservoir, w0, beta, E, fc, ph_0, grad_T, T_seabed = \
        test_siahaan_model.siahaan_constant_params()
    C_frac = 1. / (E * fc) * 0.5e-1
    bulk_density = beta / 9.81

    # Get the model parameters unique to the UT model
    qt, ngrids, delta_s, dy, dx, rock_type, row, slope, S_bkg, S_res, \
        Pcr, tau = ut_model_from_constants(seafloor, reservoir)

    # Compute the temperature of the reservoir
    T_res = T_seabed + grad_T * np.float64(ngrids - 1) * delta_s
    
    # Initialize some of the UT Model auxiliary objects
    rock = ut_model.Lithology(bulk_density)
    fluids = ut_model.SeepFluids(oil)
    fracture = ut_model.Fracture(w0, tau)

    # Convert volume flux boundary conditions to mass flux
    if conv2mass_flux:
        print(qo)
        qg, qo, qw = volume_to_mass_flux(qg, qo, qw, oil, mass_frac, T_seabed, 
            S_bkg, ph_0)
        print(qo)

    # Store the input values in a dictionary
    ut_start = {
        'seafloor' : seafloor,
        'slope' : slope,
        'row' : row,
        'col' : ngrids,
        'dx_0' : delta_s, 
        'dy_0': dy,
        'dz_0' : dx, 
        'rock' : rock,
        'rock_type' : rock_type, 
        'fluids' : fluids, 
        'mass_frac' : mass_frac, 
        'fracture' : fracture, 
        'surf_T' : T_seabed - 273.15, 
        'Tgrad' : grad_T, 
        'T_res' : T_res - 273.15,
        'S_bkg' : S_bkg / 1000., 
        'S_res' : S_res / 1000.,
        'profile' : None,
        'C_frac_0' : C_frac,
        'Pcr_0' : Pcr
    }

    ut_sim_inputs = {
        'qw' : qw,  
        'qg' : qg, 
        'qo' : qo, 
        'qt' : qt,
        'wb' : 2.5e-4,
        'out_dir' : OUT_DIR + '/',
        'curr_t' : 0.,
        'dt_ini' : 0.3, 
        'N_save' : 10, 
        'N_show' : 10, 
        'N' : 60
    }

    return (ut_start, ut_sim_inputs)

def ut_model_file_inputs(conv2mass_flux=True):
    """
    Define the input parameters to the `re_simulate` method of the UT unsteady
    fracture model.  We are using a hot-start file provided from Kehua You and
    included in the `../data` directory of `pyfrac`; hence, we must choose
    input parameters that correspond to the case simulated in the file.

    Parameters
    ----------
    conv2mass_flux : bool, default=True
        Convert boundary conditions from volume flux to mass flux.  The UT
        model requires mass flux as the boundary condition, but the Siahaan
        model uses volume flux.  Moreover, we normally measure volume flux, 
        and can only convert to mass flux after knowning fluid densities, 
        which depends on ambient pressure and temperature.  This parameter
        specifies whether the provided volume fluxes should be converted to
        mass fluxes here (`True`), or whether they will be converted
        elsewhere (`False`).
    
    Returns
    -------
    ut_start : dict
        A dictionary containing all of the parameter values that need to be
        provided to create a `ut_model.ModelGrid` object
    ut_sim_inputs : dict
        A dictionary of input values to pass to the `simulate` method to 
        initialize a simulation from constant parameter values (cold start)
    
    """
    # Set the path and file name of the hotstart file
    hotstart_file = os.path.join(DATA_DIR, 'ut_model_hotstart.dat')

    # Set the parameter values unique to this simulation
    d0 = 0.007               
    nd = 33.                 
    D0 = 0.002         
    if conv2mass_flux:       
        # Mass conversion includes conversion from 1/s to 1/yr...
        # See volume_to_mass_flux above
        dno = 852. * 86400. * 365
    else:
        # Don't convert units...leave in units of Siahaan and model_coupling
        # modules
        dno = 1.
    qp = (4./3.) * np.pi * (d0/2.)**3 * nd / 60. / (np.pi * (D0/2.)**2) * \
        dno
    
    fp_type = 1
    qg, qo = test_model_coupling.gas_oil_flux(qp, fp_type)
    qw = 0.
    qt = 40.1e-3
    seafloor = 2000.
    rock_type = 1
    Tgrad = 0.0327125
    curr_t = 1000. * 365. * 86400.
    curr_timestep = 7350
    dt_init = 30. * 60.
    slope = 0.
    row = 1
    dy = 1.
    dx = 1.

    # Get the oil object
    composition, mass_frac, oil, oil_data, oil_units = \
        test_eos_tools.get_oil_model()

    # Create the rock, fluid, and fracture objects using default parameter
    # values
    rock = ut_model.Lithology()
    fluids = ut_model.SeepFluids(oil)
    fracture = ut_model.Fracture()

    # Read some of the input parameters from the hotstart file
    in_data = np.loadtxt(hotstart_file)
    m,n = in_data.shape
    ngrids = m
    delta_s = (in_data[1,0] - in_data[0,0]) * 1000. 
    T_seabed = in_data[0,1]
    T_res = in_data[-1,1]
    S_res = in_data[-1,9]
    S_bkg = np.mean(in_data[0:-1,9])

    # Store the variables that allow you to create the ModelGrid object
    ut_start = {
        'seafloor' : seafloor,
        'slope' : slope,
        'row' : row,
        'col' : ngrids,
        'dx_0' : delta_s, 
        'dy_0': dy,
        'dz_0' : dx, 
        'rock' : rock,
        'rock_type' : rock_type, 
        'fluids' : fluids, 
        'mass_frac' : mass_frac, 
        'fracture' : fracture, 
        'surf_T' : T_seabed, 
        'Tgrad' : Tgrad, 
        'T_res' : T_res,
        'S_bkg' : S_bkg, 
        'S_res' : S_res,
        'profile' : None,
        'C_frac_0' : 1.23e-7,
        'Pcr_0' : 1.e6
    }

    # Store the variables that will be passed to the `re_simulate` method
    ut_sim_inputs = {
        'qw' : qw, 
        'qg' : qg, 
        'qo' : qo, 
        'qt' : qt, 
        'wb' : 2.5e-4,
        'load_file' : hotstart_file, 
        'out_dir' : OUT_DIR + '/',
        'base_name' : 'ut_hostart',
        'curr_t' : curr_t, 
        'curr_timestep' : curr_timestep, 
        'dt_ini' : dt_init, 
        'N_save' : 10,
        'N_show' : 10, 
        'N' : curr_timestep + 31,
        'use_variable_phi' : False,
        'fate_model' : None, 
        'N_pre_qsink' : 5, 
        'N_qsink_phase' : 5
    }

    return (ut_start, ut_sim_inputs)


def ut_start_build_results():
    """
    Create a dictionary of key results to check upon instantiation of a 
    `ModelGrid` object conforming to the case initiated from constant user
    inputs.

    Returns
    -------
    build_results : dict
        A dictionary of initial grid point and file grid point parameter 
        values for all variables in the `parm_names` attribute of the 
        `ModelGrid` plus some additional key variables.

    """
    build_results = {
        'pw' : np.array([26760169.79955   , 32737287.97349996]), 
        'T' : np.array([ 4.333     , 23.40605584]), 
        'cm' : np.array([0., 0.]), 
        'sw' : np.array([1., 1.]), 
        'sh' : np.array([0., 0.]), 
        'sg' : np.array([0., 0.]), 
        'pcgw' : np.array([97627.11864407, 97627.11864407]),
        'phi' : np.array([0.0005, 0.0005]), 
        'dnw' : np.array([1039.84201032, 1037.53459728]), 
        'vsw' : np.array([0.00198822, 0.00125318]), 
        'dng' : np.array([0., 0.]), 
        'vsg' : np.array([0.003223277417183303, 0.00342955]), 
        'krw' : np.array([1., 1.]), 
        'krg' : np.array([0., 0.]), 
        'kx' : np.array([1.e-21, 1.e-21]), 
        'ky' : np.array([1.e-21, 1.e-21]),
        'lambda_r' : np.array([1.09      , 1.226607181672301]), 
        'cnstx' : np.array([6.86046332e-23, 0.00000000e+00]), 
        'cnsty' : np.array([0., 0.]),
        'dpth' : np.array([2610.379, 3193.43 ]),
        'total_stress' : np.array([26760169.79955   , 38246274.49954992]),
        'eff_stress' : np.array([      0.        , 5508986.52604996]),
        'Dmethanex' : np.array([2.4697668e-11, 2.4697668e-11]),
        'Dsaltx' : np.array([2.4697668e-11, 2.4697668e-11]),
        'w' : np.array([0.001     , 0.0006318632969639865])
    }

    return build_results

def ut_hotstart_build_results():
    """
    Create a dictionary of key results to check upon instantiation of a 
    `ModelGrid` object conforming to the hotstart file

    Returns
    -------
    build_results : dict
        A dictionary of initial grid point and file grid point parameter 
        values for all variables in the `parm_names` attribute of the 
        `ModelGrid` plus some additional key variables.

    """
    build_results = {
        'pw' : np.array([20502900., 28704060.]), 
        'T' : np.array([ 4.33, 30.5 ]), 
        'cm' : np.array([0., 0.]), 
        'sw' : np.array([1., 1.]), 
        'sh' : np.array([0., 0.]), 
        'sg' : np.array([0., 0.]), 
        'pcgw' : np.array([97627.11864407, 97627.11864407]),
        'phi' : np.array([0.0005, 0.0005]), 
        'dnw' : np.array([1037.0762200093043, 1033.4598683420897]), 
        'vsw' : np.array([0.001895992883997621, 0.001039945587574819]), 
        'dng' : np.array([0., 0.]), 
        'vsg' : np.array([0.00304   , 0.00328916]), 
        'krw' : np.array([1., 1.]), 
        'krg' : np.array([0., 0.]), 
        'kx' : np.array([1.e-21, 1.e-21]), 
        'ky' : np.array([1.e-21, 1.e-21]),
        'lambda_r' : np.array([1.09      , 1.24935272]), 
        'cnstx' : np.array([5.e-23, 0.00000000e+00]), 
        'cnsty' : np.array([0., 0.]),
        'dpth' : np.array([2000., 2800.]),
        'total_stress' : np.array([20502900.  , 36759482.64]),
        'eff_stress' : np.array([      0.        , 8055422.64]),
        'Dmethanex' : np.array([1.8e-11, 1.8e-11]),
        'Dsaltx' : np.array([1.8e-11, 1.8e-11]),
        'w' : np.array([0.001     , 0.0003712732425164472])
    }

    return build_results

def ut_start_soln():
    """
    Create a dictionary of key model results after simulating ten steps
    of the `ut_model` initialized from a cold start of constant input
    data.  We test the data normally displayed in the table of model results
    during a simulation and compare the results at the first and last grid
    cell.

    """
    ut_soln = {
        'T' : np.array([ 4.333     , 23.40605584]),
        'pw' : np.array([26760169.79955   , 33000112.156705137]),
        'pc' : np.array([144., 222.96024785125235]),
        'frac' : np.array([1, 1]), 
        'ap' : np.array([0.001, 0.0006458550409222249]),
        'sw' : np.array([1., 0.8024904787957736]),
        'sg' : np.array([0., 0.]),
        'so' : np.array([0., 0.19750952120422643]),
        'cl' : np.array([0.035, 0.035]),
        'cm' : np.array([0.        , 0.0028236709474056387]),
        'dno' : np.array([0., 850.4637967196082]),
        'dng' : np.array([0., 0.]),
        'kx_oil' : np.array([9.05797101e-12, 3.77833998083921e-12]),
        'indc2' : np.array([1, 3])
    }

    return ut_soln

def ut_hotstart_soln():
    """
    Create a dictionary of key model results after simulating 31 steps
    of the `ut_model` initialized from a hotstart file.  We test the data 
    normally displayed in the table of model results during a simulation and 
    compare the results at the first and last grid cell.

    """
    ut_soln = {
        'T' : np.array([ 4.33, 30.5 ]),
        'pw' : np.array([20502900.        , 29368971.578095306]),
        'pc' : np.array([144.        , 357.39662525390634]),
        'frac' : np.array([1, 1]), 
        'ap' : np.array([0.001    , 0.00040291370937735533]),
        'sw' : np.array([1.        , 0.20010507147600232]),
        'sg' : np.array([0., 0.]),
        'so' : np.array([0.        , 0.7998949285239977]),
        'cl' : np.array([0.035     , 0.035]),
        'cm' : np.array([0.        , 0.002471067725208921]),
        'dno' : np.array([0., 843.2951993179963]),
        'dng' : np.array([0., 0.]),
        'kx_oil' : np.array([1.00000000e-11, 1.6233945720421997e-12]),
        'indc2' : np.array([1, 3])
    }

    return ut_soln

# ===========================================================================
# Functions to implement repeated tests
# ===========================================================================

def check_ut_from_start(model, inputs, build_results):
    """
    Check that the input parameters were stored in the model attributes
    correctly and that the model grid matches the expected values

    Parameters
    ----------
    model : ModelGrid
        A `ut_model.ModelGrid` object that contains the simulation domain
    inputs : dict
        A dictionary of model input parameters used to create the `model`
        object
    build_results : dict
        A dictionary of results to check after object instantiation

    """
    # Check the model instantiation attributes
    assert model.seafloor == inputs['seafloor']
    assert model.slope == inputs['slope']
    assert model.row == inputs['row']
    assert model.col == inputs['col']
    assert model.dx_0 == inputs['dx_0']
    assert model.dy_0 == inputs['dy_0']
    assert model.dz_0 == inputs['dz_0']
    assert isinstance(model.rock, type(inputs['rock']))
    assert model.rock_type == inputs['rock_type']
    assert isinstance(model.fluids, type(inputs['fluids']))
    for i in range(len(model.mass_frac)):
        assert_approx_equal(model.mass_frac[i], inputs['mass_frac'][i], 
            significant = 6)
    assert isinstance(model.fracture, type(inputs['fracture']))
    
    if not isinstance(model.profile, type(None)):
        # Check the default values if a profile was provided
        assert model.surf_T == 4.5
        assert model.Tgrad == 0.0327
        assert model.S_bkg == 0.035
        assert model.C_frac_0==1.23e-7  
        assert model.Pcr_0==1.e6
    
    else:
        # Check the expected values if no profile was provided
        assert model.surf_T == inputs['surf_T']
        assert model.Tgrad == inputs['Tgrad']
        assert model.S_bkg == inputs['S_bkg']
        assert model.C_frac_0==inputs['C_frac_0']
        assert model.Pcr_0==inputs['Pcr_0']
        
    # Check the remaining inputs
    assert model.T_res == inputs['T_res']
    assert model.S_res == inputs['S_res']
    assert not model.sim_data

    # Check the build results after generating the grid and populating with
    # the initial conditions data.  We check the first and last grid cell
    # for each key variable.
    idx = [0, inputs['col']-1]
    j = 0
    for i in idx:
        assert_approx_equal(model.pw[i,0], build_results['pw'][j], 
            significant = 6)
        assert_approx_equal(model.T[i,0], build_results['T'][j], 
            significant = 6)
        assert_approx_equal(model.cm[i,0], build_results['cm'][j], 
            significant = 6)
        assert_approx_equal(model.sw[i,0], build_results['sw'][j], 
            significant = 6)
        assert_approx_equal(model.sh[i,0], build_results['sh'][j], 
            significant = 6)
        assert_approx_equal(model.sg[i,0], build_results['sg'][j], 
            significant = 6)
        assert_approx_equal(model.pcgw[i,0], build_results['pcgw'][j], 
            significant = 6)
        assert_approx_equal(model.phi[i,0], build_results['phi'][j], 
            significant = 6)
        assert_approx_equal(model.dnw[i,0], build_results['dnw'][j], 
            significant = 6)
        assert_approx_equal(model.vsw[i,0], build_results['vsw'][j], 
            significant = 6)
        assert_approx_equal(model.dng[i,0], build_results['dng'][j], 
            significant = 6)
        assert_approx_equal(model.vsg[i,0], build_results['vsg'][j], 
            significant = 6)
        assert_approx_equal(model.krw[i,0], build_results['krw'][j], 
            significant = 6)
        assert_approx_equal(model.krg[i,0], build_results['krg'][j], 
            significant = 6)
        assert_approx_equal(model.kx[i,0], build_results['kx'][j], 
            significant = 6)
        assert_approx_equal(model.ky[i,0], build_results['ky'][j], 
            significant = 6)
        assert_approx_equal(model.lambda_r[i,0], build_results['lambda_r'][j], 
            significant = 6)
        assert_approx_equal(model.cnstx[i,0], build_results['cnstx'][j], 
            significant = 6)
        assert_approx_equal(model.cnsty[i,0], build_results['cnsty'][j], 
            significant = 6)
        assert_approx_equal(model.dpth[i,0], build_results['dpth'][j], 
            significant = 6)
        assert_approx_equal(model.total_stress[i,0], 
            build_results['total_stress'][j], significant = 6)
        assert_approx_equal(model.eff_stress[i,0], 
            build_results['eff_stress'][j], significant = 6)
        assert_approx_equal(model.Dmethanex[i,0], 
            build_results['Dmethanex'][j], 
            significant = 6)
        assert_approx_equal(model.Dsaltx[i,0], build_results['Dsaltx'][j], 
            significant = 6)
        assert_approx_equal(model.w[i,0], build_results['w'][j], 
            significant = 6)
        j += 1


def check_ut_sim(model, col, ut_soln):
    """
    Check that the UT Model solution matches expectations after 60
    iterations.  We only check the variables displayed in the output table
    that is displayed during normal model running, and we only check the
    first and last grid point.

    """
    # Check the model solution
    idx = [0, col-1]
    j = 0
    for i in idx:
        assert_approx_equal(model.T[i,0], ut_soln['T'][j], 
            significant = 6)
        assert_approx_equal(model.pw[i,0], ut_soln['pw'][j], 
            significant = 6)
        assert_approx_equal(model.pcgw[i,0], ut_soln['pc'][j], 
            significant = 6)
        assert_approx_equal(model.fracture_index[i,0], ut_soln['frac'][j], 
            significant = 6)
        assert_approx_equal(model.w[i,0], ut_soln['ap'][j], 
            significant = 6)
        assert_approx_equal(model.sw[i,0], ut_soln['sw'][j], 
            significant = 6)
        assert_approx_equal(model.sg[i,0], ut_soln['sg'][j], 
            significant = 6)
        assert_approx_equal(model.so[i,0], ut_soln['so'][j], 
            significant = 6)
        assert_approx_equal(model.cl[i,0], ut_soln['cl'][j], 
            significant = 6)
        assert_approx_equal(model.cm[i,0], ut_soln['cm'][j], 
            significant = 6)
        assert_approx_equal(model.dno[i,0], ut_soln['dno'][j], 
            significant = 6)
        assert_approx_equal(model.dng[i,0], ut_soln['dng'][j], 
            significant = 6)
        assert_approx_equal(model.kx[i,0], ut_soln['kx_oil'][j], 
            significant = 6)
        assert_approx_equal(model.indc2[i,0], ut_soln['indc2'][j], 
            significant = 6)
        j += 1


# ===========================================================================
# Unit tests
# ===========================================================================

def test_ut_start():
    """
    Run the UT unsteady fracture model starting from a cold-state scenario
    that matches the Siahaan steady-state simulations from constant user
    data.

    """
    # Get the model input parameters
    ut_start, ut_sim_inputs = ut_model_constant_inputs()

    # Create the model
    model = ut_model.ModelGrid(
        ut_start['seafloor'],
        ut_start['col'],
        ut_start['dx_0'], 
        ut_start['dy_0'],
        ut_start['dz_0'], 
        ut_start['rock'],
        ut_start['rock_type'], 
        ut_start['fluids'], 
        ut_start['mass_frac'], 
        ut_start['fracture'], 
        ut_start['surf_T'], 
        ut_start['Tgrad'], 
        ut_start['T_res'],
        ut_start['S_bkg'], 
        ut_start['S_res'], 
        ut_start['profile'],
        ut_start['C_frac_0'],
        ut_start['Pcr_0']
    )
    
    # Get expected results for key aspects of the model instantiation
    build_results = ut_start_build_results()
    
    # Check that the model was initialized correctly
    check_ut_from_start(model, ut_start, build_results)
    
    # Make sure the output directory exists where we will output the 
    # UT model simulation file data
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)

    # Run the simulation
    model.simulate(
        ut_sim_inputs['qw'], 
        ut_sim_inputs['qg'], 
        ut_sim_inputs['qo'], 
        ut_sim_inputs['qt'], 
        wb = ut_sim_inputs['wb'],
        out_dir = ut_sim_inputs['out_dir'],
        base_name = 'ut_start',
        curr_t = ut_sim_inputs['curr_t'], 
        dt_ini = ut_sim_inputs['dt_ini'], 
        N_save = ut_sim_inputs['N_save'], 
        N_show = ut_sim_inputs['N_show'], 
        N = ut_sim_inputs['N'],
    )

    # Get the expected resutls
    ut_soln = ut_start_soln()
    
    # Check that the model results match expectations
    check_ut_sim(model, model.col, ut_soln)
    
def test_ut_file():
    """
    Test the UT unsteady fracture model starting form the hot-start file
    provided by Kehua You and included in the `../data` directory of 
    `pyfrac`.

    """
    # Get the input parameter values that correspond to this simulation case
    ut_hotstart, ut_hotstart_sim = ut_model_file_inputs()

    # Create the ModelGrid conforming to this solution
    model = ut_model.ModelGrid(
        ut_hotstart['seafloor'],
        ut_hotstart['col'],
        ut_hotstart['dx_0'], 
        ut_hotstart['dy_0'],
        ut_hotstart['dz_0'], 
        ut_hotstart['rock'],
        ut_hotstart['rock_type'], 
        ut_hotstart['fluids'], 
        ut_hotstart['mass_frac'], 
        ut_hotstart['fracture'], 
        ut_hotstart['surf_T'], 
        ut_hotstart['Tgrad'], 
        ut_hotstart['T_res'],
        ut_hotstart['S_bkg'], 
        ut_hotstart['S_res']
    )

    # Get the expected results for key aspects of the model instantiation
    build_results = ut_hotstart_build_results()

    # Check that the model was initialized correctly
    check_ut_from_start(model, ut_hotstart, build_results)

    # Make sure the output directory exists where we will output the 
    # UT model simulation file data
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)

    # Run the simulation
    model.re_simulate(
        ut_hotstart_sim['qw'], 
        ut_hotstart_sim['qg'], 
        ut_hotstart_sim['qo'], 
        ut_hotstart_sim['qt'], 
        ut_hotstart_sim['load_file'], 
        wb = ut_hotstart_sim['wb'],
        out_dir = ut_hotstart_sim['out_dir'],
        base_name = 'ut_file',
        curr_t = ut_hotstart_sim['curr_t'], 
        curr_timestep = ut_hotstart_sim['curr_timestep'], 
        dt_ini = ut_hotstart_sim['dt_ini'], 
        N_save = ut_hotstart_sim['N_save'],
        N_show = ut_hotstart_sim['N_show'], 
        N = ut_hotstart_sim['N'],
        use_variable_phi = ut_hotstart_sim['use_variable_phi'],
        fate_model = ut_hotstart_sim['fate_model'], 
        N_pre_qsink = ut_hotstart_sim['N_pre_qsink'], 
        N_qsink_phase = ut_hotstart_sim['N_qsink_phase']
    )

    # Get the expected resutls
    ut_soln = ut_hotstart_soln()

    # Check that the model results match expectations
    check_ut_sim(model, model.col, ut_soln)

def test_ut_profile():
    """
    Test the UT unsteady fracture model from a cold start and using rock 
    property data provided from an external file.  This test uses the rock 
    data in  `../data/rock_const_data.csv` provided in the data directory.
    The data in that file exactly match the inputs for the `test_ut_start`
    case; hence, we use those data to check whether the simulation runs
    successfully.
    
    """
    # Get the profile data from the file
    profile, fc, Pcr, S_bkg, ph_0 = test_ut_tools.get_input_data_from_file()
    
    # Get the model input parameters for the cold-start case
    ut_start, ut_sim_inputs = ut_model_constant_inputs()

    # Create the model...substituting the profile data for the constant data
    model = ut_model.ModelGrid(
        ut_start['seafloor'],
        ut_start['col'],
        ut_start['dx_0'], 
        ut_start['dy_0'],
        ut_start['dz_0'], 
        ut_start['rock'],
        ut_start['rock_type'], 
        ut_start['fluids'], 
        ut_start['mass_frac'], 
        ut_start['fracture'], 
        T_res=ut_start['T_res'],
        S_res=ut_start['S_res'], 
        profile=profile
    )
    
    # Get expected results for key aspects of the model instantiation
    build_results = ut_start_build_results()
    
    # Check that the model was initialized correctly
    check_ut_from_start(model, ut_start, build_results)
    
    # Make sure the output directory exists where we will output the 
    # UT model simulation file data
    if not os.path.exists(OUT_DIR):
        os.mkdir(OUT_DIR)

    # Run the simulation
    model.simulate(
        ut_sim_inputs['qw'], 
        ut_sim_inputs['qg'], 
        ut_sim_inputs['qo'], 
        ut_sim_inputs['qt'], 
        wb = ut_sim_inputs['wb'],
        out_dir = ut_sim_inputs['out_dir'],
        base_name = 'ut_rock_profile',
        curr_t = ut_sim_inputs['curr_t'], 
        dt_ini = ut_sim_inputs['dt_ini'], 
        N_save = ut_sim_inputs['N_save'], 
        N_show = ut_sim_inputs['N_show'], 
        N = ut_sim_inputs['N'],
    )

    # Get the expected resutls
    ut_soln = ut_start_soln()
    
    # Check that the model results match expectations
    check_ut_sim(model, model.col, ut_soln)

def test_ut_save_grid():
    """
    Test saving the `ModelGrid` and reloading the `ModelGrid` for each 
    simulattion type
    
    """
    # Get the model input parameters
    ut_start, ut_sim_inputs = ut_model_constant_inputs()

    # Create the model
    model = ut_model.ModelGrid(
        ut_start['seafloor'],
        ut_start['col'],
        ut_start['dx_0'], 
        ut_start['dy_0'],
        ut_start['dz_0'], 
        ut_start['rock'],
        ut_start['rock_type'], 
        ut_start['fluids'], 
        ut_start['mass_frac'], 
        ut_start['fracture'], 
        ut_start['surf_T'], 
        ut_start['Tgrad'], 
        ut_start['T_res'],
        ut_start['S_bkg'], 
        ut_start['S_res'], 
        ut_start['profile'],
        ut_start['C_frac_0'],
        ut_start['Pcr_0']
    )
    
    # Get expected results for key aspects of the model instantiation
    build_results = ut_start_build_results()
    
    # Check that the model was initialized correctly
    check_ut_from_start(model, ut_start, build_results)
    
    # Save the data to file
    grid_data = os.path.join(OUT_DIR, 'grid_from_const.yml')
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    grid_dict = model.save_grid(grid_data, oil_data_file, sol_data_file)
    
    # Load the model grid and re-check the results
    model_2 = ut_tools.grid_from_grid_file(grid_data)
    check_ut_from_start(model_2, ut_start, build_results)
    
    # Repeat the test using a profile to create some of the properties
    profile, fc, Pcr, S_bkg, ph_0 = test_ut_tools.get_input_data_from_file()
    
    # Get the model input parameters for the cold-start case
    ut_start, ut_sim_inputs = ut_model_constant_inputs()

    # Create the model...substituting the profile data for the constant data
    model = ut_model.ModelGrid(
        ut_start['seafloor'],
        ut_start['col'],
        ut_start['dx_0'], 
        ut_start['dy_0'],
        ut_start['dz_0'], 
        ut_start['rock'],
        ut_start['rock_type'], 
        ut_start['fluids'], 
        ut_start['mass_frac'], 
        ut_start['fracture'], 
        T_res=ut_start['T_res'],
        S_res=ut_start['S_res'], 
        profile=profile
    )
    
    # Get expected results for key aspects of the model instantiation
    build_results = ut_start_build_results()
    
    # Check that the model was initialized correctly
    check_ut_from_start(model, ut_start, build_results)
    
    # Save the data to file
    grid_data = os.path.join(OUT_DIR, 'grid_from_profile.yml')
    oil_data_file = os.path.join(DATA_DIR, 'chemical_properties.xlsx')
    sol_data_file = os.path.join(DATA_DIR, 'solubilities.xlsx')
    grid_dict = model.save_grid(grid_data, oil_data_file, sol_data_file)
    
    # Load the model grid and re-check the results
    model_2 = ut_tools.grid_from_grid_file(grid_data)
    check_ut_from_start(model_2, ut_start, build_results)
    
    

