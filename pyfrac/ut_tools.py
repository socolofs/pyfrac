"""
ut_tools.py
-----------

This module contains functions to facilitate data input to a hydraulic
simulation of a subsea fracture using the `ut_model` module.  

"""
# S. Socolofsky, Texas A&M University, March 2025, <socolofs@tamu.edu>

from pyfrac import ut_model, siahaan_tools, eos_tools
from tamoc import ambient

import numpy as np

# Use SI units
G = 9.81

def grid_from_data(oil, res_mass_frac, seafloor, ngrids, delta_s, T_seabed, 
    w0=0.001, tau=4.16667, E=1.084e9, fc=0.005, Pcr=1.e6, beta=0.0203e6,
    rock_type=1, grad_T=0.033, T_res=None, S_res=0.035, S_bkg=0.035, 
    profile=None, delta_x=1., delta_y=1., wb=2.5e-4, perm_model=4):
    
    """
    Create a `ModelGrid` from parameter inputs and profile data
    
    Create an `ut_model.ModelGrid` object from scratch, providing all inputs
    needed to create the object.  Some rock properties may be provided from
    a profile of properties as a function of depth, but none of the required
    information is read from files stored from previous simualtions. 
     
    Parameters
    ----------
    oil : `dbm.FluidMixture`
        A `FluidMixture` object from the `dbm` module of `tamoc` that contains
        the thermodynamic properties of the petroleum fluid and the equations
        of state
    res_mass_frac : ndarray
        Mass fractions of each component of the oil mixture at reservoir
        conditions
    seafloor : float
        Depth (m) of the mudline
    ngrids : int
        Number of grid cells in the hydraulic model
    delta_s : float
        Grid size along the fracture trajectory (m)
    T_seabed : float
        Temperature of ambient water at the seabed (deg C)
    w0 : float, default=0.001
        Asperity at zero stress, m
    tau : float, default=4.16667
        The tortuosity (m/m) to use in the fate model.  If `None`, then the
        default value in the fate model `ModelParams` class will be used.
    E : float, default=1.084e9
        Young's modulus, Pa
    fc : float, default=0.005
        Fractional contact area of apserities, --
    Pcr : float, default=1.e6
        Critical tensile stress resulting in fracture, Pa
    beta : float, default=0.0203e6
        Gradient of the least principle axial stress, Pa/m
    rock_type : int, default=1
        Flag indicating the type of sediments (0 = sand, 1 = mud, 2 = 
        silt). Used to select default rock parameter values from the 
        `ut_model` `Lithology` class object
    grad_T : float, default=0.03
        Background geothermal temperature gradient (deg C / m)
    T_res : float, default=None
        Temperature of reservoir fluid (deg C).  If `None`, then it is 
        set to a value that will match the seabed temperature and the
        background geothermal gradient
    S_res : float, default=0.035
        Salinity at the reservoir, kg/kg
    S_bkg : float, default=0.035
        Salinity in the background ambient water surrounding the fracture, 
        kg/kg
    profile : ambient.Profile, default=None
        A `tamoc.ambient` `Profile` object of rock properties.  Generally, the
        profile may include information for ambient temperature and 
        salinity, hydrostatic pressure, Young's modulus, the minimum 
        principle shear stress, the critical fracture stress, and the
        C_frac parameter, equal to `1. / (E * fc)`, where `fc` is the 
        fractional contact area of the fracture asperities.  If no profile 
        is available, set this parameter to `None`.
    delta_x : float, default=1.
        Horizontal grid dimension along the fracture face normal to the
        centerline (m)
    delta_y : float, default=1.
        Grid dimension mutually orthogonal to s and x in the horizontal 
        plane normal to the fracture face (m)
    wb : float, default=2.5e-4
        Width of the fracture at the reservoir, m. This is used with the mass
        flux boundary condition to set the mass flow rate into the fracture.
        The mass flow rate at the reservoir will be qo * wb * dy.  The original
        model used a hard-wired value of 2.5e-4.  Here, the user can specify 
        another value.  If `wb` is set to `None`, then the model will take
        the value from a hot-start file or during the `simulate` method.
    perm_model : int, default=4
        A parameter used to select the desired relative permeability model.
        The choices are 1: original, simple model that depends only on water
        saturation, 2: Corey-type model with saturation-weightted relative
        permeability for the oil phase, 3: Measured curves by Oak (1990) using
        a best-fit curve to their data, or 4: Measured water and gas
        permeability by Oak (1990) and the oil permeability calculated using
        Stone's I Method with the relative permability between oil and water
        and between gas and oil found using the best-fit curve to their data
    
    Returns
    -------
    model : ModelGrid
        A `ModelGrid` object that contains the desired grid properties read
        from `grid_file` or `0` on oil data read error.
       
    """
    # Check whether the reservoir temperature was specified
    if isinstance(T_res, type(None)):
        # Get the depth at the reservoir
        z_res = seafloor + np.float64(ngrids - 1) * delta_s
        if not isinstance(profile, type(None)):
            # Get the temperature from the profile
            T_res = profile.get_values(z_res, 'temperature') - 273.15
        else:
            # Compute the temperature from the geothermal gradient
            T_res = T_seabed + grad_T * (z_res - seafloor)

    # Calculate the rock bulk density from beta
    bulk_density = beta / G 
    
    # Create the Lithology object
    rock = ut_model.Lithology(bulk_density)
    
    # Create the SeepFluids object
    fluids = ut_model.SeepFluids(oil)
    
    # Create the Fracture object
    fracture = ut_model.Fracture(w0, tau)
    
    # Compute the UT Model fracture strength parameter
    C_frac = 1. / (E * fc)
    
    # Create the UT ModelGrid object
    model_grid = ut_model.ModelGrid(seafloor, ngrids, delta_s, delta_y, 
        delta_x, rock, rock_type, fluids, res_mass_frac, fracture,
        T_seabed, grad_T, T_res, S_bkg, S_res, profile, C_frac,
        Pcr, wb, perm_model)
    
    # Return the ModelGrid object
    return model_grid

def grid_from_hotstart(hydr_fname, oil, res_mass_frac, seafloor, tau=4.16667,
    E=1.084e9, fc=0.005, Pcr=1.e6, beta=0.0203e6, rock_type=1, grad_T=None,
    profile=None, delta_x=1., delta_y=1.):
    """ 
    Create a `ModelGrid` file, extracting some data from a hot-start file
    
    Create an `ut_model.ModelGrid` object by providing some constant 
    input data that correspond to the case saved in the hot-start file and
    reading the remaining parameters from the file.
    
    Parameters
    ----------
    hydr_fname : str
        String file name and optional absolute of relative file path
        to the hydraulic model hot-start file.
    oil : `dbm.FluidMixture`
        A `FluidMixture` object from the `dbm` module of `tamoc` that contains
        the thermodynamic properties of the petroleum fluid and the equations
        of state
    res_mass_frac : ndarray
        Mass fractions of each component of the oil mixture at reservoir
        conditions
    seafloor : float
        Depth of the top of the rock layer, m
    tau : float, default=4.16667
        The tortuosity (m/m) to use in the fate model.  If `None`, then the
        default value in the fate model `ModelParams` class will be used.
    E : float, default=1.084e9
        Young's modulus, Pa
    fc : float, default=0.005
        Fractional contact area of apserities, --
    Pcr : float, default=1.e6
        Critical tensile stress resulting in fracture, Pa
    beta : float, default=0.0203e6
        Gradient of the least principle axial stress, Pa/m
    rock_type : int, default=1
        Flag indicating the type of sediments (0 = sand, 1 = mud, 2 = 
        silt). Used to select default rock parameter values from the 
        `ut_model` `Lithology` class object
    grad_T : float, default=None
        Background geothermal temperature gradient (deg C / m).  If `None`,
        then the geothermal temperature gradient is computed from the data
        in the hot-start file.
    profile : ambient.Profile, default=None
        A `tamoc.ambient` `Profile` object of rock properties.  Generally, the
        profile may include information for ambient temperature and 
        salinity, hydrostatic pressure, Young's modulus, the minimum 
        principle shear stress, the critical fracture stress, and the
        C_frac parameter, equal to `1. / (E * fc)`, where `fc` is the 
        fractional contact area of the fracture asperities.  If no profile 
        is available, set this parameter to `None`.
    delta_x : float, default=1.
        Horizontal grid dimension along the fracture face normal to the
        centerline (m)
    delta_y : float, default=1.
        Grid dimension mutually orthogonal to s and x in the horizontal 
        plane normal to the fracture face (m)
        
    """
    # Get the data from the log file to extract remaining inputs needed
    # for a hydraulic model simulation. 
    result = np.loadtxt(hydr_fname)
    m,n = result.shape
    ngrids = m
    delta_s = (result[1,0] - result[0,0]) * 1000.  # data in km
    T_seabed = result[0,1]
    T_res = result[-1,1]
    S_res = result[-1,9]
    S_bkg = np.mean(result[0:-1,9])
    w0 = result[0,5] / 1.e6                        # data in um
    
    # If the user did not specify a geothermal temperature gradient, 
    # estimate one from the output data...NOTE:  results depths in km!
    if isinstance(grad_T, type(None)):
        grad_T = (result[-2,1] - result[1,1]) / \
            ((result[-2,0] - result[1,0]) * 1000.)
    
    # Send these parameters for the `grid_from_data` function to get the
    # final `ModelGrid`
    model_grid = grid_from_data(oil, res_mass_frac, seafloor, ngrids, delta_s, 
        T_seabed, w0, tau, E, fc, Pcr, beta, rock_type, grad_T, T_res, S_res,
        S_bkg, profile, delta_x, delta_y)
    
    # Return the ModelGrid object
    return model_grid

def grid_from_grid_file(grid_file, oil=None, mass_frac=None):
    """
    Create a `ModelGrid` object from a saved grid file
    
    Create a `ModelGrid` object from data saved in `grid_file`.  This will 
    just create the model grid; the simulation data is saved separately. 
    Use this function in connection with the `ModelGrid.re_simulate` method
    to hot-start an old simulation.
    
    Parameters
    ----------
    grid_file : str
        The file name and optional relative or absolute file path to the 
        `yaml` file containing the definitions for the model grid. 
    oil : `dbm.FluidMixture`, default=None
        A `FluidMixture` object that contains the oil equations of state.
        The `grid_file` file contains the information needed to create an
        oil.  If `oil` is set to `None`, then that information is used to 
        create the oil object.  If a `FluidMixture` object is passed, then
        that parameter is used as the oil to create the `SeepFluids` object
    mass_frac : ndarray, default=None
        An array of mass fractions at the reservoir for the composition in 
        the `oil` object.  If `oil` is `None`, this parameter is not used;
        otherwise, this array is taken as the `mass_frac` list.
    
    Returns
    -------
    model : ModelGrid
        A `ModelGrid` object that contains the desired grid properties read
        from `grid_file` or `0` on oil data read error.
    
    Notes
    -----
    This function will try to create an `oil` object using the file names for
    the `oil_data_file` and `sol_data_file` defined in `grid_file`.  If these
    files cannot be found, the `oil` object could not be created, and this 
    function will fail with an error message.  
    
    """
    # Read in the grid data dictionary
    import yaml
    with open(grid_file, 'r') as infile:
        grid_data = yaml.safe_load(infile)
    
    # Create the rock object
    rock = ut_model.Lithology(
        bulk_density = grid_data['rock.bulk_density']
    )

    # Create the fracture object
    fracture = ut_model.Fracture(
        w0 = grid_data['fracture.w0'],
        tortuosity = grid_data['fracture.tortuosity']
    )

    # Create the oil object
    if isinstance(oil, type(None)):
        composition = grid_data['fluid.composition']
        del_13c = None
        for chem in composition:
            if '13' in chem:
                del_13c = chem
        
        try:
            comp, mf, oil, oil_data, oil_units = eos_tools.get_tamoc_oil(
                grid_data['oil_data_file'],
                grid_data['sol_data_file'],
                del_13c=del_13c,
                tamoc_components=None
            )
        except:
            # Could not read the `oil_data_file` or `sol_data_file`
            print('\nERROR:  Oil object could not be created from records')
            print('        in the grid_file.  Check the file name and path')
            print('        and try again.\n')
            return 0
        
    if isinstance(mass_frac, type(None)):
        mass_frac = np.array(grid_data['mass_frac'])

    # Create the fluids object
    fluids = ut_model.SeepFluids(oil)

    # Create a profile object if necessary
    if grid_data['profile']:
        # Create a profile
        nchems = grid_data['profile.nchems']
        zpr = np.array(grid_data['profile.z'])
        data = np.zeros((len(zpr), 4 + nchems))
        data[:,0] = zpr
        data[:,1] = np.array(grid_data['profile.temperature'])
        data[:,2] = np.array(grid_data['profile.salinity'])
        data[:,3] = np.array(grid_data['profile.hydrstat_pressure'])
        i = 4
        chem_names = grid_data['profile.chem_names']
        for chem in chem_names:
            data[:,i] = np.array(grid_data['profile.%s' % chem])
            i += 1
        from tamoc import ambient
        profile = ambient.Profile(
            data, 
            ztsp=grid_data['profile.ztsp_names'], 
            ztsp_units =grid_data['profile.ztsp_units'],
            chem_names=chem_names,
            chem_units=grid_data['profile.chem_units'], 
            stabilize_profile=False)
    
    else:
        profile = None

    # Create the ModelGrid object using the standard builder
    model = ut_model.ModelGrid(
        grid_data['seafloor'], 
        grid_data['col'], 
        grid_data['dx_0'], 
        grid_data['dy_0'], 
        grid_data['dz_0'], 
        rock,
        grid_data['rock_type'], 
        fluids, 
        mass_frac, 
        fracture, 
        surf_T=grid_data['surf_T'], 
        Tgrad=grid_data['Tgrad'], 
        T_res=grid_data['T_res'], 
        S_bkg=grid_data['S_bkg'], 
        S_res=grid_data['S_res'], 
        profile=profile, 
        C_frac_0=grid_data['C_frac_0'], 
        Pcr_0=grid_data['Pcr_0']
    )
    
    # Replace the porosity if necessary
    if 'phi' in grid_data:
        from pyfrac import utf
        model.phi_0[:,0] = np.array(grid_data['phi_0'])
        model.phi[:,0] = np.array(grid_data['phi'])
        # Calculate the transmissivities and relative permeabilities
        for i in range(model.col):
            for j in range(model.row):
                model.update_relative_perm(i, j)
                model.update_bulk_thermal_conductivity(i, j)
                utf.calc_trans(i, j, model)
    
    return model

def grid_from_geo_sequence(geo_sequence, ngrids, oil, mass_frac, 
    profile=None, Pcr_0=1.e6, phi=0.005, dy=1., dz=1., wb=2.5e-4, 
    perm_model=4):
    """
    Create a `ModelGrid` object from a `FractureRock` object
    
    Create an `ut_model.ModelGrid` from a `siahaan_model.FractureRock`
    object.
    
    """
    # Get the domain and grid geometry
    z_top = geo_sequence[0].z_top
    z_bot = geo_sequence[0].z_bot
    s_top = geo_sequence[0].s_min
    s_bot = geo_sequence[0].s_max
    dx = (z_bot - z_top) / np.float64(ngrids - 1)
    ds = (s_bot - s_top) / np.float64(ngrids - 1)
    
    # Assemble the input variables needed to initialize a ModelGrid
    seafloor = z_top
    col = ngrids
    dx_0 = dx
    dy_0 = dy
    dz_0 = dz
    rock = ut_model.Lithology(
        bulk_density=geo_sequence[0].beta / G
    )
    rock_type = 1
    rock.phi_mud = phi
    fluids = ut_model.SeepFluids(
        oil
    )
    mass_frac = mass_frac
    fracture = ut_model.Fracture(
        geo_sequence[0].w0,
        geo_sequence[0].tau,
    )
    T_res = geo_sequence[0].T_ambient(s_bot) - 273.15
    S_res = geo_sequence[0].S_ambient(s_bot) / 1000.
    
    if isinstance(profile, type(None)):
        # Extract other variables that need to be passed to ModelGrid to
        # initialize the UT model
        s = np.linspace(s_top, s_bot, num=ngrids)
        data = np.zeros((len(s), 7))
        for i in range(len(s)):
            # z, m
            data[i,0] = geo_sequence[0].depth(s[i]) 
    
            # Ta, K
            data[i,1] = geo_sequence[0].T_ambient(s[i])
        
            # Sa, kg/kg
            data[i,2] = geo_sequence[0].S_ambient(s[i]) / 1000.
        
            # Pa
            data[i,3] = geo_sequence[0].p_hydrostatic(s[i])
        
            # E, Pa
            data[i,4] = geo_sequence[0].elastic_modulus(s[i])
        
            # C_frac
            data[i,5] = 1. / (data[i,4] * geo_sequence[0].fc)
        
            # total_stress
            data[i,6] = geo_sequence[0].S_hmin(s[i])

        # Create a profile from these data
        profile = ambient.Profile(data, ['z', 'temperature', 'salinity',
            'hydrstat_pressure'], ztsp_units=['m', 'K', 'kg/kg', 
            'Pa'], chem_names=['E', 'C_frac', 'total_stress'],
            chem_units=['Pa', 'Pa^(-1)', 'Pa'], stabilize_profile=False)
    
    # Create the ModelGrid object
    model = ut_model.ModelGrid(
        seafloor, 
        col, 
        dx_0, 
        dy_0, 
        dz_0, 
        rock,
        rock_type, 
        fluids, 
        mass_frac, 
        fracture, 
        T_res=T_res, 
        S_res=S_res, 
        profile=profile, 
        Pcr_0=Pcr_0,
        wb=wb,
        perm_model=perm_model)
    
    # Return the ModelGrid
    return model

def get_fracture_profile(fname, fc=0.005, Pcr=1.e6, surf_T=4.5, Tgrad=0.0327, 
    S_bkg=0.035, ph_0=None):
    """
    Read fracture properties from a CSV file
    
    Read fracture properties, including position, Young's modulus, 
    Poisson's ratio, minimum principle rock stress, temperature, and 
    formation type (e.g., shale, salt) from a CSV data file and create
    a profile object that can interpolate the data.  This profile object
    will be used by the `ut_model.ModelGrid` to initialize spatially 
    variable rock properties using the values in the CSV file.
    
    Parameters
    ----------
    fname : str
        String file name and relative or absolute path to the CSV file to 
        read
    fc : float, default=0.005
        Fractional contact area of asperities, --.  The `ut_model` does not 
        use Young's modulus directly to compute the fracture aperture.  
        Instead, it uses C_frac = 1 / (E fc), where E is the Young's 
        modulus, and fc is the fractional contact area.
    Pcr : float, default=1.e6
        Critical fracture strength of the rock, Pa.  A fracture will not 
        open until the effective stress exceeds this value.
    surf_T : float, default=4.5
        Temperature at the top of the rock layer, deg C
    Tgrad : float, default=0.0327
        Background geothermal temperature gradient, deg C / m
    S_bkg : float, default=0.035        
        The background salinity, kg/kg.  If a column for "salinity" is 
        provided in the input file, then data from the file will be used
        instead
    ph_0 : float, default=None
        Hydrostatic pressure at the top of the fractured rock, Pa.  If set
        to `None`, then this is computed by integrating seawater density 
        at 10 deg C down to the top of the fracture rock layer.
    
    Returns
    -------
    profile : ambient.Profile
        An `ambient.Profile` object from the `tamoc` model that allows the
        rock properties to be interpolated at any depth.  The parameter names
        in the profile are:  temperature, salinity, hydrstat_pressure, E,   
        C_frac, total_sress, and Pcr.
    
    Notes
    -----
    Buoyancy is a very weak aspect of the forcing in the `ut_model`.  Although
    the CSV file contains information for the x-, and y-coordinates of the
    fracture path, we choose to ignore these and only use the depth.  The 
    Siahaan model uses the pathway; hence, that model can be used to test 
    this assumption.    
    
    """
    # Read the data using the tool in `siahaan_tools`
    data, var_names, var_units = siahaan_tools.read_fracture_props(fname)
    
    # Create lists to hold the units and model variable names
    ztsp_names = []
    ztsp_units = []
    chem_names = []
    chem_units = []
    
    # Follow a similar approach to the `siahaan_model.FractureRock` to 
    # create a profile object for these data
    profile_data = np.zeros((len(data['z']), 8))
    
    # Insert the depth as the interpolation key variable
    profile_data[:,0] = abs(data['z'])
    ztsp_units.append(var_units[var_names.index('z')])
    ztsp_names.append('z')
    
    z_top = profile_data[0,0]
    z_bot = profile_data[-1,0]
    
    # Insert temperature 
    if 'temperature' in var_names:
        profile_data[:,1] = data['temperature']
        ztsp_units.append(var_units[var_names.index('temperature')])
    else:
        profile_data[:,1] = surf_T + (profile_data[:,0] - z_top) * Tgrad
        ztsp_units.append('deg C')
    ztsp_names.append('temperature')

    # Insert salnity
    if 'salinity' in var_names:
        profile_data[:,2] = data['salinity']
        ztsp_units.append(var_units[var_names.index('saliniity')])
    else:
        profile_data[:,2] = S_bkg
        ztsp_units.append('kg/kg')
    ztsp_names.append('salinity')
    
    # Insert the pressure
    if not ('pressure' in var_names):
        # Compute the pressure
        if isinstance(ph_0, type(None)):
            # Estimate the pressure at the top of the rock layer
            p_atm = 101325.
            zp = np.linspace(0., z_top, num=250)
            p0 = p_atm
            T0 = 273.15 + 10.
            S0 = profile_data[0,2] * 1000.
            for i in range(1, len(zp)):
                p0 += eos_tools.seawater_density(T0, S0, p0) * G * \
                    (zp[i] - zp[i-1])

        # Check if the total stress is provided
        if 'shmin' in var_names:
            shmin_0 = data['shmin'][0]
            # Make sure the hydrostatic pressure is not below the total rock 
            # stress
            if shmin_0 < p0:
                p0 = shmin_0
    
        # Integrate the pressure through the rock matrix
        from scipy.interpolate import make_interp_spline
        ts = make_interp_spline(profile_data[:,0], profile_data[:,1:3], k=1)
        zp = np.arange(z_top, z_bot, 15)
        ph = np.zeros(zp.shape)
        ph[0] = p0
        for i in range(1, len(zp)):
            Ta, Sa = ts(zp[i])
            if ztsp_units[1] == 'Celcius' or ztsp_units[1] == 'deg C':
                Ta = Ta + 273.15
            ph[i] = ph[i-1] + eos_tools.seawater_density(Ta, Sa, 
                ph[i]) * G * (zp[i] - zp[i-1])
        ph_z = make_interp_spline(zp, ph, k=1)
        p_hydrstat = ph_z(profile_data[:,0])
        ztsp_units.append('Pa')
        
    else:
        # Use the pressure provided by the profile file
        p_hydrstat = data['pressure']
        ztsp_units.append(var_units[var_names.index('pressure')])
    
    profile_data[:,3] = p_hydrstat
    ztsp_names.append('hydrstat_pressure')
    
    # Insert the Modulus of elasticity
    k = 4
    if 'Youngs Modulus' in var_names:
        profile_data[:,k] = data['Youngs Modulus']
        chem_units.append(var_units[var_names.index('Youngs Modulus')])
        chem_names.append('E')
        k += 1
    
    if 'C_frac' in var_names:
        profile_data[:,k] = data['C_frac']
        chem_units.append(var_units[var_names.index('C_frac')])
        chem_names.append('C_frac')
        k += 1
    
    elif 'Youngs Modulus' in var_names:
        # Insert the computed C_frac parameter
        profile_data[:,k] = 1. / (profile_data[:,4] * fc)
        chem_units.append(var_units[var_names.index('Youngs Modulus')] + 
            '^(-1)')
        chem_names.append('C_frac')
        k += 1
    
    # Insert the total stress
    if 'shmin' in var_names:
        profile_data[:,k] = data['shmin']
        chem_units.append(var_units[var_names.index('shmin')])
        chem_names.append('total_stress')
        k += 1
        
    # Insert the critical fracture strength
    if 'Pcr' in var_names:
        profile_data[:,k] = data['Pcr']
        chem_units.append(var_units[var_names.index('Pcr')])
        k += 1
    else:
        profile_data[:,k] = Pcr
        chem_units.append('Pa')
        k += 1
    chem_names.append('Pcr')
    
    # Create an ambient.Profile object with these data
    profile = ambient.Profile(profile_data, ztsp_names, ztsp_units=ztsp_units,
        chem_names=chem_names, chem_units=chem_units, stabilize_profile=False)
    
    # Return the profile object
    return profile
    
    
    
    