"""
siahaan_tools.py
----------------

This module contains functions to facilitate data input to a hydraulic
simulation of a subsea fracture.  

"""
# S. Socolofsky, Texas A&M University, March 2025, <socolofs@tamu.edu>

from pyfrac import siahaan_model

import numpy as np
import pandas as pd

# Use SI units
G = 9.81


def read_fracture_props(fname):
    """
    Read fracture properties from a CSV file
    
    Read fracture properties, including position, Young's modulus, Poisson's
    ratio, minimum principle rock stress, temperature, and formation type
    (e.g., shale, salt) from a CSV data file.
    
    Parameters
    ----------
    fname : str
        String file name and relative or absolute path to the CSV file to 
        read
    
    Returns
    -------
    data : dict
        A dictionary of data with each key name being an entries from the
        `var_names` list and the stored value being either a numpy array 
        of numbers or a list of string values.
    var_names : list
        A list of variable names for the column in the data array
    var_units : list
        A list of units corresponding to the variables in `var_names`
    
    """
    # Create variables to hold the parameter names and units, and data
    var_names = []
    var_units = []
    
    # Open the file and read line-by-line
    with open(fname, 'r') as infile:
        
        # Read the header
        header = infile.readline().strip().split(',')
        
        # Extract the variables names and units for each column of data
        for col_name in header:
            var = col_name.strip('""').split()
            
            if '(' in col_name:
                # This variable has units
                var_names.append(' '.join(var[0:-1]))
                var_units.append(var[-1][1:-1])
            else:
                # This variable is unitless
                var_names.append(' '.join(var[:]))
                var_units.append('--')

        # Create a dictionary to hold these data as lists
        data = {}
        for var in var_names:
            data[var] = []
        
        # Read the rest of the data
        for line in infile:
            
            # Get the raw data as strings
            entries = line.strip().split(',')

            # Convert strings to numbers as needed and add to the data 
            for i in range(len(entries)):
                if var_names[i] != 'formation':
                    data[var_names[i]].append(float(entries[i]))
                else:
                    data[var_names[i]].append(entries[i])
    
    # Convert lists of numbers to numpy arrays
    for var in data:
        if isinstance(data[var][0], float):
            data[var] = np.array(data[var])
    
    return data, var_names, var_units
         
def get_rock_fracture(z_top, z_bot, w0, data, var_names, var_units, ph_0=None, 
    fc=4.65e-5, phi=1., tau=4.16667, Swirr=0.1, Spirr=0., gamma=0.035, 
    theta=np.pi):
    """
    Create a `FractureRock` object 
    
    Create a `FractureRock` object for a steady-state hydraulic model 
    simulation using optional data for various rock properties.
    
    Paramters
    ---------
    z_top : float
        Depth at the top of this rock layer, m
    z_bot : float
        Depth at the bottom of this rock layer, m
    w0 : float
        Fracture asperity length under zero axial stress, m
    data : dict
        A dictionary of fracture and rock properties
    var_names : list
        A list of string key names to the `data` dictionary.  
    var_units : list
        A list of string unit names corresponding to the variables in 
        `var_names`
    ph_0 : float, default=None
        Hydrostatic pressure in the pore water at the top of this rock
        layer, Pa.  If `None`, then the pressure is computed using
        P = Pa + rho_w * g * z_top with Pa = atmospheric pressure and rho_w
        taken as 1045 kg/m^3.
    fc : float, default=4.65e-5
        Fractional contact area of the asperities, --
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
    
    Returns
    -------
    rock : FractureRock
        A `FractureRock` object from the `siahaan_model` module that 
        organizes all of the fracture properties in a way that is accessible
        to the fracture hydraulic model.
    
    """
    # Get the depth data and make sure they are positive down
    z = abs(data['z'])
    
    # Make sure 'x' and 'y' are in the dataset
    if 'x' not in data:
        data['x'] = np.zeros(z.shape)
    if 'y' not in data:
        data['y'] = np.zeros(z.shape)
    
    # Create a list to hold the profile data
    profile_data = []
    
    # Include depth (z) as the first variable in the dataset
    profile_names = ['z']
    
    # The horizontal coordinates to the list of names to extract
    profile_names.append('x')
    profile_names.append('y')
            
    # Add temperature if available
    if 'temperature' in var_names:
        profile_names.append('temperature')
        Tz_f = 'temperature'
    else:
        Tz_f = None
        
    # Add least principle stress if available
    if 'shmin' in var_names:
        profile_names.append('shmin')
        Shmin_f = 'shmin'
    else: 
        Shmin_f = None
    
    # Add Young's modulus if available
    if 'Youngs Modulus' in var_names:
        profile_names.append('Youngs Modulus')
        E_f = 'Youngs Modulus'
    else:
        E_f = None
    
    # Create a function to create one row of data with these variables
    def data_row(z, data, profile_names, i):
        """
        Create a row of data from the ith row of the data dictionary 
        using the names in profile_names
        
        """
        row = [z[i]]
        for name in profile_names[1:]:
            row.append(data[name][i])
        return row

    # Insert the data at the top of the profile
    profile_data.append(data_row(z, data, profile_names, 0))
    
    # Loop through the dataset, and make sure z is strictly increasing
    z0 = z[0]
    for i in range(1, len(z)):
        
        # Only include data between the desired depth limits
        if z[i] >= z_top and z[i] <= z_bot:
        
            # Only include these data if they are below the previous point
            if z[i] > z0:
                profile_data.append(data_row(z, data, profile_names, i))
                z0 = z[i]

    # Make sure there is a point at z_top and z_bot
    if profile_data[0][0] > z_top:
        # Extend the closest point to the desired depth limit
        profile_data[0][0] = z_top
        
    if profile_data[-1][0] < z_bot:
        # Extend the closest point to the desired depth limit
        profile_data[-1][0] = z_bot
        
    # Convert the profile data to a numpy array
    profile_data = np.array(profile_data)
        
    # Compute the distance along the fracture and slope at each node
    z = profile_data[:,0]
    x = profile_data[:,1]
    y = profile_data[:,2]
    s = np.zeros(x.shape)
    m = np.ones(x.shape) * np.inf
    for i in range(1,len(s)):
        # Distance along a fracture
        s[i] = s[i-1] + np.sqrt((x[i] - x[i-1])**2 + (y[i] - y[i-1])**2 +
            (z[i] - z[i-1])**2)
    for i in range(len(m)-1):
        # Slope along fracture leg below node i
        L = np.sqrt((x[i+1] - x[i])**2 + (y[i+1] - y[i])**2)
        if L > 0.:
            m[i] = (z[i+1] - z[i]) / L
        else:
            m[i] = np.inf
    
    # Add distance along the fracture path to the profile
    profile_data = np.hstack((profile_data, np.atleast_2d(s).transpose()))
    profile_names.append('s')
    s_f = 's'
    profile_data = np.hstack((profile_data, np.atleast_2d(m).transpose()))
    profile_names.append('m')
    m_f = 'm'
    
    # Create the FractureRock object
    rock = siahaan_model.FractureRock(z_top, z_bot, w0, profile_data, 
        profile_names, s_f=s_f, m_f=m_f, Shmin_f=Shmin_f, E=E_f, fc=fc, 
        Tz_f=Tz_f, ph_0=ph_0, phi=phi, tau=tau, Swirr=Swirr, 
        Spirr=Spirr,gamma=gamma, theta=theta)
    
    return rock

def geo_sequence_from_grid(grid, fc=0.005, fp_type=1):
    """
    Create a `FractureRock` sequence from a `ut_model.ModelGrid`
    
    Create the `FractureRock` object from a `ut_model` `ModelGrid` object
    and return the `geo_sequence` list used by the Steady-State Siahaan
    model.
    
    Parameters
    ----------
    grid : `ut_model.ModelGrid`
        A `ModelGrid` object from the `ut_model` that contains all of the
        relevant rock properties.
    fc : float
        Fractional contact area of asperities in the fracture. The UT model
        computes fracture aperture using `C_frac` and the Siahaan model
        computes fracture apertur using `E`. These are related by C_frac = 1.
        / (E * fc). A value for `fc` should be provided to convert a UT model
        `ModelGrid` to a `FractureRock` object. Technically, the value of `fc`
        will not matter as this function will ensure the conversion is correct
        and the apertures match under equivalent applied stresses.
    fp_type : float
        The UT fracture model is three-phase (oil, gas, and water), but the
        steady-state model only tracks two phases, water and oil or gas.
        `fp_type` sets the petroleum phase used in the steady-state model:  
        0 = gas, 1 = liquid (oil).
    
    Returns
    -------
    geo_sequence : list
        A list containing one `FractureRock` object that matches the rock
        properties in the `grid` object.
        
    """
    # Extract the constant parameter values that will be used to 
    # initialize the FractureRock object
    z_top = grid.seafloor
    w0 = grid.fracture.w0
    s_f = None      # All UT model fractures are vertical
    m_f = None      # All UT model fractures are vertical
    beta = grid.rock.bulk_density * G             # N/m
    sigma_0 = grid.total_stress[0,0]              # Pa
    Shmin_f = 'shmin'                             # --
    C_frac = 'C_frac'                             # --
    fc = fc                                       # --
    E = None                                      # --
    T0 = grid.T[0,0] + 273.15                     # K
    Tz_f = 'temperature'                          # --
    S_bkg = 'salinity'                            # --
    ph_0 = grid.pw[0,0]                           # Pa
    phi = 1.    # The Siahaan model always has phi = 1,  --
    tau = grid.fracture.tortuosity                # --
    Swirr = grid.fluids.swr                       # --
    if fp_type == 0:
        # FractureRock object should track gas
        Spirr = grid.fluids.sgr                   # --
        gamma = grid.fluids.surface_tension_gw    # N/m
    else:
        # FractureRock object should track oil
        Spirr = grid.fluids.sor                   # --
        gamma = grid.fluids.surface_tension_ow    # N/m
    theta = np.pi   # UT model uses -cos(theta) = 1.
    
    # Compute additional contant input parameters to the `FractureRock`
    # initializer
    z_bot = z_top + grid.dx_0 * np.float64(grid.col - 1)
    Tgrad = (grid.T[-1,0] - grid.T[0,0]) / (z_bot - z_top)
    
    # Even though the grid object may not have been created using a profile
    # of rock properties, we cannot know either way; hence, create a profile
    # of relevant properties from the grid parameter values.
    data = np.zeros((grid.col, 5))
    profile_names = []
    data[:,0] = grid.dpth[:,0]                    # m
    profile_names.append('z')
    data[:,1] = grid.T[:,0] + 273.15              # K
    profile_names.append('temperature')
    data[:,2] = grid.cl[:,0] * 1000.              # psu
    profile_names.append('salinity')
    data[:,3] = grid.total_stress[:,0]           # Pa
    profile_names.append('shmin')
    data[:,4] = grid.C_frac[:,0]                # 1/Pa
    profile_names.append('C_frac')
    
    # Create the FractureRock object with these data
    rock = siahaan_model.FractureRock(
        z_top,
        z_bot,
        w0, 
        profile_data = data, 
        profile_names = profile_names,
        s_f = s_f, 
        m_f = m_f, 
        beta = beta, 
        sigma_0 = sigma_0, 
        Shmin_f = Shmin_f, 
        E = E, 
        C_frac = C_frac, 
        fc = fc,
        T0 = T0, 
        Tgrad = Tgrad, 
        Tz_f = Tz_f,         
        S_bkg = S_bkg, 
        ph_0 = ph_0, 
        phi = phi, 
        tau = tau, 
        Swirr = Swirr, 
        Spirr = Spirr, 
        gamma = gamma, 
        theta = theta
    )
    
    # Return the geo_sequence list
    return [rock]
    
