"""
fate_tools.py
-------------

This module contains functions to facilitate data input to a fates
simulation of a subsea fracture.  

"""
# S. Socolofsky, Texas A&M University, March 2025, <socolofs@tamu.edu>

from tamoc import ambient

import numpy as np
import pandas as pd

def read_txt_file(fname):
    """
    Read the header and data of a text file
    
    Read a text file and return the header as a list of strings and the 
    data as a numpy array.
    
    Parameters 
    ----------
    fname : str
        String path to the data file that contains the output from the UT 
        fracture model
    
    Returns
    -------
    header : list
        A list of strings containing each line of the file header
    data : ndarray
        The numpy array of data contained in the file
    
    """
    # Load the header information
    header = []
    with open(fname) as txt_data:
        for line in txt_data:
            if line[0] == '#':
                header.append(line)
    
    # Load the dataset
    data = np.loadtxt(fname)
    
    return (header, data) 

def load_siahaan_fracture_data(fname):
    """
    Load the ambient fracture properties from the hydraulic model
    
    Load the simulation results and ambient conditions within a single fracture
    computed by the Siahaan steady-state fracture model.
    
    Parameters
    ----------
    fname : str
        String path to the data file that contains the output from the UT 
        fracture model
    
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
    
    """
    # Read the data
    header, hydr_data = read_txt_file(fname)
    
    # Get the desired data from the header and dataset
    profile, x0, s_grid, H, Hs, Ls, Lx = \
        get_hydr_fracture_data(header, hydr_data)
    
    # Return the data
    return (profile, x0, s_grid, H, Hs, Ls, Lx)

def get_hydr_fracture_data(header, hydr_model):
    """
    Create fates-model input from hydraulic model output
    
    Parse the header and footer of the Siahaan steady-state model to get the
    the output data in a format that can be used by the fates model.
    
    Parameters
    ----------
    header : str
        Header of the output file
    hydr_model : ndarray
        Array of output data saved by the `write_tamoc_input` method of the
        UT fracture model
    
    Returns
    -------
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains the vertical profile data
        (temperature, salinity, pressure, aperture, etc.) loaded from the UT 
        model output
    x0 : ndarray
        Array of initial horizontal coordinates for the fracture origin
        at the reservoir (m)
    s_grid : ndarray
        Array of positions along the fracture path from the seafloor to the
        reservoir that correspond with the numerical grid of the hydraulic
        model (m)
    H : float
        The water depth (m) at the seafloor
    Hs : float
        The thickness of the rock layer (m)
    Ls : float
        Length of the fracture pathway (m) through the rock layer
    Lx : float
        Width of the fracture normal to the pathline (m)
    
    """
    # Make sure the header is a list of strings
    if isinstance(header, str):
        header = header.strip().split('\n')
        
    # Parse the simulation parameters from the header block
    for line in header:
        if 'Seafloor' in line:
            data = line.strip().split(' ')
            # Get the water depth in m
            H = float(data[data.index('=') + 1])
            H_units = data[data.index('=') + 2]
            H, H_units = ambient.convert_units(H, H_units)
            H = float(H[0])
        
        if 'fracture length' in line:
            data = line.strip().split(' ')
            # Get the length of fracture in the simulation
            Lx = float(data[data.index('=') + 1])
            Lx_units = data[data.index('=') + 2]
            Lx, Lx_units = ambient.convert_units(Lx, Lx_units)
            Lx = float(Lx[0])
    
    # Read the profile variable names and units from the header block
    hydr_vars = []
    hydr_units = []
    for line in header:
        if 'Col' in line:
            v0 = line.index(':') + 2
            v1 = line.index('(') - 1
            var_name = line[v0:v1].strip().split(' ')
            hydr_vars.append('_'.join(var_name).lower())
            u0 = line.index('(') + 1
            u1 = line.index(')')
            hydr_units.append(line[u0:u1])

    # Get the length along the fracture network and set length to zero 
    # at the bottom of the rock layer
    if hydr_vars[0] == 'depth_below_seafloor':
        Ls = hydr_model[-1,0]
        Hs = hydr_model[-1,0]
        hydr_model[:,0] = Ls - hydr_model[:,0]
    elif hydr_vars[0] == 'depth':
        Ls = hydr_model[-1,0] - hydr_model[0,0]
        Hs = Ls
        hydr_model[:,0] -= H
        hydr_model[:,0] = Ls - hydr_model[:,0]
    elif hydr_vars[0] =='position_along_fracture':
        Ls = hydr_model[-1,0]
        Hs = hydr_model[-1,hydr_vars.index('z')] - \
            hydr_model[0,hydr_vars.index('z')]
        hydr_model[:,0] = Ls - hydr_model[:,0]
    
    # Get the numerical grid in coordinate of length along the fracture
    # from the surface to the reservoir
    s_grid = hydr_model[:,0]
    hydr_vars[0] = 's'
    
    # Create the ambient Profile object using this data
    profile = ambient.Profile(hydr_model, 
        ztsp=['s', 'temperature', 'salinity', 'pore_water_pressure'], 
        ztsp_units=hydr_units[0:4], chem_names=hydr_vars[4:], 
        chem_units=hydr_units[4:], err=0., stabilize_profile=False)
    
    # Get the fracture initial position 
    x0 = profile.get_values(0., ['x', 'y'])
    
    # Return the profile data and model settings
    return (profile, x0, s_grid, H, Hs, Ls, Lx)

def load_UT3_fracture_data(header, ut_model):
    """
    Load the ambient fracture properties from the hydraulic model
    
    Load the simulation results and ambient conditions within a single fracture
    computed by the Siahaan steady-state fracture model.
    
    Parameters
    ----------
    fname : str
        String path to the data file that contains the output from the UT 
        fracture model
    
    Returns
    -------
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains the profile data along the
        fracture pathway (temperature, salinity, pressure, aperture, etc.)
        loaded from the Siahaan model output
    H : float
        The water depth (m) at the seafloor
    Ls : float
        Length of the fracture pathway (m) through the rock layer
    Lx : float
        Width of the fracture normal to the pathline (m)
    
    """
    # Read the data
    header, ut_data = read_txt_file(fname)
    
    # Get the desired data from the header and dataset
    profile, H, Ls, Lx = get_UT3_fracture_data(header, ut_model)
    
    # Return the data
    return (profile, H, Ls, Lx)

