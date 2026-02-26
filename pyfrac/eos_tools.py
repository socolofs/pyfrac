"""
eos_tools.py
------------

This module contains functions to handle the equations of state of fluids
transiting a subsurface fracture. These tools include methods to read
property and composition data saved from PVT Sim output, to convert these
data to `tamoc` discrete bubble model (DBM) objects, and to compute
properties of these fluids and the surrounding seawater, including density
and viscosity. This module should be the interface between the `pyfrac`
subsurface fracture model and the `tamoc` equations of state.

"""
# S. Socolofsky, Texas A&M University, March 2025, <socolofs@tamu.edu>

from tamoc import seawater, chemical_properties, dbm

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Tools to read PVT Sim output data and create a tamoc.dbm object
# ---------------------------------------------------------------------------

def get_tamoc_oil(oil_data, sol_data, del_13c=None, tamoc_components=None):
    """
    Create a `tamoc.dbm` object from PVT Sim output data
    
    Create a `tamoc.dbm` oil properties object from the `FluidMixture` class
    in the `dbm` module of `tamoc`. The oil object is created using
    composition and property data stored in two spreadsheets, saved as output
    from PVT Sim. The `oil_data` spreadsheet contains the composition,
    thermodynamic constants, and binary interaction coefficients. The
    `sol_data` spreadsheet contains solubility estimates to which Henry's law
    coefficients are fit. This function relies on several other functions in
    this module to read the data, estimate parameters, and create the
    `FluidMixture` object.
    
    This is the top-level function that creates the `FluidMixture` model
    object. This function relies on several other of the following functions
    to read the data, convert units, create the object, and match the
    measured solubility data, if available.
    
    Parameters
    ----------
    oil_data : str
        An absolute or relative file path and file name for the PVT Sim 
        output data containing the oil composition and property data
    sol_data : str
        An absolute or relative file path and file name for the PVT Sim 
        output data for the solubilities of each modeled component in 
        seawater
    del_13c : float, default=None
        The delta 13C value of the methane in the source fluid, per mill.  If 
        `None`, then do not include 13-C methane as a separate component.
    tamoc_components : dict, default=None
        A dictionary mapping PVT Sim chemical component names to `tamoc` 
        chemical names.  The default values is `None`, in which case, the
        function `define_chem_names()` is used to get the default mapping.
    
    Returns
    -------
    composition : list of str
        List of string names giving the components that comprise the 
        oil composition
    mass_frac : ndarray
        Array of mass fractions of each component in the oil
    oil : dbm.FluidMixture
        A `FluidMixture` object from the `dbm` module of `tamoc` containing
        the equations of state for the petroleum fluid
    data : dict
        A dictionary of chemical property data
    units : dict
        A dictionary of units associated with the chemical property data
    
    """
    # Point to the standard database of chemical properties in the ./data 
    # directory
    import os
    __location__ = os.path.realpath(os.path.join(os.getcwd(), 
                                    os.path.dirname(__file__), 'data'))
    
    # Create the full relative path to the default data in ChemData.csv
    chem_data = os.path.join(__location__,'UserData.csv')
    
    # Read in the user data from Jonas's database provided in this package
    user_data, user_units = chemical_properties.load_data(chem_data)
    
    # Get the mapping of names from PVT Sim to TAMOC
    if isinstance(tamoc_components, type(None)):
        tamoc_components = define_chem_names()
    
    # Load the oil from the data
    composition, mass_frac, oil, data, units = \
        read_pvtsim_data(
            oil_data,
            sol=sol_data,
            user_data=user_data,
            del_13c=del_13c,
            tamoc_names=tamoc_components
        )
    
    return (composition, mass_frac, oil, data, units)

def define_chem_names():
    """
    Create a dictionary that maps chemical names to `tamoc` conventions
    
    Create a dictionary of chemical component names used by PVT Sim that is
    mapped to the equivalent chemical property names used in the `tamoc`
    chemical properties database.  
    
    Returns
    -------
    tamoc_components : dict
        A dictionary with PVT Sim chemical component names as keywords and
        `tamoc` chemical property names as return values.    
    
    """
    # Rename the standard tamoc chemical names with PVT Sim names
    tamoc_components = {
        'N2' : 'nitrogen',
        'CO2' : 'carbon_dioxide',
        'C1' : 'methane',
        'C2' : 'ethane',
        'C3' : 'propane',
        'iC4' : 'i-butane',
        'nC4' : 'n-butane',
        'iC5' : 'i-C5',
        'nC5' : 'n-C5',
        'C6' : 'n-C6',
        'm-c-C5' : 'methylcyclopentane',
        'Benzene' : 'benzene',
        'c-C6' : 'cyclohexane',
        'm-c-C6' : 'methylcyclohexane',
        'Toluene' : 'toluene',
        'et-Benzene' : 'ethylbenzene',
        'm&p-Xylene' : 'p/m-xylenes',
        'o-Xylene' : 'o-xylene',
    }
    
    return tamoc_components

def read_pvtsim_data(stout, sol=None, user_data={}, del_13c=None, 
    tamoc_names={}):
    """
    Read in psuedo-component property data exported from PVT Sim
    
    Read in the standard output and optional solubility data for pure 
    substances and psuedo-components exported from PVT sim.  This function
    uses `pandas` to read the Excel files natively.  
    
    This function returns a `tamoc` `dbm` object with the component names
    matching those in the PVT Sim output data.
    
    Parameters
    ----------
    stout : str
        File name for the standard output property data
    sol : str
        File name for solubilities predicted by PVT Sim
    user_data : dict, default={}
        A dictionary of property data for pure compounds.  The default is an 
        empty dictionary, which will force this function to replace all 
        missing data with computed values
    del_13c : float, default=None
        The delta 13C value of the methane in the source fluid.  If `None`, 
        then do not include 13-C methane as a separate component.
    tamoc_names : dict
        A dictionary of chemical property names used by the `tamoc` default
        database or used in the `user_data` database.  This dictionary should 
        have key names matching those in `data` with the stored values 
        matching the names in `tamoc`.  An empty dictionary indicates that 
        none of the present psuedo-components either have name different from 
        those in `tamoc` or they are not present in `tamoc` databases.
        
    Returns
    -------
    composition : list
        A list of string names for each component in the composition matching
        those names used in PVT Sim.
    mass_frac : ndarray
        An array of mass fractions (--) for each component in the mixture
    dbm_obj : `dbm.FluidMixture`
        A `dbm.FluidMixture` object containing the equations of state for this
        fluid in a format used by `tamoc`.
    data : dict
        Dictionary of chemical properties data organized with the compound
        name as the primary key and a nested dictionary of chemical property
        data as the key value.  The chemical property data is stored using 
        names used in TAMOC when a given variable is part of the TAMOC Discrete
        Bubble Model (DBM).
    units : dict
        A dictionary of units corresponding to each property in the data
        dictionary.
    
    """
    # Get the PVT Sim data from the default Excel spreadsheets
    composition, mol_frac, data, units, delta = extract_pvtsim_data(stout)
    
    # If we have solubility data, also read that from PVT Sim
    data, units = extract_pvtsim_solubilities(composition, data, units, sol)   
    
    # Add the missing properties
    data, units = fill_missing_properties(data, units, user_data, tamoc_names)
    
    # Insert 13C methane if known
    if not isinstance(del_13c, type(None)):
        # Insert 13C methane into the composition
        composition, mol_frac, data, delta, ch4_name = add_13c_methane(
            composition, mol_frac, data, units, delta, del_13c, tamoc_names)
    else:
        ch4_name = None
    
    # Create the `dbm.FluidMixture` object
    dbm_obj = dbm.FluidMixture(composition, delta=delta, user_data=data)
    mass_frac = dbm_obj.mass_frac(mol_frac)
    
    # Match the solubilities if solubility data is available
    if not isinstance(sol, type(None)):
        if isinstance(del_13c, type(None)):
            # We did not insert 13C methane, just match the available data
            dbm_obj = match_kh_0(dbm_obj, mass_frac, data, ch4_name=ch4_name)
        
        else:
            # We did insert 13C methane, but the measurements are for CH4
            # total.  Send the right mass fraction data.
            mass_frac_sol = np.copy(mass_frac)
            mass_frac_sol[composition.index(ch4_name)] = \
                mass_frac[composition.index(ch4_name)] + mass_frac[-1]
            mass_frac_sol[-1] = 0.
            dbm_obj = match_kh_0(dbm_obj, mass_frac_sol, data,
                ch4_name=ch4_name)
            
    return (composition, mass_frac, dbm_obj, data, units)

def extract_pvtsim_data(stout):
    """
    Extract the chemical property data output from PVT Sim
    
    Create a data dictionary and corresponding dictionary of units that
    contains the data read from a PVT Sim Excel output file.
    
    Parameters
    ----------
    stout : str
        A string file name for the Excel spreadsheet in which the standard
        output data from PVT Sim are stored
        
    Returns
    -------
    composition : list
        A list of string names describing the pseudo-components used in the
        PVT Sim output data
    mol_frac : ndarray
        An array of mole fractions for each component in the composition
    data : dict
        Dictionary of chemical properties data organized with the compound
        name as the primary key and a nested dictionary of chemical property
        data as the key value.  The chemical property data is stored using 
        names used in TAMOC for each thermodynamic property.
    units : dict
        A dictionary of units corresponding to each property in the data
        dictionary.
    delta : ndarray
        A filled `numpy` array of binary interaction coefficients
    
    Notes
    -----
    This function uses the `convert_units` function in the `chemical_propertes` 
    module of `tamoc` to convert the units provided from the PVT Sim software
    to the standard SI units used in `tamoc`.  If new units are used that are
    not in this conversion file, their conversions will need to be added to 
    `tamoc`.  An error message should be reported when unknown units are 
    encountered.

    """
    # Each PVT Sim output has two sheets:  Sheet1 contains the pseudo-component
    # property data, and Sheet2 contains the binary interaction coefficients
    df = pd.read_excel(stout, sheet_name='Sheet1')
    
    # Write the column name of the data to extract from the PVT Sim output.
    # These need to match the names in the PVT Sim output spreadsheet exactly.
    pvtsim_names = ['Molecular Weight', 'Liquid Density kg/m³',
        'Critical Temperature K', 'Critical Pressure kPa', 'Acentric Factor', 
        'Normal Tb K', 'Weight Av. Molecular Weight', 'Critical Volume m³/mol',
        'Cpen m³/mol', 'CpenT m³/(mol K)', 'Href J/mol']
    
    # Give the units of each property listed above using unit names recognized
    # by TAMOC.  These should be the same as the units in the original PVT Sim
    # output; these will be converted to standard TAMOC units in the last 
    # step below.  These should match the units in the spreadsheet
    pvtsim_units = ['(g/mol)', '(kg/m3)', '(K)', '(kPa)', '(--)',
        '(K)', '(g/mol)', '(m3/mol)', '(m3/mol)', '(m3/(mol K))', '(J/mol)']
    
    # Give the TAMOC name (if there is one) for each of the properties included
    # in the `pvtsim_names` list
    tamoc_names = ['M', 'rho_p', 'Tc', 'Pc', 'omega', 'Tb', 'M_ave', 'Vc', 
        'C_pen', 'C_pen_T', 'dH']
    
    # Find the number of pseudo-components contained in this dataset
    m = len(df)
    
    # Create an empty dictionary to hold the property data
    data = {}
    
    # Create empty lists to contain the composition and mol fraction
    composition = []
    mol_frac = []
    
    # Loop through each pseudo-component (row) of the PVT Sim output
    for i in range(m):
        
        # Create an empty dictionary to hold the data for this component
        comp_data = {}

        # Loop through property (column) of the PVT Sim output that we want
        # to extract
        for j in range(len(pvtsim_names)):
            
            # Store this property data
            comp_data[tamoc_names[j]] = df[pvtsim_names[j]][i]
        
        # Store this dataset with the component name of the pseudo-component
        data[df['Component'][i]] = comp_data
        
        # Store the composition and mole fraction
        composition.append(df['Component'][i])
        mol_frac.append(df['Mol %'][i] / 100.)
    
    # Convert the data to standard TAMOC units
    data, units = chemical_properties.convert_units(data, tamoc_names,
        pvtsim_units)
    
    # Convert the mol_frac to a numpy array
    mol_frac = np.array(mol_frac)
    mol_frac = mol_frac / np.sum(mol_frac)  # Remove round-off error
    
    # Read in the binary interaction coefficients
    delta = extract_pvtsim_delta(stout)
        
    return (composition, mol_frac, data, units, delta)

def extract_pvtsim_delta(stout):
    """
    Get the binary interaction coefficients
    
    Extract a `numpy` array of the binary interaction coefficients from the
    Excel property data file exported from PVT Sim.  
    
    Parameters
    ----------
    stout : str
        The string file name of the output file containing the standard 
        output data from PVT Sim
    
    Returns
    -------
    delta : ndarray
        A filled `numpy` array of binary interaction coefficients
    
    Notes
    -----
    The PVT Sim software package saves the binary interaction coefficients with
    the psuedo-component name in the first column of the spreadsheet and in the
    first row. Pandas interprets the first row to be column headers so that the
    `DataFrame` has `m` rows and `m+1` columns of data, where `m` is the number
    of pseudo-components (i.e., the row of column headers is not included as
    data in the data frame, but rather is used to name each column of data in
    the data frame dictionary).
    
    Also, the data are stored in the spreadsheet with numbers in the lower,
    triangular matrix and empty cells in the upper, triangular part of the
    dataset. This function fills the matrix and then extracts the data (numbers
    only) to return as the binary interaction matrix.
    
    """
    # Each PVT Sim output has two sheets:  Sheet1 contains the pseudo-component
    # property data, and Sheet2 contains the binary interaction coefficients
    df = pd.read_excel(stout, sheet_name='Sheet2')
    
    # Find the number of components
    m = len(df)
    
    # Fill in blank cells
    for i in range(m):
        for j in range(m):
            if i == j:                
                # Diagonal values should be zero.  
                df.iloc[i,j+1] = 0.
                
            else:
                # Off-diagonal values should be transpose
                df.iloc[i,j+1] = df.iloc[j,i+1]
    
    # Export the binary interaction coefficients to numpy
    delta = df.iloc[:,1:].to_numpy()
    
    return delta

def extract_pvtsim_solubilities(composition, data, units, sol_fname):
    """
    Extract the predicted solubilities from PVT Sim
    
    Read the predicted solubilities from the PVT Sim solubility output, convert
    them to units used in `tamoc` (kg/m^3), and store the results in the
    properties database.
    
    Parameters
    ----------
    composition : list
        A list of string names describing the pseudo-components used in the
        PVT Sim output data
    data : dict
        Dictionary of chemical properties data organized with the compound
        name as the primary key and a nested dictionary of chemical property
        data as the key value.  The chemical property data is stored using 
        names used in TAMOC when a given variable is part of the TAMOC Discrete
        Bubble Model (DBM).
    units : dict
        A dictionary of units corresponding to each property in the data
        dictionary.
    sol_fname : str
        A string file name were the PVT Sim solubility output data are stored
    
    Returns
    -------
    data : dict
        The `data` dictionary with 'P_sol' (pressure, Pa, at which the 
        solubility data were calculated), 'T_sol' (temperature, K, at which the 
        solubility data were calculated), and 'solubility' (the solubility dat 
        read from the file and converted to kg/m^3) added to the dictionary.
    units : dict
        The `units` dictionary with the units for `P_sol`, `T_sol`, and 
        `solubility` added to the dictionary
    
    Notes
    -----
    The solubilities spreadsheet may have computed compositions at many
    different temperature and pressure combinations. This functions uses one
    flash calculation to compute an appropriate Henry's law coefficient. Only
    the first set of temperature and pressure data are used in this
    calculation. This function ignores all other data.
    
    """
    # Read the PT Conditions used in the flash calculation
    df_PT = pd.read_excel(sol_fname, sheet_name='Compositions', 
        usecols=[1, 2, 3], nrows=3)
    P = df_PT.iloc[1,1] * 1000.    # Pa
    T = df_PT.iloc[2,1]            # K
    
    # Figure out which phases are present in the flash calculation
    df = pd.read_excel(sol_fname, sheet_name='Compositions')
    phase_list = df.iloc[4,2:].to_list()
    n_phases = len(phase_list)
    
    # Read the mol % results at this PT condition for the aqueous phase
    if n_phases == 3:
        # Should contain Total, Vapor or Liquid, and Aqueous
        df_sol = pd.read_excel(sol_fname, sheet_name='Compositions', header=5,
            usecols=[1, 2, 3, 4], nrows=len(composition) + 2)
            
    elif n_phases == 4:
        # Should contain Total, Vapor, Liquid, Aqueous
        df_sol = pd.read_excel(sol_fname, sheet_name='Compositions', header=5,
            usecols=[1, 2, 3, 4, 5], nrows=len(composition) + 2)
    
    # Figure out which column might be zero
    zero_col = -1
    if 'Vapor' not in phase_list:
        zero_col = 1
    elif 'Liquid' not in phase_list:
        zero_col = 2

    # Put the data into a usable dictionary
    sol_data = {}
    for i in range(len(composition) + 2):

        # Create an array to store the total, vapor, liquid, aqueous data
        comp_data = np.zeros(4)

        # Extract the data
        k = 1
        for j in range(4):
            
            if j == zero_col:
                comp_data[j] = 0.0
            else:
                comp_data[j] = df_sol.iloc[i,k]
                k += 1
    
        # Add the data to the dictionary
        sol_data[df_sol.iloc[i,0]] = comp_data
    
    # Read the bulk properties
    if n_phases == 3:
        # Should contain Total, Vapor or Liquid, and Aqueous
        df_prop = pd.read_excel(sol_fname, sheet_name='Properties', 
            header=11, usecols=[1, 2, 3, 4], nrows=21)
        Vm = df_prop.iloc[2,3]
        
    elif n_phases == 4:
        # Should contain Total, Vapor, Liquid, Aqueous
        df_prop = pd.read_excel(sol_fname, sheet_name='Properties',
            header=11, usecols=[1, 2, 3, 4, 5], nrows=21)
        Vm = df_prop.iloc[2,4]  # molar volume in m^3/mol
    
    # Calculate the solubility of each compound in kg/m^3
    for comp in composition:
        data[comp]['solubility'] = 1. / Vm * sol_data[comp][-1] / 100. * \
            data[comp]['M']
        data[comp]['P_sol'] = P
        data[comp]['T_sol'] = T
    units['solubility'] = '(kg/m^3)'
    units['P_sol'] = '(Pa)'
    units['T_sol'] = '(K)'
    
    return data, units

def fill_missing_properties(data, units, user_data={}, tamoc_names={}):
    """
    Fill missing data needed by `tamoc`
    
    Some of the data used by the `tamoc` `dbm` module is not available in the
    PVT Sim output datasets.  Some of that data is no longer relevant (e.g.,
    `B` and `dE` used in the out-dated methods for diffusivity) or has been 
    replaced by data from PVT Sim (e.g., `Cpen` and `CpenT` are used instead
    of `Vb` and `nu_bar`).  However, to maintain compatibility with the current
    versions of `tamoc`, we still add these data to the properties dictionaries 
    before calling the `dbm` `Fluid` classes.
    
    This method adds the following properties to the properties data::
       . `Vb` - specific volume at the boiling point (m^3/kg)
       . `nu_bar` - specific volume at infinite dilution (m^3/kg)
       . `K_salt` -  the Setschenow salting out constant (m^3/mol)
       . `-dH_solR` - enthalpy of solution divided by the ideal gas constant (K)
       . `kh_0` - Henry's law constant at 298.15 K and atmospheric pressure
         (kg/(m^3 Pa))
       . `B` - parameter of the old diffusivity algorithm -- no longer used
       . `dE` - parameter of the old diffusivity algorithm -- no longer used
    
    Parameters
    ----------
    data : dict
        The present dictionary of property data for each pseudo-component
    units : dict
        A dictionary of corresponding units for each property
    user_data : dict, default={}
        A dictionary of property data for pure compounds.  The default is an 
        empty dictionary, which will force this function to replace all missing
        data with computed values
    tamoc_names : dict
        A dictionary of chemical property names used by the `tamoc` default
        database or used in the `user_data` database.  This dictionary should 
        have key names matching those in `data` with the stored values matching
        the names in `tamoc`.  An empty dictionary indicates that none of the
        present psuedo-components either have name different from those in 
        `tamoc` or they are not present in `tamoc` databases.
    
    Returns
    -------
    data : dict
        An updated dictionary of property data for each pseudo-component with 
        the required data added.
    units : dict
        An updated dictionary of units including the units for the new property
        data
    
    Notes
    -----
    This function does not try to match Henry's coefficients to the measured
    solubility data if it is available.  Instead, it only filled in Henry's 
    coefficients for known compounds.  All other Henry's coefficients are set
    to zero.
    
    """
    # Get the default property data supplied with `tamoc`
    default_db, default_units, bio_db, bio_units, pj_data, pj_units = \
        chemical_properties.tamoc_data()
    
    # List the properties that need to be added
    missing_vars = ['Vb', 'kh_0', '-dH_solR', 'nu_bar', 'K_salt', 'B',
        'dE']
    missing_units = ['(m^3/mol)', '(kg/(m^3 Pa))', '(K)', '(m^3/mol)', 
        '(m^3/mol)', '(mm^2/sec)', '(J/mol)']
    
    # Fill in missing property data needed by TAMOC
    for component in data:
        
        # Check for the `tamoc` name of this compound
        if component in tamoc_names:
            # Set `db_name` to the `tamoc` name for searching `tamoc` property
            # data
            db_name = tamoc_names[component]
            
        else:
            # Assume the component name itself is an appropriate name for 
            # searching `tamoc` property data
            db_name = component
        
        # Get the missing data from the most reliable source
        if db_name in user_data:
            # Use the data provided by the user
            for var in missing_vars:
                data[component][var] = user_data[db_name][var]
        
        elif db_name in default_db:
            # Use the database provided with `tamoc`
            for var in missing_vars:
                data[component][var] = default_db[db_name][var]

        else:
            # Estimate the properties from various algorithms...some should use
            # algorithms built into the `tamoc` `dbm` module; set a flag to 
            # invoke those methods.
            data[component]['Vb'] = -9999.
            data[component]['nu_bar'] = -9999.
            data[component]['K_salt'] = -9999.
            data[component]['B'] = -9999.
            data[component]['dE'] = -9999.
        
            # Estimate the enthalpy of solution
            data[component]['-dH_solR'] = est_neg_dH_solR(
                data[component]['M'],
                data[component]['Tc'], 
                data[component]['Pc'],
                data[component]['Tb'])
            
            # Estimate the Henry's constant
            data[component]['kh_0'] = 0.
    
    # Add these properties to the units database
    for i in range(len(missing_vars)):
        units[missing_vars[i]] = missing_units[i]

    return (data, units)

def est_neg_dH_solR(M, Tc, Pc, Tb):
    """
    Estimate the enthalpy of dissolution
    
    Use correlation methods to estimate -dh_sol / R.  This function follows an 
    equation in Gros et al. (2018).
    
    Parameters
    ----------
    M : float
        Molecular weight, kg/mol
    Tc : float
        Critical point temperature, K
    Pc : float
        Critical point pressure, Pa
    Tb : float
        Boiling point temperature, K
    
    Returns
    -------
    neg_dH_solR : float
        Negative of the enthalpy of solution divided by the ideal gas 
        constant, K
    
    """
    # Estimate nu_bar using method in the `tamoc` `dbm` module
    if Tb < 273.15 + 10.:
        # Assume this is a gas...use Lyckman formula
        nu_bar = (0.095 + 2.35 * (298.15 * Pc / (2.2973e9 * Tc))) * \
            8.314510 * Tc / Pc
    else:
        # Use empirical equation from Jonas Gros
        nu_bar = (1.148236984 * M*1000. + 6.789136822) / 100.**3
    
    # Use equation from Gros et al. (2018)
    neg_dH_solR = 2.637 * Tc + 22.48e6 * nu_bar
    
    return neg_dH_solR

def add_13c_methane(composition, mol_frac, data, units, delta, del_13c,
    tamoc_names):
    """ 
    Fractionate methane into isotopic components
    
    Separate the methane composition into 13C and 12C isotopic methane 
    following a given delta 13C measurement.
    
    Parameters
    ----------
    composition : list
        A list of string names for each component in the composition matching
        those names used in PVT Sim.
    data : dict
        Database of chemical property data
    units : dict
        Database of units corresponding to the properties in `data`
    delta : ndarray
        A filled `numpy` array of binary interaction coefficients
    mol_frac : ndarray
        An array of mole fractions for each component in the composition
    del_13c : float
        The delta 13-C measurement value in per-mill
    tamoc_names : dict
        A dictionary with PVT Sim chemical component names as keywords and
        `tamoc` chemical property names as return values.
    
    Returns
    -------
    
    """
    # Get the original number of components
    nc = len(composition)
    
    # Get the component name corresponding to methane
    for name in tamoc_names:
        if tamoc_names[name] == 'methane':
            ch4_name = name
        
    # Create a new component for 13C methane with identical properties to
    # the methane in the original composition
    ch4_13c_name = ch4_name + '_13c'
    data[ch4_13c_name] = data[ch4_name]
    composition.append(ch4_13c_name)
    
    # Get the amounts of 12C and 13C methane from the total methane
    ch4_12, ch4_13 = ch4_isotope_comp(del_13c, 
        mol_frac[composition.index(ch4_name)])
        
    # Insert the amounts into their correct points in the mol_frac
    mol_frac[composition.index(ch4_name)] = ch4_12
    mol_frac = np.hstack((mol_frac, ch4_13))
    
    # Insert 13C methane into the binary interaction coefficients
    delta = np.hstack((delta, np.atleast_2d(np.zeros((nc, 1)))))
    delta = np.vstack((delta, np.zeros(nc+1)))
    delta[nc,:] = delta[composition.index(ch4_name),:]
    delta[:,nc] = delta[:,composition.index(ch4_name)]
    
    return (composition, mol_frac, data, delta, ch4_name)
    
def match_kh_0(dbm_obj, mass_frac, data, ch4_name=None, alpha_d=0.99932):
    """
    Match the solubility predicted by PVT Sim
    
    If solubility data are available from PVT Sim, this function will find
    the Henry's coefficient that gives the same solubility as the measured
    values for the requested component.
    
    Parameters
    ----------
    dbm_obj : `dbm.FluidMixture`
        A `tamoc` discrete bubble model `FluidMixture` object that contains
        the model we want to fit to the measured data
    mass_frac : ndarray
        Array of mass fractions for each pseudo-component in the mixture.
    data : dict
        The present dictionary of property data for each pseudo-component.
        This dictionary must include a `solubitilty` key with the measured
        solubility as well as `P_sol` and `T_sol`, the pressure (Pa) and 
        temperature (K) that correspond to the solubility measurement.
    ch4_name : str, default=None
        String name corresponding to methane.  If `None`, then we have not
        added isotopic methane to the composition, and this can be ignored.
    alpha_d : float, default = 0.99932
        Fractionation factor for the ratio of the Henry's coefficients of 12C
        to 13C methane.  The default value of 0.99932 is from Leonte et al.
        (2018) for non-cryogenic methane.
    
    Returns
    -------
    dbm_obj : `dbm.FluidMixture`
        A `tamoc` discrete bubble model `FluidMixture` object that contains
        the model with the fitted Henry's coefficients
    
    """
    # Get the temperature and pressure where we know solubilities
    P = data[dbm_obj.composition[0]]['P_sol']
    T = data[dbm_obj.composition[0]]['T_sol']
    S = 34.5
    
    # Find the non-ideal fluid adjustment to the Henry's coefficient
    dH_solR = dbm_obj.neg_dH_solR
    nu_bar = dbm_obj.nu_bar
    Mol_wt = dbm_obj.M
    K_salt = dbm_obj.K_salt
    kh_0 = np.ones(len(dbm_obj.composition))
    
    # Make sure the mass_frac data are a mass fraction
    mass_frac = mass_frac / np.sum(mass_frac)
    
    # Perform an equilibrium calculation at this thermodynamic state
    m, xi, K = dbm_obj.equilibrium(mass_frac, T, P)
    
    # Get the fugacity of each component at the given thermodynamic
    # state.  Recall that the gas and liquid fugacities are equal at
    # equilibrium, but make sure we select a phase that has mass.
    if np.sum(m[0,:]) > 0.1:
        # Use the gas phase
        f = dbm_obj.fugacity(m[0,:], T, P)[0,:]
    else:
        # Use the liquid phase
        f = dbm_obj.fugacity(m[1,:], T, P)[1,:]
    
    # Get the real-fluid adjustment to the Henry's coefficient
    try:
        from tamoc import dbm_f
    except ImportError:
        from tamoc import dbm_p as dbm_f
    dk = dbm_f.kh_insitu(T, P, S, kh_0, dH_solR, nu_bar, Mol_wt, K_salt)
    
    # Get an array of solubility data
    Cs = np.zeros(f.shape)
    for i in range(len(f)):
        Cs[i] = data[dbm_obj.composition[i]]['solubility']
    
    # Compute the Henry's coefficient that will give the measured solubility
    kh_0 = Cs / (f * dk)
    
    # Store these Henry's coefficients in the dbm_obj
    dbm_obj.kh_0 = kh_0
    
    # Adjust the composition of isotopic methane if it is part of the mixture
    if not isinstance(ch4_name, type(None)):
        # We have isotopic methane in the mixture
        ch4_index = dbm_obj.composition.index(ch4_name)
        ch4_13c_index = dbm_obj.composition.index(ch4_name + '_13c')
        dbm_obj.kh_0[ch4_13c_index] = dbm_obj.kh_0[ch4_index] / alpha_d
        dbm_obj.M[ch4_13c_index] = dbm_obj.M[ch4_index] + 1.

    # Return the adjusted object
    return dbm_obj

        
# -----------------------------------------------------------------------------
# Functions to compute the seawater equation of state
# -----------------------------------------------------------------------------

def seawater_density(T, S, P):
    """
    Density of brine water
    
    Parameters
    ----------
    T : float
        Temperature (K)
    S : float
        Salinity (psu)
    P : float
        Pressure (Pa)
    
    Returns
    -------
    rho : float
        density of seawater (kg/m^3) using the `seawater` module of `tamoc`
        
    """
    # Use TAMOC to get the density of water 
    return seawater.density(T, S, P) 

def seawater_viscosity(T, S, P):
    """
    Viscosity of water
    
    Viscosity of brine water
    
    Parameters
    ----------
    T : float
        Temperature (K)
    S : float
        Salinity (psu)
    P : float
        Pressure (Pa)
    
    Returns
    -------
    mu : float
        Dynamic viscosity of water, Pa s
    
    """
    # Use TAMOC to get the viscosity of water 
    return seawater.mu(T, S, P) 

# -----------------------------------------------------------------------------
# Functions to compute the petroleum density and viscosity
# -----------------------------------------------------------------------------

def petroleum_density(m, oil, T, P, fp_type):
    """
    Density of gas
    
    Density of gas based on data in Table A.2 on P. 164 of Siahaan 
    (2002).  
    
    Parameters
    ----------
    m : float
        Masses of each chemical component of the oil mixture
    oil : dbm.FluidMixture
        A `dbm.FluidMixture` model of the oil equation of state
    T : float
        Temperature (K)
    P : float
        Pressure, Pa
    fp_type : int
        Defines the fluid type (0 = gas, 1 = liquid, 2 = mixed-phase) that is
        expected to be contained in the particle. This is needed because the
        Peng-Robinson equation of state returns values for both phases of a
        mixture. This variable allows the class to automatically return the
        values for the desired phase or mixture.
        
    Returns
    -------
    rho : float
        Density of gas, Pa s
    
    """
    # Compute the density from the equation of state
    rho_oil = oil.density(m, T, P)
    
    # Return the density of the desired phase
    return rho_oil[fp_type, 0]

def petroleum_viscosity(m, oil, T, P, fp_type):
    """
    Viscosity of gas
    
    Viscosity of gas based on data in Table A.2 on P. 164 of Siahaan 
    (2002).  
    
    Parameters
    ----------
    m : float
        Masses of each chemical component of the oil mixture
    oil : dbm.FluidMixture
        A `dbm.FluidMixture` model of the oil equation of state
    T : float
        Temperature (K)
    P : float
        Pressure, Pa
    fp_type : int
        Defines the fluid type (0 = gas, 1 = liquid, 2 = mixed-phase) that is
        expected to be contained in the particle. This is needed because the
        Peng-Robinson equation of state returns values for both phases of a
        mixture. This variable allows the class to automatically return the
        values for the desired phase or mixture.
    
    Returns
    -------
    mu : float
        Dynamic viscosity of gas, Pa s
    
    """
    # Compute the density from the equation of state
    mu_oil = oil.viscosity(m, T, P)
    
    # Return the computed viscosity
    return mu_oil[fp_type, 0]

# -----------------------------------------------------------------------------
# Tools to handle isotopic methane
# -----------------------------------------------------------------------------

def ch4_isotope_comp(del_13c, ch4_total, std_isotope_ratio=0.0112372):
    """
    Compute the 13C and 12C composition given a delta 13C value
    
    Convert an amoutn of total methane to the amounts of 13-C and 12-C methane
    based on a given delta-13C measurement.  The conversion equation is based 
    on an isotopic standard; here, the Pee Dee Belemnite isotope standard is 
    provided as a default value.
    
    Parameters
    ----------
    del_13c : float
        The delta 13-C measurement value in per-mill
    ch4_total : float
        The total amount of CH4 present.  The return value will have the same
        units as this input.  Units may be in moles or mass.
    std_isotope_ratio : float, default=0.0112372
        13C / 12C isotopic ratio of the standard used in determining `del_13c`.
        Here, the Pee Dee Belemnite isotopic standard is provided as default
        value.
    
    Returns
    -------
    ch4_12 : float
        The amount of 12C methane present in the total.  The units will match
        those of `ch4_total`, which should be in mass or moles.
    ch4_13 : float
        The amount of 13C methane present in the total.  The units will match
        those of `ch4_total`, which should be in mass or moles.
    
    Notes
    -----
    This function uses equations in Leonte et al. (2018, doi: 
    10.1029/2018GC007705)
    
    """
    # Compute the measured ratio of 13C to 12C
    meas_isotope_ratio = (del_13c / 1000. + 1) * std_isotope_ratio
    
    # Compute the amount of 12C present
    ch4_12 = ch4_total / (meas_isotope_ratio + 1.)
    
    # Compute the amount of 13C present
    ch4_13 = ch4_total - ch4_12
    
    # Return the results
    return (ch4_12, ch4_13)

def del_13c(ch4_12, ch4_13, std_isotope_ratio=0.0112372):
    """
    Compute the isotopic ratio in delta 13C notation
    
    Compute the delta 13C ratio value for a given 12C and 13C methane 
    composition.
    
    Parameters
    ----------
    ch4_12 : float
        The amount of 12C methane present in the total.  The units should be in
        mass or moles.
    ch4_13 : float
        The amount of 13C methane present in the total.  The units should be in
        mass or moles.
     std_isotope_ratio : float, default=0.0112372
         13C / 12C isotopic ratio of the standard used in determining `del_13c`.
         Here, the Pee Dee Belemnite isotopic standard is provided as default
         value.
    
    Returns
    -------
    delta_13c : float
        The delta 13-C ratio value in per-mill
        
    Notes
    -----
    This function uses equations in Leonte et al. (2018, doi: 
    10.1029/2018GC007705)
    
    """
    # Compute the delta notation
    delta_13c = (ch4_13 / ch4_12 / std_isotope_ratio - 1.) * 1000.
    
    return delta_13c