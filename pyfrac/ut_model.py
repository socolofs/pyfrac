"""
ut_model.py
-----------

This module contains objects and methods to initialize, control, execute,
and post-process simulations using the University of Texas fracture model
for subsurface natural seeps.  This code is translated to Python from an
original set of Matlab codes.

"""
# Translated from codes developed by Kehua You, University of Texas at
# Austin, <khyouml@gmail.com>, May 2023, by S. Socolofsky.

from pyfrac import utf, eos_tools

import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import pandas as pd

# Define some global variables
G = 9.81  # Acceleration of gravity (m/s^2)
MH2O = 5.75 * 0.018 / (0.016 + 5.75 * 0.018)  # Molecular weight fraction of
# water in hydrate (--)
MCH4 = 0.016 / (0.016 + 5.75 * 0.018)  # Molecular weight fraction of
# methane in hydrate (--)
MSALT = 0.05844  # molecular weight of salt (kg/mol)


class Lithology(object):
    """
    Describe the general rock properties

    Parameters
    ----------
    bulk_density : float, default=2071.43
        The bulk density of the rock matrix, kg/m^3

    Attributes
    ----------
    phi_sand : float
        Initial porosity of sand
    phi_silt : float
        Initial porosity of silt
    phi_mud : float
        Initial porosity of mud
    perm_sand : float
        Intrinsic permeability of sand
    perm_silt : float
        Intrinsic permeability of silt
    perm_mud : float
        Intrinsic permeability of mud
    pore_sand : float
        Largest pore size of sand
    pore_silt : float
        Largest pore size of silt
    pore_mud : float
        Largest pore size of mud


    """

    def __init__(self, bulk_density = 2071.43):
        super(Lithology, self).__init__()

        # Get the default lithology parameter values
        self._default_values()

        # Record the input parameters
        self.bulk_density = bulk_density

    def _default_values(self):
        """
        Set default values for the lithology properties,
        THe following values are measured on GC955 sediments

        """
        # Porosity
        self.phi_sand = 0.4
        self.phi_silt = 0.4
        self.phi_mud = 0.0005

        # Permeability
        self.perm_sand = 1.e-15
        self.perm_silt = 1.e-15
        self.perm_mud = 1.e-21

        # Largest pore size
        self.pore_sand = 14.1e-6
        self.pore_silt = 10.e-6
        self.pore_mud = 1.475e-6

        # Capillary pressure
        self.P1_sand = np.array([1.215, 0.9628, 8.865e-8, 21.14])
        self.P1_mud = np.array([12.33, 2.422, -11.29, -44.32])
        self.P2_mud = np.array([0.0008492, 13.53, 12.9, 1.775])
        self.P1_silt = np.array([14.11, 1.679, -13.22, -34.14])
        self.P2_silt = np.array([14.94, 1.452, 0.01166, 10.67])

        # Thermal constants...heat capacities (kJ/(kg K))
        self.Cp_s = 1.381e3

        # ... and thermal conductivities (kW/(m K))
        self.lambda_s = 1.6

        # Density of sediment
        self.dns = 2650.

class Fracture(object):
    """
    Describe the general properties of fracture
    """
    
    def __init__(self, w0=0.001, tortuosity=4.166666666666667):
        
        super(Fracture, self).__init__()

        # Get the default values
        self._default_values()

        # Record the input parameters
        self.w0 = w0
        self.tortuosity = tortuosity

    def _default_values(self):
        # fracture spacing; not used because we simulate single fracture
        self.S_frac = 2000.e-6  
        
    def calc_fracture_opening(self, stress, C_frac):
        """
        stress: stress born by the fracture in Pa
        
        """
        return self.w0 * np.exp(-C_frac * stress)
    
    def calc_fracture_permeability(self, stress, C_frac, para):
        """
        stress: stress born by the fracture in Pa
        para: other paramters to correct the permeability, such as porosity
        
        """
        frac_opening = self.calc_fracture_opening(stress, C_frac)

        frac_perm = frac_opening ** 2. /  12. / self.tortuosity * para
        return frac_perm
    

class SeepFluids(object):
    """
    Describe the general properties of water, gas, and oil

    Parameters 
    ----------
    composition : list
        A list of string names corresponding to each component in the 
        petroleum fluid model.
    fluid : dbm.FluidMixture
        A discrete bubble model (`dbm`) `FluidMixture` object from `tamoc`
        that provides the equations of state of the petroleum fluid.

    """

    def __init__(self, fluid):
        super(SeepFluids, self).__init__()

        # Store the input parameters
        self.fluid = fluid
        
        # Extract the composition of the oil model
        self.composition = fluid.composition

        # Initialize the partition coefficients to be unknown
        self.K = None
        
        # Get the default fluid parameter values
        self._default_values()

    def _default_values(self):
        """
        Set default values for the fluid properties

        """
        # Model for intrinsic permeability of water and gas
        self.sgr = 0.  # 0.02
        self.swr = 0.1
        self.sor = 0
        self.wn = 4
        self.gn = 2
        self.on = 2
        # Brook-Corey model parameter, when perm_lambda = 2, it is Corey's 
        # model 
        self.perm_lambda = 2. 
        # Tokyo's model is used to simulate how the hydrate change the sediment
        # intrinsic perm, when n=2, it is grain-coating model
        self.hydrate_perm_n = 2.
        
        # Surface tension
        self.surface_tension_gw = 0.072
        self.surface_tension_ow = 0.035

        # Data for viscosity of seawater
        pw = np.array([14.7, 270, 520, 1015, 2015, 2515, 3015, 4015, 5015, 
            9015]) * 6895.
        visw = np.ones(10) * 1.31e-3
        self.visw_f = interp1d(pw, visw, bounds_error=False, 
            fill_value=(visw[0], visw[-1]))

        # Data for viscosity of gas
        self.npvtg = 10.
        self.tpg = np.array([14.7, 270, 520, 1015, 2015, 2515, 3015, 4015, 
            5015, 9015]) * 6895.
        self.tvisg = np.ones(10) * 0.02e-3

        # Seawater salinity
        self.s_0 = 0.035

        # Oil density at 180 def F
        P_data = np.array([3051, 3200, 3600, 4000, 4500, 5000, 6000, 7000, 
            8000, 9000, 10000]) * 0.00689476  # (MPa)
        dno = np.array([848, 849, 852, 854, 857, 860, 866, 870, 875, 879, 
            882])  # kg/m^3
        self.dno_f = interp1d(P_data, dno, bounds_error=False, 
            fill_value=(dno[0], dno[-1]))

        # Oil viscosity at 180 deg F
        P_data = np.array([3051, 3200, 3600, 4000, 4500, 5000, 6000, 7000, 
            8000, 9000, 10000]) * 0.00689476  # (MPa)
        vso = np.array([3.04, 3.07, 3.16, 3.25, 3.37, 3.49, 3.76, 4.05, 4.36, 
            4.70, 5.06]) * 1.e-3  # (Pa s)
        self.vso_f = interp1d(P_data, vso, bounds_error=False, 
            fill_value=(vso[0], vso[-1]))

        # Molecular diffusivities (m^2/s)
        self.D0_salt = 3.6e-10
        self.D0_methane = 3.6e-10

        # Thermal constants...heat capacities (J/(kg K))
        self.Cp_g = 3.5e3
        self.Cp_h = 2.1e3
        self.Cp_w = 4.2e3
        self.Cp_i = 2.108e3
        self.Cp_o = 2.1e3

        # ...and thermal conductivities (W/(m K))
        self.lambda_g = 0.03281
        self.lambda_h = 0.49
        self.lambda_w = 0.58
        self.lambda_i = 2.2
        self.lambda_o = 0.125

        # Fixed density (kg/m3)
        self.dnh = 912
        self.dni = 917

    def brine_density(self, P, T, salt, ch4):
        """
        Density of brine containing dissolved methane

        Compute the density of brine with dissolved methane

        Parameters
        ----------
        P : float
            Pressure (MPa)
        T : float
            Temperature (deg C)
        salt : float
            Concentration of salt (mol/kg)
        ch4 : float
            Concentration of dissolved methane (mol/kg)

        """
        # Convert units to those used by TAMOC
        T = T + 273.15
        S = salt * 1000.
        
        # Get the tamoc seawater density
        rho_0 = eos_tools.seawater_density(T, S, P)
        
        # Adjust the density for dissolved methane
        M_ch4 = 0.016043    # molecular weight, kg/mol
        nu_ch4 = 0.0000986  # molar volume at infinite dilution, m^3/mol
        rho = rho_0 + (M_ch4 - rho_0 * nu_ch4) * ch4 / M_ch4 * rho_0
        
        return rho

    def brine_viscosity(self, P, T, salt):
        """
        Return the viscosity of brine

        Returns the seawater viscosity computed using `seawater_viscosity` in
        `eos_tools`, which calls the equivalent function from the `seawater`
        module of `tamoc`.

        Parameters
        ----------
        P : float
            Pressure (Pa)
        T : float
            Temperature (deg C)
        salt : float
            Concentration of salt (kg/kg)

        """
        # Convert units to those used in TAMOC
        T = T + 273.15
        S = salt * 1000.
                
        return eos_tools.seawater_viscosity(T, S, P)

    def oil_density(self, mc, P, T, cl):
        """
        Compute the petroleum density using `tamoc` equations of state
        
        Compute the oil and gas density and phase equilibrium using the
        `tamoc` equations of state from the discrete bubble model (`dbm`
        module).  Normally, the user would specify a `FluidMixture`
        object.
        
        Parameters
        ----------
        mc : ndarray
            Mass fractions of each component of the fluid mixture
        P : float
            Pressure (Pa)
        T : float
            Temperature (deg C)
        cl : float
            Salinity (kg/kg)
        
        Returns
        -------
        rho_g : float
            Density of the gas phase (kg/m^3)
        rho_l : float
            Density of the liquid phase (kg/m^3)
        mc_g : float
            Mass partitioning into the gas phase (kg per kg of mixture)
        mc_l : float
            Mass partitioning into the liquid phase (kg per kg of mixture)
        
        Note
        ----
        This method computes the phase equilibrium before computing the 
        equations of state.  If a given phase is not present, this method
        returns a density of zero for that phase.
        
        """
        # Only compute density if there is petroleum fluid present
        if np.sum(mc) > 0.:
            # Convert units of the input parameters to those used in tamoc
            T = 273.15 + T
            S = cl * 1000. 
        
            # Perform the phase equilibrium
            m, xi, self.K = self.fluid.equilibrium(mc, T, P, self.K)

            # Calculate the density of the gas and liquid
            rho_g = self.fluid.density(m[0, :], T, P)[0, 0]
            rho_l = self.fluid.density(m[1, :], T, P)[1, 0]

            # Make sure you return a real number is a phase is not present
            if np.isnan(rho_g):
                rho_g = 0.
            if np.isnan(rho_l):
                rho_l = 0.
        
        else:
            # No petroleum is present; return all zeros
            rho_g = 0.
            rho_l = 0.
            m = np.zeros((2,len(mc)))
            
        # Return the results
        return rho_g, rho_l, np.sum(m[0, :]), np.sum(m[1, :])

    def oil_viscosity(self, mc, P, T, cl):
        """
        Return the oil viscosity

        Returns an interpolated value of the oil viscosity from the data
        provided by Shell at a temperature of 180 deg F

        Parameters
        ----------
        mc : ndarray
            Mass fractions of each component of the fluid mixture
        P : float
            Pressure (Pa)
        T : float
            Temperature (deg C)
        cl : float
            Salinity (ppt)
        
        Returns
        -------
        mu_g : float
            Dynamic viscosity of the gas phase, Pa s
        mu_l : float
            Dynamic viscosity of the liquid phase, Pa s
        
        Note
        ----
        This method computes the phase equilibrium before computing the 
        equations of state.  If a given phase is not present, this method
        returns a non-zero default value.  Since the densities would be 
        zero when no petroleum is present, the default value would never
        be used.  However, because the model equations divide by viscosity,
        a default value of zero is not appropriate.

        """
        # Get a default value to use if oil or gas is not present
        mu_default = self.vso_f(P / 1.e6)
        
        # Only compute viscosity if there is petroleum fluid present
        if np.sum(mc) > 0.:
            # Convert units of the input parameters to those used in tamoc
            T = 273.15 + T
            S = cl * 1000. 
        
            # Perform the phase equilibrium
            m, xi, self.K = self.fluid.equilibrium(mc, T, P, self.K)

            # Calculate the viscosity of the gas and liquid
            mu_g = self.fluid.viscosity(m[0, :], T, P)[0, 0]
            mu_l = self.fluid.viscosity(m[1, :], T, P)[1, 0]
            
            # Make sure you return a real number is a phase is not present
            if np.isnan(mu_g):
                mu_g = mu_default
            if np.isnan(mu_l):
                mu_l = mu_default
        
        else:
            # No petroleum is present; return all zeros
            mu_g = mu_default
            mu_l = mu_default
        
        return (mu_g, mu_l)

    def methane_solubility(self, P0, T0, S0):
        """
        Compute the methane solubility for given conditions

        Compute the methane solubility given the pressure, temperature, and
        salt concentration.

        Parameters
        ----------
        P0 : float
            Ambient pressure (MPa)
        T0 : float
            Ambient temperature (deg C)
        S0 : float
            Ambient salt concentration (mol/kg)

        Returns
        -------
        ch4 : float
            Methane solubility in brine solution (mol/kg)

        """
        # Constants
        c1 = 4.30310345e+1
        c2 = -6.83277221e-2
        c3 = -5.68718730e+3
        c4 = 3.56636821e-5
        c5 = -5.79133791e+1
        c6 = 6.11616662e-3
        c7 = -7.85528103e-4
        c8 = -9.42540759e-2
        c9 = 1.92132040e-2
        c10 = -9.17186899e-06

        lambda_c1 = 9.92230792e-2
        lambda_c2 = 2.57906811e-5
        lambda_c3 = 0.0
        lambda_c4 = 0.0
        lambda_c5 = 0.0
        lambda_c6 = 0.0
        lambda_c7 = 0.0
        lambda_c8 = 1.83451402e-2
        lambda_c9 = 0.0
        lambda_c10 = -8.07196716e-6

        xi_c1 = -6.23943799e-3
        xi_c2 = 0.0
        xi_c3 = 0.0
        xi_c4 = 0.0
        xi_c5 = 0.0
        xi_c6 = 0.0
        xi_c7 = 0.0
        xi_c8 = 0.0
        xi_c9 = 0.0
        xi_c10 = 0.0

        # Ambient pressure and temperature
        P = P0 * 10.  # Convert to bar
        T = 273.15 + T0  # Convert to Kelvin

        # Critical-point and reduce properties
        Tc = 190.6
        Pc = 46.41
        Pr = P / Pc
        Tr = T / Tc

        # Equation of state equations
        par = c1 + c2 * T + c3 / T + c4 * T ** 2 + c5 / (680. - T) + \
            c6 * P + c7 * P * np.log(T) + c8 * P / T + c9 * P / (680. - 
            T) + c10 * P ** 2 / T
        
        lambda_par = lambda_c1 + lambda_c2 * T + lambda_c3 / T + \
            lambda_c4 * T ** 2 + lambda_c5 / (680. - T) + lambda_c6 * P + \
            lambda_c7 * P * np.log(T) + lambda_c8 * P / T + lambda_c9 * P / \
            (680. - T) + lambda_c10 * P ** 2 / T

        xi_par = xi_c1 + xi_c2 * T + xi_c3 / T + xi_c4 * T ** 2 + \
            xi_c5 / (680. - T) + xi_c6 * P + xi_c7 * P * np.log(T) + \
            xi_c8 * P / T + xi_c9 * P / (680. - T) + xi_c10 * P ** 2 / T

        # Compute the reduced specific volume and fugacity
        def duan(Vr):
            """
            Search function for the reduced volume.

            """
            a1 = 8.72553928e-2
            a2 = -7.52599476e-1
            a3 = 3.75419887e-1
            a4 = 1.07291342e-2
            a5 = 5.49626360e-3
            a6 = -1.84772802e-2
            a7 = 3.18993183e-4
            a8 = 2.11079375e-4
            a9 = 2.01682801e-5
            a10 = -1.65606189e-5
            a11 = 1.19614546e-4
            a12 = -1.08087289e-4
            alpha = 4.48262295e-2
            beta = 7.53970000e-1
            gamma = 7.7167000e-2

            B = a1 + a2 / Tr ** 2 + a3 / Tr ** 3
            C = a4 + a5 / Tr ** 2 + a6 / Tr ** 3
            D = a7 + a8 / Tr ** 2 + a9 / Tr ** 3
            E = a10 + a11 / Tr ** 2 + a12 / Tr ** 3
            F = alpha / Tr ** 3

            return (Pr * Vr / Tr - (1. + B / Vr + C / Vr ** 2 + 
                D / Vr ** 4 + E / Vr ** 5 + F / Vr ** 2 * (beta + 
                gamma / Vr ** 2) * np.exp(-gamma / Vr ** 2)))

        # Find the reduced volume by iteration
        from scipy.optimize import fsolve
        Vr = fsolve(duan, Tr / Pr, maxfev=20)[0]

        # Compute the Z-parameter
        Z = Pr * Vr / Tr

        a1 = 8.72553928e-2
        a2 = -7.52599476e-1
        a3 = 3.75419887e-1
        a4 = 1.07291342e-2
        a5 = 5.49626360e-3
        a6 = -1.84772802e-2
        a7 = 3.18993183e-4
        a8 = 2.11079375e-4
        a9 = 2.01682801e-5
        a10 = -1.65606189e-5
        a11 = 1.19614546e-4
        a12 = -1.08087289e-4
        alpha = 4.48262295e-2
        beta = 7.53970000e-1
        gamma = 7.7167000e-2

        B = a1 + a2 / Tr ** 2 + a3 / Tr ** 3
        C = a4 + a5 / Tr ** 2 + a6 / Tr ** 3
        D = a7 + a8 / Tr ** 2 + a9 / Tr ** 3
        E = a10 + a11 / Tr ** 2 + a12 / Tr ** 3
        F = alpha / Tr ** 3
        G = F / (2. * gamma) * (beta + 1 - (beta + 1 + gamma / 
            Vr ** 2) * np.exp(-gamma / Vr ** 2))

        fugacity_coef = np.exp(Z - 1. - np.log(Z) + B / Vr + C / (2. * Vr ** 2)
                               + D / (4. * Vr ** 4) + E / (5. * Vr ** 5) + G)
        fugacity = fugacity_coef * P

        ch4 = P / np.exp(par + 2. * lambda_par * S0 + xi_par * S0 ** 2 - \
                         np.log(fugacity_coef))
        
        return ch4 * 0.016

    def reaction_rate(self):
        """
        Reaction rate for hydrate formation

        Reaction rate when gas is present with water inside the hydrate
        stability zone.  The present model is simulating oil in the gas-phase
        component; hence, hydrate cannot form.  Thus, this method should
        return zero.

        """
        return 0


class ModelGrid(object):
    """
    Define the model grid for a fracture simulation

    Parameters
    ----------
    seafloor : float
        Depth of the seafloor (m)
    col : int
        Total number of cells in vertical direction
    dx_0 : float
        Vertical dimension of a fracture grid cell (m)
    dy_0 : float
        Lateral dimension of a fracture grid cell (m)
    dz_0 : float
        Other dimension of a fracture grid cell (m)
    rock : Lithology
        A Lithology object that contains the base rock properties
    rock_type : int
        Flag indicating the type of sediments (0 = sand, 1 = mud, 2 = silt)
    fluids : SeepFluids
        A SeepFluids object that contains the base fluid properties of the
        gas, hydrate, water, and oil
    mass_frac : ndarray
        Array of mass fractions for each chemical component in the petroleum
        fluid composition
    fracture : Fracture
        A 
    surf_T : float
        Temperature at the seafloor (deg C)
    Tgrad : float
        Geothermal temperature gradient (deg C / m)
    T_res : float
        Temperature of the subsurface reservoir (deg C)
    S_bkg : float
        Initial salinity of the interstitial fluid (kg/kg)
    S_res : float
        Salinity of the brine in the reservoir (kg/kg)
    profile : ambient.Profile, default=None
        An `ambient.Profile` object from `tamoc` that contains rock properties
        as a function of depth.  The `ut_tools` module provides the function
        `get_fracture_profile()`, which will create this profile from a 
        CSV file of rock properties.  The default value for this parameters is 
        `None`, which means that profile data are not available; hence, 
        constant rock properties will be used.
    C_frac_0 : float, default=1.23e-7
        Rock strength expressed as 1 / (E fc), where E is the modulus of 
        elasticity and fc is the fractional contact area of the elements
        in a fracture, Pa^(-1)
    Pcr_0 : float, default=1.e6
        Critical fracture strength of the rock, Pa.  A fracture will not 
        open until the effective stress exceeds this value.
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
    
    """
    def __init__(self, seafloor, col, dx_0, dy_0, dz_0, rock,
                 rock_type, fluids, mass_frac, fracture, surf_T=4.5, 
                 Tgrad=0.0327, T_res=None, S_bkg=0.035, S_res=0.035, 
                 profile=None, C_frac_0=1.23e-7, Pcr_0=1.e6, wb=2.5e-4,
                 perm_model=4):

        super(ModelGrid, self).__init__()
        
        # Compute some parameters if missing
        if isinstance(T_res, type(None)):
            T_res = surf_T + Tgrad * np.float64(col - 1) * dx_0

        # Save the base properties
        self.seafloor = seafloor
        self.slope = 0.     # This model does not allow inclined fractures
        self.row = 1        # This model is strictly 1D
        self.col = col
        self.dx_0 = dx_0
        self.dy_0 = dy_0
        self.dz_0 = dz_0
        self.rock = rock
        self.rock_type = rock_type
        self.fluids = fluids
        self.mass_frac = mass_frac
        self.fracture = fracture
        self.surf_T = surf_T
        self.Tgrad = Tgrad
        self.T_res = T_res
        self.S_bkg = S_bkg
        self.S_res = S_res
        self.profile = profile
        self.C_frac_0 = C_frac_0
        self.Pcr_0 = Pcr_0
        self.wb = wb
        self.perm_model = perm_model
        
        # Check whether profile data were provided
        self.p_data = False
        if not isinstance(profile, type(None)):
            self.p_data = True

        # Use the base properties to create the model grid with the grid
        # attributes
        self._build_grid()

        # Set up variables for non-dimensionalization
        self._set_no_dimension()

        # Initialize the transmissivity data
        self._initialize_transmissivity()
        
        # Parameter names
        self.parm_names = ['pw', 'T', 'cm', 'sw', 'sh', 'sg', 'pcgw',
                           'phi', 'dnw', 'vsw', 'dng', 'vsg', 'krw', 'krg', 
                           'kx', 'ky', 'lambda_r', 'cnstx', 'cnsty']

        # Set a flag to indicate the simulation has not yet been run
        self.sim_data = False
        
    
    def _set_no_dimension(self, ):
        self.pw_ini = np.copy(self.pw)
        self.T_ini = np.copy(self.T)
        self.pw_scale = 1.e5
        self.T_scale = 1.
        self.cl_scale = 0.03
        self.cm_scale = 0.001
    
    
    def _initialize_transmissivity(self, ):
        self.twx = np.zeros((self.col, self.row))
        self.twx1 = np.zeros((self.col, self.row))
        self.tgx = np.zeros((self.col, self.row))
        self.tgx1 = np.zeros((self.col, self.row))
        self.tox = np.zeros((self.col, self.row))
        self.tox1 = np.zeros((self.col, self.row))
        self.twy = np.zeros((self.col, self.row))
        self.twy1 = np.zeros((self.col, self.row))
        self.tgy = np.zeros((self.col, self.row))
        self.tgy1 = np.zeros((self.col, self.row))
        self.toy = np.zeros((self.col, self.row))
        self.toy1 = np.zeros((self.col, self.row))
        self.ttx = np.zeros((self.col, self.row))
        self.tty = np.zeros((self.col, self.row))
        for i in range(self.col):
            for j in range(self.row):
                utf.calc_trans(i, j, self)
      

    def _build_grid(self):
        """
        Create the model grid with the base properties at each node

        """
        # Set the domain dimensions
        self.model_top = self.seafloor

        # Compute the cell sizes
        self.dx = self.dx_0 * np.ones((self.col, self.row))
        self.dy = self.dy_0 * np.ones((self.col, self.row))
        self.dz = self.dz_0 * np.ones((self.col, self.row))
        
        # Volume of each grid cell
        self.vb = self.dx * self.dy * self.dz

        # Set up the geometry of each grid cell
        self.dpth = np.zeros((self.col, self.row))
        self.dist = np.zeros((self.col, self.row))
        # Depth of each cell
        self.dpth[0, 0] = self.model_top
        for i in range(self.col - 1):
            self.dpth[i + 1, 0] = self.dpth[i, 0] + (self.dx[i, 0] + 
                self.dx[i + 1, 0]) / 2. * np.cos(self.slope)
        for j in range(1, self.row):
            self.dpth[:, j] = self.dpth[:, j - 1] - self.dy[0, j] * \
                np.sin(self.slope)
        # Lateral position of each cell
        for i in range(self.row - 1):
            self.dist[:, i + 1] = self.dist[:, i] + self.dy[:, i]

        # Flow and transport operator
        self.cnstTx = np.zeros((self.col, self.row))  # dy * dz / dx
        self.cnstTy = np.zeros((self.col, self.row))  # dz * dx / dy
        for i in range(self.col):
            for j in range(self.row):
                if i < self.col - 1:
                    self.cnstTx[i, j] = (2. * self.dz[i + 1, j] * 
                        self.dy[i + 1, j] * self.dz[i, j] * self.dy[i, j] /
                        (self.dx[i, j] * self.dz[i + 1, j] * self.dy[i + 1, j]
                        + self.dx[i + 1, j] * self.dz[i, j] * self.dy[i, j]))
                else:
                    self.cnstTx[i, j] = 0.

                if j < self.row - 1:
                    self.cnstTy[i, j] = (2. * self.dz[i, j + 1] * 
                        self.dx[i, j + 1] * self.dz[i, j] * self.dx[i, j] /
                        (self.dy[i, j] * self.dz[i, j + 1] * self.dx[i, j + 1]
                        + self.dy[i, j + 1] * self.dz[i, j] * self.dx[i, j]))
                else:
                    self.cnstTy[i, j] = 0.
                
        # Initialize the hydrostatic pressure
        if self.p_data and 'hydrstat_pressure' in self.profile.f_names:
            self.pw_0 = self.profile.get_values(self.dpth, 'hydrstat_pressure')
        else:
            self._calc_seafloor_pressure()
            self.pw_0 = self.dnw_seafloor * G * self.dpth 

        # Initialize the geothermal temperature gradient
        if self.p_data and 'temperature' in self.profile.f_names:
            self.T_0 = self.profile.get_values(self.dpth, 'temperature') \
                - 273.15
        else:
            self.T_0 = self.surf_T + (self.dpth - self.seafloor) * self.Tgrad

        # Bottom temperature is fixed to reservoir temperature
        self.T_0[-1, :] = self.T_res  

        # Initialize the salinity profile
        if self.p_data and 'salinity' in self.profile.f_names:
            self.cl_0 = self.profile.get_values(self.dpth, 'salinity')
        else:
            self.cl_0 = self.S_bkg * np.ones((self.col, self.row))
        
        # Bottom salinity is fixed to reservoir salinity
        self.cl_0[-1, :] = self.S_res  

        # Copy pressure, temperature, salinity to working arrays
        self.pw = np.copy(self.pw_0)
        self.T = np.copy(self.T_0)
        self.cl = np.copy(self.cl_0)
        
        # Save the hydrostatic pressure where it will not get erased
        self.hydrstat_pressure = np.copy(self.pw_0)
        
        # Initialize an array to hold the composition of the petroleum
        # fluid at each grid cell
        # NOTE:  The fate model is one-dimensional.  This line of code
        # does not allow `self.row` to be greater than 1.  
        self.mf_i = np.zeros((self.col, len(self.fluids.composition)))
        
        # Initialize arrays to hold the dissolution mass flux and 
        # total mass flow rate
        self.q_sink = np.zeros((self.col, self.row))
        self.mp_total = np.zeros((self.col, self.row))
        
        # Initialize the composition to that of the reservoir fluid
        for i in range(self.col):
            self.mf_i[i,:] = self.mass_frac

        # mass sink for petroleum 
        self.q_sink = np.zeros((self.T.shape))
        
        # Total Stress
        if self.p_data and 'total_stress' in self.profile.f_names:
            self.total_stress = self.profile.get_values(self.dpth, 
                'total_stress')
        else:
            self.total_stress = self.rock.bulk_density * G * (self.dpth - 
                self.seafloor) + self.dnw_seafloor * G * self.seafloor
        
        # Check that the total stress is always above hydrostatic
        if self.pw[np.where(self.pw > self.total_stress)].size > 0:
            print(
            'Error: Total Stress should NOT be less than pore pressure')
            
        # Effective stress
        self.eff_stress = self.total_stress - self.pw
        
        # Set the rock strength parameters
        if self.p_data and 'C_frac' in self.profile.f_names:
            self.C_frac = self.profile.get_values(self.dpth, 'C_frac')
        else:
            self.C_frac = np.ones((self.col, self.row)) * self.C_frac_0
        
        if self.p_data and 'Pcr' in self.profile.f_names:
            self.Pcr = self.profile.get_values(self.dpth, 'Pcr')

        else:
            self.Pcr = np.ones((self.col, self.row)) * self.Pcr_0

        # Set the properties of the "mud"
        self.mud = self.rock_type * np.ones((self.col, self.row))

        # Set the initial fluid properties at each grid cell
        self._set_fluid_properties()

        # Set the rock properties at each grid cell
        self._set_mud_properties()
  
        
    def _calc_seafloor_pressure(self, mod=1):
        if mod == 1:
            self.dnw_seafloor = 1045.0
        else:
            self.dnw_seafloor = self.fluids.brine_density(1030 * G * 
                self.seafloor, self.surf_T, self.S_bkg, 0.0)
                    
    
    def _set_fluid_properties(self):
        """
        Set the fluid properties at each grid cell

        This method initializes the water and gas relative permeability,
        the density and viscosity of each fluid, and the initial concentrations

        """

        # Set the initial water, hydrate, oil, and gas saturation
        self.sw_0 = np.ones((self.col, self.row))
        self.sh_0 = np.zeros((self.col, self.row))
        self.sg_0 = np.zeros((self.col, self.row))
        self.so_0 = np.zeros((self.col, self.row))
        self.sw = np.copy(self.sw_0)
        self.sh = np.copy(self.sh_0)
        self.sg = np.copy(self.sg_0)
        self.so = np.copy(self.so_0)

        # Determine the INDC1 and INDC2 flags for each grid cell
        self.indc1 = np.zeros((self.col, self.row))
        self.indc2 = np.zeros((self.col, self.row))
        self.compute_phases()
        
        # Set the initial methane concentration
        self.cm_0 = np.zeros((self.col, self.row))
        for i in range(self.col):
            for j in range(self.row):
                if self.sh_0[i, j] > 0.:
                    # Pore space contains hydrate...not implemented
                    self.cm_0[i, j] = 0.
                elif self.sg_0[i, j] > 0. or self.so_0[i, j] > 0.:
                    # Pore space contains free gas
                    self.cm_0[i, j] = self.fluids.methane_solubility(
                        self.pw[i, j] / 1.e6, self.T[i, j], 
                        self.cl[i, j] / MSALT / (1. - self.cl[i, j]))
                else:
                    # No methane in pore space
                    self.cm_0[i, j] = 0.

        # Set the initial density and viscosity of the seawater, gas and oil
        self.dnw_0 = np.zeros((self.col, self.row))
        self.vsw_0 = np.zeros((self.col, self.row))
        self.dng_0 = np.zeros((self.col, self.row))
        self.vsg_0 = np.zeros((self.col, self.row))
        self.dno_0 = np.zeros((self.col, self.row))
        self.vso_0 = np.zeros((self.col, self.row))
        # mass fraction of gas in hydrocarbon
        self.x_g_hc_0 = np.zeros((self.col, self.row))  
        for i in range(self.col):
            for j in range(self.row):
                self.dnw_0[i, j] = self.fluids.brine_density(
                    self.pw_0[i, j], self.T_0[i, j],
                    self.cl_0[i, j], self.cm_0[i, j])
                self.vsw_0[i, j] = self.fluids.brine_viscosity(
                    self.pw_0[i, j], self.T_0[i, j], self.cl_0[i, j])
                # Calculate the initial density
                temp_eos = self.fluids.oil_density(
                    self.mf_i[i, :] * (self.sg[i,j] + self.so[i,j]),
                    self.pw_0[i, j], 
                    self.T_0[i, j], 
                    self.cl_0[i, j])
                self.dng_0[i, j] = temp_eos[0]
                self.vsg_0[i, j], self.vso_0[i, j] = \
                    self.fluids.oil_viscosity(
                    self.mf_i[i, :] * (self.sg[i,j] + self.so[i,j]),
                    self.pw_0[i, j], 
                    self.T_0[i, j], 
                    self.cl_0[i, j])
                self.dno_0[i, j] = temp_eos[1]
                self.x_g_hc_0[i, j] = temp_eos[2]

        # Copy some of the initialization arrays to working arrays
        self.dnw = np.copy(self.dnw_0)
        self.vsw = np.copy(self.vsw_0)
        self.dng = np.copy(self.dng_0)
        self.vsg = np.copy(self.vsg_0)
        self.cm = np.copy(self.cm_0)
        self.dno = np.copy(self.dno_0)
        self.vso = np.copy(self.vso_0)
        self.x_g_hc = np.copy(self.x_g_hc_0)

        # Set the initial water and gas relative permeability
        self.krg = np.zeros((self.col, self.row))
        self.krw = np.zeros((self.col, self.row))
        self.kro = np.zeros((self.col, self.row))
        self.update_relative_perm_all()

        # Diffusive gradient operators
        self.Dmethanex = np.zeros((self.col, self.row))
        self.Dmethaney = np.zeros((self.col, self.row))
        self.Dsaltx = np.zeros((self.col, self.row))
        self.Dsalty = np.zeros((self.col, self.row))
        self._update_diffusive_operator()
        

    def _set_mud_properties(self):
        """
        Set the mud properties at each grid cell

        Set the porosity, intrinsic permeability, and largest pore size of the
        rock at each grid cell.  This method uses the `mud` parameter to
        select values among 0 = mud, 1 = silt, and 2 = sand.  This method
        also initializes the water and gas relative permeability

        """
        # Initialize porosity, intrinsic permeability and capillary entry 
        # pressure
        self.phi_0 = np.zeros((self.col, self.row))  # Porosity
        self.k_temp = np.zeros((self.col, self.row))  # Intrinsic permeability
        self.Pd0 = np.zeros((self.col, self.row))  # Capillary entry pressure
        self._initialize_porosity_perm_capillary()

        # Copy some of the initialization arrays to working arrays
        self.phi = np.copy(self.phi_0)

       # Initialize fractures.  fracture = 1-present, 0-absent
        self.fracture_index = np.zeros((self.col, self.row))
        self.w = self.fracture.w0 * np.ones((self.col, self.row))
        
        # Store some arrays in their non-fractured state
        self.kx_ini = np.copy(self.k_temp)
        self.pcgw_ini = np.copy(self.Pd0)
        self.pcow_ini = self.fluids.surface_tension_ow / \
            self.fluids.surface_tension_gw * self.Pd0
        
        # set the permeability
        self.kx = np.zeros((self.col, self.row))
        self.ky = np.zeros((self.col, self.row))
        self.update_permeability()
        
        # Set the capillary pressure
        self.pcgw = np.zeros((self.col, self.row))
        self.pcow = np.zeros((self.col, self.row))
        self.update_capillary_pressure()
        
        self.pcgw_0 = np.copy(self.pcgw)
        self.pcow_0 = np.copy(self.pcow)
        
        # Flow operator kx * ((dy * dz) / dx)  and ky* ((dx * dz) / dy)
        self.cnstx = np.zeros((self.col, self.row))
        self.cnsty = np.zeros((self.col, self.row))
        self.update_adv_operator()

        # Bulk thermal capacity, bulk thermal conductivity, which is kept 
        # unchanged during simulation
        self._initialize_heat_transport_properties()
   
        
    def _update_diffusive_operator(self, ):
        for i in range(self.col - 1):
            self.Dsaltx[i, :] = self.cnstTx[i, :] * self.fluids.D0_salt
            self.Dmethanex[i, :] = self.cnstTx[i, :] * self.fluids.D0_methane
        self.Dsaltx[self.col - 1, :] = self.Dsaltx[self.col - 2, :]
        self.Dmethanex[self.col - 1, :] = self.Dsaltx[self.col - 2, :]

        for j in range(self.row - 1):
            self.Dsalty[:, j] = self.cnstTy[:, j] * self.fluids.D0_salt
            self.Dmethaney[:, j] = self.cnstTy[:, j] * self.fluids.D0_methane
        self.Dsalty[:, self.row - 1] = self.Dsaltx[:, self.row - 2]
        self.Dmethaney[:, self.row - 1] = self.Dsaltx[:, self.row - 2]
        
    
    def _initialize_porosity_perm_capillary(self, ):
        for i in range(self.col):
            for j in range(self.row):

                if self.mud[i, j] == 0:
                    # Rock is sand
                    self.phi_0[i, j] = self.rock.phi_sand
                    self.k_temp[i, j] = self.rock.perm_sand
                    self.Pd0[i, j] = 2. * self.fluids.surface_tension_gw / \
                        self.rock.pore_sand

                elif self.mud[i, j] == 1:
                    # Rock is mud
                    self.phi_0[i, j] = self.rock.phi_mud
                    self.k_temp[i, j] = self.rock.perm_mud
                    self.Pd0[i, j] = 2. * self.fluids.surface_tension_gw / \
                        self.rock.pore_mud

                elif self.mud[i, j] == 2:
                    # Rock is silt
                    self.phi_0[i, j] = self.rock.phi_silt
                    self.k_temp[i, j] = self.rock.perm_silt
                    self.Pd0[i, j] = 2. * self.fluids.surface_tension_gw / \
                        self.rock.pore_silt

                else:
                    print('ERROR:  Rock Type %d is not defined...' % 
                        (self.mud[i, j]))
                    print('        Setting values to those of mud')
                    self.phi_0[i, j] = self.rock.phi_mud
                    self.k_temp[i, j] = self.rock.perm_mud
                    self.Pd0[i, j] = 2. * self.fluids.surface_tension_gw / \
                        self.rock.pore_mud
             
    
    def _initialize_heat_transport_properties(self, ):
        
        # Heat capacity and heat conductivity of the bulk rock, fracture is
        # only a very small fraction of the rock, Fluid flows through
        # fractures, but major heat transport (heat conduction) is through the
        # bulk rock which is mainly composed of sediment grains and pore water
        # lambda_r and Heat_Capacity_ini should not change during the
        # simulation
        
        c = -7.4
        d = 3.45
        p_0 = np.zeros((self.col, self.row))
        for i in range(self.col):
            for j in range(self.row):
                if self.eff_stress[i, j] > 0:
                    p_0[i, j] = (np.log10(self.eff_stress[i, j] / 1.e6) 
                        - d) / c
                else:
                    p_0[i, j] = 0.5
        self.lambda_r = ((1. - p_0) * self.rock.lambda_s + p_0 * 
            self.sw_0 * self.fluids.lambda_w)
        self.Heat_Capacity_ini = p_0 * self.dnw_0 * self.fluids.Cp_w + \
            (1. - p_0) * self.rock.dns * self.rock.Cp_s
               
    
    def update_permeability(self, ):
        hydrate_effect = (1-self.sh) ** self.fluids.hydrate_perm_n
        
        crack_stress = np.copy(self.eff_stress)
        crack_stress[np.where(self.eff_stress < 0)] = 0.
        self.w =  self.fracture.calc_fracture_opening(crack_stress, 
            self.C_frac)
        
        self.kx = ( ( self.fracture_index == 0) * self.kx_ini 
            + (self.fracture_index == 1) * 
            self.fracture.calc_fracture_permeability(crack_stress, self.C_frac,
            self.phi) ) * hydrate_effect
        
        self.ky = np.copy(self.kx)
        
                
    def update_capillary_pressure(self,simple=True,
        include_hydrate_effect=False):
            
        if simple:
            self.pcgw = ( (self.fracture_index == 0) * self.pcgw_ini 
                + (self.fracture_index == 1) * (2. * 
                self.fluids.surface_tension_gw / self.w) )
            
            self.pcow = ( (self.fracture_index == 0) * self.pcow_ini 
                + (self.fracture_index == 1) * (2. * 
                self.fluids.surface_tension_ow / self.w) )
            
        else:
            
            eff_sg = (1 - self.sw - self.sh) / (1 - self.sh)
            
            self.pcgw = (self.fracture_index == 0) * ( (self.mud==0) * ( 
                self.Pd0 * (self.rock.P1_sand[0] * np.exp(self.rock.P1_sand[1] 
                * eff_sg) + self.rock.P1_sand[2] * np.exp(self.rock.P1_sand[3] 
                * eff_sg)) )  + (self.mud==1) * ( self.Pd0 * 
                (self.rock.P2_mud[0] * np.exp(self.rock.P2_mud[1] * eff_sg) + 
                self.rock.P2_mud[2] * np.exp(self.rock.P2_mud[3] * eff_sg))) \
                + (self.mud==2) * ( self.Pd0 * (self.rock.P2_silt[0] * 
                np.exp(self.rock.P2_silt[1] * eff_sg) + self.rock.P2_silt[2] * 
                np.exp(self.rock.P2_silt[3] * eff_sg)) ) ) + \
                (self.fracture_index == 1) * (2. * 
                self.fluids.surface_tension_gw / self.w)
            
            self.pcow = self.pcgw * (self.fluids.surface_tension_ow / 
                self.fluids.surface_tension_gw)

        if include_hydrate_effect:
            if simple:
                hydrate_effect = (self.fracture_index == 0) * 1.0 
                + (self.fracture_index == 1) * (1. / (1. - self.sh))
            else:
                hydrate_effect = (self.fracture_index == 0) * \
                    (np.sqrt((1-self.sh) ** (1-self.fluids.hydrate_perm_n)))
                + (self.fracture_index == 1) * (1. / (1. - self.sh))
                
            self.pcgw *= hydrate_effect
            self.pcow *= hydrate_effect

    
    def update_adv_operator(self, ):
        self.cnstx[0:self.col-1, :] = (2. * self.dz[1:self.col, :] * 
            self.dy[1:self.col, :] * self.dz[0:self.col-1, :] * 
            self.dy[0:self.col-1, :] * self.kx[1:self.col, :] * 
            self.kx[0:self.col-1, :] / (self.dx[0:self.col-1, :] * 
            self.dz[1:self.col, :] * self.dy[1:self.col, :] * 
            self.kx[1:self.col, :] + self.dx[1:self.col, :] * 
            self.dz[0:self.col-1, :] * self.dy[0:self.col-1, :] * 
            self.kx[0:self.col-1, :])) 
        
        self.cnsty[:, 0:self.row-1] = (2. * self.dz[:, 1:self.row] * 
            self.dx[:, 1:self.row] * self.dz[:, 0:self.row-1] * self.dx[:, 
            0:self.row-1] * self.ky[:, 1:self.row] * self.ky[:, 0:self.row-1] 
            / (self.dy[:, 0:self.row-1] * self.dz[:, 1:self.row] * self.dx[:, 
            1:self.row] * self.ky[:, 1:self.row] + self.dy[:, 1:self.row] * 
            self.dz[:, 0:self.row-1] * self.dx[:, 0:self.row-1] * self.ky[:, 
            0:self.row-1]))


    def update_bulk_thermal_conductivity(self, i, j, para=True):
        if para:  # Parallel model of bulk thermal conductivity
            lambda_bulk = ((1. - self.phi[i, j]) * self.rock.lambda_s + 
                self.phi[i, j] * (self.sw[i, j] * self.fluids.lambda_w + 
                self.sg[i, j] * self.fluids.lambda_g + self.sh[i, j] * 
                self.fluids.lambda_h + self.so[i, j] * self.fluids.lambda_o))
        else:  # Series model of bulk thermal conductivity
            lambda_bulk = (1 / ((1. - self.phi[i, j]) / self.rock.lambda_s + 
                self.phi[i, j] * self.sw[i, j] / self.fluids.lambda_w + 
                self.phi[i, j] * self.sg[i, j] / self.fluids.lambda_g + 
                self.phi[i, j] * self.sh[i, j] / self.fluids.lambda_h + 
                self.phi[i, j] * self.so[i, j] / self.fluids.lambda_o))
        return lambda_bulk


    def update_relative_perm(self, i, j, with_oil=True, perm_model=4):
        rela_water = 0
        rela_gas = 0
        rela_oil = 0

        if with_oil:
            
            if self.indc2[i, j] == 1:
                rela_water = 1.
            else:
                so_temp = self.so[i, j]
                if self.dng[i, j] > 0:
                    sg_temp = (self.x_g_hc[i, j] * so_temp * self.dno[i, j]) \
                        / (self.dng[i, j] * (1 - self.x_g_hc[i, j]))
                else:
                    sg_temp = 0.
                sw_temp = 1. - so_temp - sg_temp
                
                # Original simple model 
                if perm_model == 1:
                    if sw_temp > self.fluids.swr:
                        rela_water = (sw_temp - self.fluids.swr) ** \
                            self.fluids.wn
                    if sg_temp > self.fluids.sgr:
                        rela_gas = (sg_temp - self.fluids.sgr) ** \
                            self.fluids.gn
                    if so_temp > self.fluids.sor:
                        rela_oil = (so_temp - self.fluids.sor) ** \
                            self.fluids.on
                
                # Corey type model with saturation-weighted relative perm for 
                # oil phase    
                if perm_model == 2:
                    if sw_temp > self.fluids.swr:
                        sw_eff = (sw_temp - self.fluids.swr) / (1 - 
                            self.fluids.swr - self.fluids.sor)
                        rela_water = sw_eff ** self.fluids.wn
                    if sg_temp > self.fluids.sgr:
                        sg_eff = (sg_temp - self.fluids.sgr) / (1 - 
                            self.fluids.swr - self.fluids.sor)
                        rela_gas = sg_eff ** self.fluids.gn
                    if so_temp > self.fluids.sor:
                        so_eff_w = (so_temp - self.fluids.sor) / (1 - 
                            self.fluids.swr - self.fluids.sor)
                        so_eff_g = (so_temp - self.fluids.sor) / (1 - 
                            self.fluids.sor)
                        kro_w = so_eff_w ** self.fluids.gn
                        kro_g = so_eff_g ** self.fluids.wn
                        rela_oil = sg_temp / (1-so_temp) * kro_g + sw_temp / \
                            (1-so_temp) * kro_w
                        
                # Measured curves by Oak 1990 (best-fitting curves to data)
                if perm_model == 3:
                    if sw_temp > 0.2:
                        rela_water = ( (sw_temp-0.2)/(1-0.2) ) ** 4.5
                        
                    if sg_temp > 0.0:
                        rela_gas = ( (sg_temp-0.0)/(1-0.2) ) ** 3.0
                        
                    if so_temp > 0.1:
                        rela_oil = ( (so_temp-0.1)/(1-0.2-0.1) ) ** 3.0
                    elif so_temp > 0.0:
                        rela_oil = 0.0025 * so_temp**4.0
                        
                # Measured water and gas  relative perm by Oak 1990, oil  
                # relative perm is calcuated using Stone's I Method with the 
                # kro_oil_water and kro_oil_gas using the best-fitting curve 
                # for the measurements
                if perm_model == 4:
                    if sw_temp > 0.2:
                        rela_water = ( (sw_temp-0.2)/(1-0.2) ) ** 4.5
                        
                    if sg_temp > 0.0:
                        rela_gas = ( (sg_temp-0.0)/(1-0.2) ) ** 3.0
                        
                    lamda_weight = 1 - sg_temp / (1-0.2-0.02)
                    som = lamda_weight*0.38 + (1-lamda_weight)*0.02
                    
                    so_eff = (so_temp-som)/(1-0.2-som)
                    sw_eff = (sw_temp-0.2)/(1-0.2-som)
                    sg_eff = sg_temp/(1-0.2-som)
                    
                    kro_ow_wi = 1.0
                    
                    if so_temp > 0.38:
                        kro_ow = ( (so_temp-0.38)/(1-0.25-0.38) ) ** 1.0
                    elif so_temp > 0.0:
                        kro_ow = 0.0025 * so_temp**4.0
                    else:
                        kro_ow = 0.0
                        
                    if so_temp > 0.02:
                        kro_og = ( (so_temp-0.02)/(1-0.2-0.02) ) ** 4.2
                    elif so_temp > 0.0:
                        kro_og = 0.0025 * so_temp**4.0 
                    else:
                        kro_og = 0.0
                    
                    rela_oil = (so_eff * kro_ow * kro_og) / (kro_ow_wi * 
                        (1-sw_eff) * (1-sg_eff))
                
                # Measured water and gas  relative perm by Oak 1990, oil 
                # relative perm is calcuated using Saturation-weighted 
                # interpolation with the kro_oil_water and kro_oil_gas using 
                # the best-fitting curve for the measurements
                if perm_model == 5:
                    if sw_temp > 0.2:
                        rela_water = ( (sw_temp-0.2)/(1-0.2) ) ** 4.5
                        
                    if sg_temp > 0.0:
                        rela_gas = ( (sg_temp-0.0)/(1-0.2) ) ** 3.0
                        
                    if so_temp > 0.38:
                        kro_ow = ( (so_temp-0.38)/(1-0.25-0.38) ) ** 1.0
                    elif so_temp > 0.0:
                        kro_ow = 0.0025 * so_temp**4.0
                    else:
                        kro_ow = 0.0
                        
                    if so_temp > 0.02:
                        kro_og = ( (so_temp-0.02)/(1-0.2-0.02) ) ** 4.2
                    elif so_temp > 0.0:
                        kro_og = 0.0025 * so_temp**4.0 
                    else:
                        kro_og = 0.0
                        
                    rela_oil = ((sw_temp-0.2)*kro_ow + (sg_temp-0.0) * 
                        kro_og) / ((sw_temp-0.2) + (sg_temp-0.0))  
                               
        else:
            
            # Original simple model, similar to code used for Liu & Flemings 
            # (2007)
            if perm_model == 1:
                sw_eff = self.sw[i, j] / (1. - self.sh[i, j])
                if sw_eff > self.fluids.swr:
                    rela_water = (sw_eff - self.fluids.swr) ** self.fluids.wn

                sg_eff = (1 - self.sw[i, j] - self.sh[i, j]) / (1. - 
                    self.sh[i, j])
                if self.indc2[i, j] > 1 and sg_eff > self.fluids.sgr:
                    rela_gas = (sg_eff - self.fluids.sgr) ** self.fluids.gn
            
            # Corey type model with hydrate, evolving porous media
            if perm_model == 2:
                sw_eff = self.sw[i, j] / (1. - self.sh[i, j])
                if sw_eff > self.fluids.swr:
                    rela_water = ((sw_eff - self.fluids.swr) / (1 - 
                        self.fluids.swr)) ** self.fluids.wn

                sg_eff = (1 - self.sw[i, j] - self.sh[i, j]) / (1. - 
                    self.sh[i, j])
                if self.indc2[i, j] > 1 and sg_eff > self.fluids.sgr:
                    rela_gas = ((sg_eff - self.fluids.sgr) / (1. - 
                        self.fluids.swr)) ** self.fluids.gn 
                    
            # Brook-Corey model (1966) with no hydrate, or with hydrate but 
            # hydrate is in intermediate pore for Original Porous Media model
            if perm_model == 3:
                sw_eff = (self.sw[i,j] - self.fluids.swr) / (1 - 
                    self.fluids.swr - self.fluids.sgr)
                sg_eff = (self.sg[i,j] - self.fluids.sgr) / (1 - 
                    self.fluids.swr - self.fluids.sgr)
                if sw_eff > 0:
                    rela_water = sw_eff ** ((2+3*self.fluids.perm_lambda) / 
                        self.fluids.perm_lambda)
                
                if self.indc2[i, j] > 1 and sg_eff > 0: 
                    rela_gas = (1- sw_eff)**2 * (1- 
                        sw_eff**((2+self.fluids.perm_lambda) / 
                        self.fluids.perm_lambda))

        return rela_water, rela_gas, rela_oil
    
    def update_relative_perm_all(self, ):
        for i in range(self.col):
            for j in range(self.row):
                self.krw[i,j], self.krg[i,j], self.kro[i,j] = \
                    self.update_relative_perm(i, j, 
                    perm_model=self.perm_model)
                
                
    def compute_phases(self):
        """
        Determine the phases present in a grid cell

        Determine the gas, hydrate, and water phases present in a grid cell
        and return the flags INDC1 and INDC2 to report the results.

        Notes
        -----
        This method updates values in the object attributes that hold the flags
        indc1 and indc2. For the flag indc1, values indicate: 1 =
        hydrate-stable zone, 0 = gas-stable zone or on the phase boundary. For
        the flag indc2, values indicate: 1 = one phase present (water), 3 = 
        two or three phases present, 2 = transition phases.

        """
        # Check each grid cell
        for i in range(self.col):
            for j in range(self.row):

                # This version does include hydrate
                self.indc1[i, j] = 0

                # Check how many phases are currently present
                self.indc2[i, j] = 1
                if self.sg[i, j] > 0 or self.sh[i, j] > 0 or self.so[i, j] > 0:
                    self.indc2[i, j] = 3


    def simulate(self, qw, qg, qo, qt, wb=2.5e-4, out_dir='../output/', 
        base_name='ut_model', curr_t=0., dt_ini=10., N_save=30, N_show=30, 
        N=1000):
        """
        Initialize and run a subsurface fracture simulation

        Input the boundary and initial conditions and select simulation
        parameters (e.g., the time step) and run a fracture simulation.

        Parameters
        ----------
        qw : float
            mass flux of water at the base of the fracture (kg/m^2/yr)
        qg : float
            mass flux of gas at the base of the fracture (kg/m^2/yr)
        qo : float
            mass flux of oil at the base of the fracture (kg/m^2/yr)
        qt : float
            Equilibrium geothermal flux:  lambda dT/dz (W/m^2)
        wb : float, default=2.5e-4
            The width of the fracture at the base of the rock layer, m.
            This value is used with the mass flux to obtain the mass flow
            rate into the fracture as qo * w * dy.  
        out_dir : str
            An absolute or relative file path to the directory where model
            output should be stored.
        base_name : str
            A string file name to use as the prefix for all model output 
            files.  This is appended to `out_dir`; hence, no file path
            information should be included in this string.
        dt_ini : float
            Simulation time step
        N_save: int
            Save the results to output file for every N_save timestep
        N_show: int
            Print the results to screen for every N_show timestep
        N : int
            Maximum number of model time steps to iterate

        """
        # Save simulation settings
        self.qw = qw
        self.qg = qg
        self.qo = qo
        self.qt = qt
        self.wb = wb

        # Time-stepping
        self.curr_timestep = 0
        self.curr_t = curr_t
        self.dt_ini = dt_ini
        self.dt_cut_inner = 0.5
        self.dt_cut_outter = 0.5
        self.dt_expand_inner = 1.1
        self.dt_minimum = 0.001

        # Save and print simulation results
        self.N_save = N_save
        self.N_show = N_show
        self.out_dir = out_dir

        # Print the initial condition
        print('Initial condition is:  ')
        self.print_data(n_rows=self.col)

        # Run a simulation
        self.t, self.y, self.header = utf.main_loop(self, 
            out_dir=self.out_dir, base_name='ut_model', N=N,
            N_save=self.N_save, N_show=self.N_show, print_rows=self.col)

        # Set the simulation data flag to true
        self.sim_data = True


    def re_simulate(self, qw, qg, qo, qt, load_file, wb=2.5e-4, 
        out_dir='../output/', base_name='ut_model', curr_t=0., 
        curr_timestep=0, dt_ini=10., N_save=30, N_show=30, N=1000, 
        use_variable_phi=False, fate_model=None, N_pre_qsink=10, 
        N_qsink_phase=10):
        """
        This function loads the previously simulated results and continue the 
        simulation for future time
        
        Parameters
        ----------
        qw : float
            The volume flux (m^3/m^2/yr) of water entering the fracture at 
            steady state
        qg : float
            The volume flux (m^3/m^2/yr) of gaseous petroleum entering the 
            fracture at steady state
        qo : float
            The volume flux (m^3/m^2/yr) of liquid petroleum entering the 
            fracture at steady state
        qt : float
            The geothermal heat flux entering the fracture at steady state
            (W/m^2)
        load_file : str
            String file name with optional absolute or relative path to the
            hot-start file of previous `ut_model` simulation data.
        wb : float, default=2.5e-4
            The width of the fracture at the base of the rock layer, m.
            This value is used with the mass flux to obtain the mass flow
            rate into the fracture as qo * w * dy.  If set to `None`, then
            this value will be taken from the solution for the fracture
            aperture in the host-start file, `load_file`.
        out_dir : str
            Absolute or relative file path to the directory where output data
            should be written
        base_name : str
            String name to append to the start of the output file names
        curr_t : float, default=0.
            Current calendar time to use in the model (s)
        curr_timestep : int, default=0
            Initial value to assign to the time step counter
        dt_ini : float, default=10.
            Initial simulation time step (s)
        N_init : int, default=0
            Initial value to assign to the time step counter
        N_save : int, default=30
            Save the results to an output file every `N_save` timesteps
        N_show : int, default=30
            Print the results to the screen every `N_show` timesteps
        N : int, default=1000
            Maximum number of model time steps to iterate
        use_variable_phi : bool, default=False
            A flag indicating whether to use a porosity that varies with depth
            or to use a constant value. The original model used a constant
            value taken from the `Lithology` object. This value is equal to an
            expected fracture aperture width. If `use_variable_phi` is
            `False`, then this original value is used. If `use_variable_phi`
            is `True`, then the porosity is set equal to the stored solution
            for the fracture aperture and is then kept constant and equal to
            these values through the remaining simulations.
        fate_model : `model_coupling.FateModel`, default=None
            A `FateModel` object that is capable of running the fate model
            given output from `to_fate_model` and produce input that can 
            be interpreted from `from_fate_model`.  If `None`, then there
            is not fate model, and the petroleum fluid composition will be 
            assumed equal to the reservoir composition throughout the 
            fractured rock layer.
        N_pre_qsink : int, default=10
            Number of time steps to wait before activating the dissolution 
            mass losses.
        N_qsink_phase: int, default=10
            Number of time steps to distribute the initial activation of the
            dissolution mass losses.  The full mass losses from the fate model
            will be implemented in the hydraulic model after `N_pre_qsink` 
            plus `N_qsink_phase` time steps.
        
        """
        # Save simulation settings
        self.qw = qw
        self.qg = qg
        self.qo = qo
        self.qt = qt
        self.wb = wb
        self.file_name = load_file

        # Time-stepping
        self.curr_timestep = curr_timestep + 1
        self.curr_t = curr_t
        self.dt_ini = dt_ini
        self.dt_cut_inner = 0.5
        self.dt_cut_outter = 0.5
        self.dt_expand_inner = 1.2
        self.dt_minimum = 0.001

        # Save and print simulation results
        self.N_save = N_save
        self.N_show = N_show
        self.N_pre_qsink = self.curr_timestep + N_pre_qsink - 1
        self.N_qsink_phase = self.N_pre_qsink + N_qsink_phase
        
        # Save the fate model for use within `utf`
        self.fate_model = fate_model

        # Load the simulation results from previously saved timestep
        result = np.loadtxt(self.file_name)
        m,n = result.shape
        self.T[:, -1] = result[:, 1]
        self.pw[:, -1] = result[:, 2] * 1.e6
        self.pcgw[:, -1] = result[:, 3] * 1.e6
        self.fracture_index[:, -1] = result[:, 4]
        self.w[:, -1] = result[:, 5] * 1.e-6
        self.sw[:, -1] = result[:, 6]
        self.sg[:, -1] = result[:, 7]
        self.so[:, -1] = result[:, 8]
        self.sh[:, -1] = 1. - self.sw[:, -1] - self.sg[:, -1] - self.so[:, -1]
        self.cl[:, -1] = result[:, 9]
        self.cm[:, -1] = result[:, 10]
        self.pcow[:, -1] = result[:, 11] * 1.e6
        self.kx[:, -1] = result[:, 12]
        self.ky[:, -1] = self.kx[:, -1]
        self.krw[:, -1] = result[:, 13]
        self.krg[:, -1] = result[:, 14]
        self.kro[:, -1] = result[:, 15]
        self.dnw[:, -1] = result[:, 16]
        self.dng[:, -1] = result[:, 17]
        self.dno[:, -1] = result[:, 18]
        self.x_g_hc[:, -1] = result[:, 19]
        self.twx[:, -1] = result[:, 20]
        self.twx1[:, -1] = result[:, 21]
        self.tgx[:, -1] = result[:, 22]
        self.tgx1[:, -1] = result[:, 23]
        self.tox[:, -1] = result[:, 24]
        self.tox1[:, -1] = result[:, 25]
        if n == 27:
            # This start-file contains dissolution sink data...use it
            self.q_sink[:, -1] = result[:, 26]
        else:
            self.q_sink[:, -1] = 0.
        if n > 27:
            # This start-file contains petroleum composition data...use it
            for i in range(self.col):
                self.mf_i[i,:] = result[i, 27:]
        else:
            # This log file does not have composition data...use the reservoir
            # composition.
            for i in range(self.col):
                self.mf_i[i,:] = self.mass_frac
        
        # Set the fracture aperture at the reservoir to the aperture in the
        # saved data if not already set by the ModelGrid
        if isinstance(self.wb, type(None)):
            print('using:', self.w)
            self.wb = self.w[-1,0]
        
        # Set the porosity to the saved aperture if desired
        if use_variable_phi:
            self.phi = self.w
        
        # The following parameters are changed during the simulation but not 
        # saved in the data and are re-calculated: eff_stress, indc1, indc2, 
        # vso 
        self.propogate_fracture()
        self.update_permeability()
        self.update_capillary_pressure()
        self.update_adv_operator()
        self.compute_phases()
        self.ppt_update()

        # Print the initial condition
        print('Simulation results at current timestep is:  ')
        self.print_data(n_rows=self.col)
        
        # Run a simulation
        self.t, self.y, self.header = utf.main_loop(self, self.fate_model, 
            out_dir=out_dir, base_name=base_name, N=N,
            N_save=self.N_save, N_show=self.N_show, print_rows=self.col)

        # Set the simulation data flag to true
        self.sim_data = True


    def copy_timestep(self):
        """
        Copy the present working variables to the base-profile

        Save the current time step by copying the current working variables
        (e.g., pw, T, cm, etc.) to the base-profile variables (e.g., pw_0,
        T_0, cm_0) and perform any other actions needed before executing the
        next time step.

        """
        # Copy the current solution to the base profile variables
        self.pw_0 = np.copy(self.pw)
        self.T_0 = np.copy(self.T)
        self.cm_0 = np.copy(self.cm)
        self.sw_0 = np.copy(self.sw)
        self.sh_0 = np.copy(self.sh)
        self.sg_0 = np.copy(self.sg)
        self.so_0 = np.copy(self.so)
        self.pcgw_0 = np.copy(self.pcgw)
        self.pcow_0 = np.copy(self.pcow)
        self.phi_0 = np.copy(self.phi)
        self.dnw_0 = np.copy(self.dnw)
        self.vsw_0 = np.copy(self.vsw)
        self.dng_0 = np.copy(self.dng)
        self.vsg_0 = np.copy(self.vsg)
        self.dno_0 = np.copy(self.dno)
        self.vso_0 = np.copy(self.vso)
        self.x_g_hc_0 = np.copy(self.x_g_hc)
        self.krw_old = np.copy(self.krw)
        self.krg_old = np.copy(self.krg)
        self.kro_old = np.copy(self.kro)
        self.kx_old = np.copy(self.kx)
        self.ky_old = np.copy(self.ky)
        self.indc1_old = np.copy(self.indc1)
        self.indc2_old = np.copy(self.indc2)
        self.lambda_r_old = np.copy(self.lambda_r)
        self.cnstx_old = np.copy(self.cnstx)
        self.cnsty_old = np.copy(self.cnsty)


    def ppt_update(self):
        """
        Update the model properties with the present solution

        Update the model derived variables using the present solution for the
        model state space.  The derived variables includes the dissolved
        methane concentration in the pore water, the density and viscosity of
        brine, and density and viscosity of gas, and the relative permeability
        of the water and gas.

        """
        # Compute the properties at each grid cell
        for i in range(self.col):
            for j in range(self.row):

                # Compute the dissolved methane concentration if more thane 
                # one phase is present
                if self.indc2[i, j] > 1.:
                    self.cm[i, j] = self.fluids.methane_solubility(
                        self.pw[i, j] / 1.e6, self.T[i, j], 
                        self.cl[i, j] / MSALT / (1. - self.cl[i, j]))

                # Check if there is negative dissolved methane concentration
                if self.cm[i, j] < 0:
                    self.cm[i, j] = 0

                # Compute the brine density
                self.dnw[i, j] = self.fluids.brine_density(
                    self.pw[i, j], self.T[i, j], self.cl[i, j], self.cm[i, j])

                # Compute the brine viscosity
                self.vsw[i, j] = self.fluids.brine_viscosity(self.pw[i, j],
                    self.T[i, j], self.cl[i, j])

                # Compute the gas and oil density
                temp_eos = self.fluids.oil_density(
                    self.mf_i[i,:] * (self.sg[i,j] + self.so[i,j]),
                    self.pw[i, j], 
                    self.T[i, j], 
                    self.cl[i, j])
                self.dng[i, j] = temp_eos[0]
                self.dno[i, j] = temp_eos[1]
                self.x_g_hc[i, j] = temp_eos[2]

                # Compute the gas and oil viscosity
                self.vsg[i, j], self.vso[i, j] = self.fluids.oil_viscosity(
                    self.mf_i[i,:] * (self.sg[i,j] + self.so[i,j]),
                    self.pw[i, j], 
                    self.T[i, j], 
                    self.cl[i, j])
                
        # Update the relative permeability of water, gas and oil
        self.update_relative_perm_all()


    def reset_timestep(self, phase_shift=True):
        """
        Copy to the base-profile to the present working variables

        If an iteration of the solver fails and we need to restart the
        time-step, then we need to copy the initial conditions from the
        base profile to the working variables.  This is the opposite
        procedure to the save_timestep() method.

        Parameters
        ----------
        phase_shift : bool
            If we are re-starting with new phase choices, then we do not want
            to go back to the phases we started with (e.g., indc1_old and
            indc2_old).  However, if we are reducing the time step and trying
            again from scratch, we should reset these parameters.  If
            `phase_shift` is True, these parameters are not reset.

        """
        # Copy the base profile variables to the current solution
        self.pw = np.copy(self.pw_0)
        self.T = np.copy(self.T_0)
        self.cm = np.copy(self.cm_0)
        self.cl = np.copy(self.cl_0)
        self.sw = np.copy(self.sw_0)
        self.sh = np.copy(self.sh_0)
        self.sg = np.copy(self.sg_0)
        self.so = np.copy(self.so_0)
        self.pcgw = np.copy(self.pcgw_0)
        self.pcow = np.copy(self.pcow_0)
        self.phi = np.copy(self.phi_0)
        self.dnw = np.copy(self.dnw_0)
        self.vsw = np.copy(self.vsw_0)
        self.dng = np.copy(self.dng_0)
        self.vsg = np.copy(self.vsg_0)
        self.dno = np.copy(self.dno_0)
        self.vso = np.copy(self.vso_0)
        self.x_g_hc = np.copy(self.x_g_hc_0)
        self.krw = np.copy(self.krw_old)
        self.krg = np.copy(self.krg_old)
        self.kro = np.copy(self.kro_old)
        self.kx = np.copy(self.kx_old)
        self.ky = np.copy(self.ky_old)
        self.lambda_r = np.copy(self.lambda_r_old)
        self.cnstx = np.copy(self.cnstx_old)
        self.cnsty = np.copy(self.cnsty_old)

        # Copy the indc1 and indc2 parameters if needed
        if not phase_shift:
            self.indc1 = np.copy(self.indc1_old)
            self.indc2 = np.copy(self.indc2_old)


    def phase_shift(self):
        """
        Check whether the actual phases present match the phase flags

        Check whether the phases present in the current solution set are
        consistent with the indc1 and indc2 flags.  If not, reset the flags
        to their correct values and return go_back = True.

        Phase transition: 1 -> 2 -> 3, 3 -> 2 (when sg<0 or sh <0), 3 -> 1 
        (when sg<0 and sh<0)

        Returns
        -------
        go_back : bool
            Flag indicating whether any of the phase flags have been
            reset.  If True, then the Newton-Raphson search should start
            from the previous saved time step and try again.

        """
        # Set go_back flag to false
        go_back = False

        # Check for phase changes
        for i in range(self.col):
            for j in range(self.row):
                if self.indc2[i, j] == 2:
                    # Reset to 3...this is not a phase change
                    self.indc2[i, j] = 3

                if self.indc2[i, j] == 1:
                    if (self.cm[i, j]) > self.fluids.methane_solubility(
                        self.pw[i, j] / 1.e6, self.T[i, j], 
                        self.cl[i, j] / MSALT / (1. - self.cl[i, j])):
                        # Methane should evolve from the dissolved phase to 
                        # either oil, or gas or hydrate phase
                        self.indc2[i, j] = 2
                        go_back = True
                
                elif (self.sg[i, j] <= 0) and (self.sh[i, j] <= 0) and \
                    (self.so[i, j] <= 0):
                    # All petroleum phases should disappear
                    self.indc2[i, j] = 1
                    go_back = True
                
        return go_back


    def propogate_fracture(self):
        """
        Propagate the fracture based on the stress profile

        During an unsteady simulation, this method computes the total fracture
        propagation by comparing the effective stress to the available
        stresses.

        """
        # Update the effective stress
        self.eff_stress = self.total_stress - self.pw

        # Check for fractures at the bottom of the model
        for j in range(self.row):
            if self.pw[-1, j] > self.total_stress[-1, j] + \
                self.Pcr[-1, j]:
                self.fracture_index[-1, j] = 1

        # fracture propagates to shallow depth
        for i in range(self.col - 1):
            for j in range(self.row):
                if ((self.pw[i, j] > self.total_stress[i, j] + 
                    self.Pcr[i, j]) or (self.pw[i + 1, j] > 
                    self.total_stress[i, j] + self.Pcr[i, j])):
                    
                    self.fracture_index[i, j] = 1

    def check_unsteady(self):
        """
        Check whether the present solution is unsteady

        Compare the present solution to the solution stored in the
        `_0`-variables and return `True` if the solution appears to still be
        unsteady; otherwise, return `False`.

        """
        # Initialize a matrix to store all the changes
        delta_y = np.zeros((self.col, 19))

        delta = np.zeros((self.col, self.row))

        def get_change(v, v0):
            """
            docstring for get_change

            """
            for i in range(self.col):
                for j in range(self.row):
                    if v0[i, j] == 0.:
                        if v[i, j] == 0.:
                            delta[i, j] = 0.
                        else:
                            delta[i, j] = np.abs((v[i, j] - v0[i, j]) / \
                                v[i, j])
                    else:
                        delta[i, j] = np.abs((v[i, j] - v0[i, j]) / v0[i, j])
            return delta[:, 0]

        # Compute the relative changes
        delta_y[:, 0] = get_change(self.pw, self.pw_0)
        delta_y[:, 1] = get_change(self.T, self.T_0)
        delta_y[:, 2] = get_change(self.cm, self.cm_0)
        delta_y[:, 3] = get_change(self.sw, self.sw_0)
        delta_y[:, 4] = get_change(self.so, self.so_0)
        delta_y[:, 5] = get_change(self.sg, self.sg_0)
        delta_y[:, 6] = get_change(self.pcgw, self.pcgw_0)
        delta_y[:, 7] = get_change(self.phi, self.phi_0)
        delta_y[:, 8] = get_change(self.dnw, self.dnw_0)
        delta_y[:, 9] = get_change(self.vsw, self.vsw_0)
        delta_y[:, 10] = get_change(self.dng, self.dng_0)
        delta_y[:, 11] = get_change(self.vsg, self.vsg_0)
        delta_y[:, 12] = get_change(self.krw, self.krw_old)
        delta_y[:, 13] = get_change(self.krg, self.krg_old)
        delta_y[:, 14] = get_change(self.kx, self.kx_old)
        delta_y[:, 15] = get_change(self.ky, self.ky_old)
        delta_y[:, 16] = get_change(self.lambda_r, self.lambda_r_old)
        delta_y[:, 17] = get_change(self.cnstx, self.cnstx_old)
        delta_y[:, 18] = get_change(self.cnsty, self.cnsty_old)

        # Max relative change
        dy = np.max(np.max(delta_y))
        idx = np.where(delta_y == dy)

        return dy, idx


    def clean_solution(self):
        """
        Fix any problems in the current model solution

        The numerical solution solves the conservation of mass via non-linear
        root finding so that even when a very low model residual is obtained,
        some errors could occur.  For example, variables that should be zero
        could be non-zero or negative.  This method removes all unexpected
        behavior from the present model solution

        """
        # The present model is for oil and water with no gas...hydrate cannot
        # form
        for i in range(self.col):
            for j in range(self.row):
                self.sh[i, j] = 0.

        # Consider making sure everything is positive that should be...but
        # not now...


    def print_data(self, n_rows):
        """
        Print to the screen a section of data from the present solution

        Print selected variables to the screen in the form as a table with
        the given number of rows.

        """
        # Make sure there are enough rows of data to print
        if n_rows > self.col:
            n_rows = self.col

        # Create an output array
        header = '    Depth (km) | T (deg C) | Pw (MPa) | Pc (MPa) | '
        header += 'Frac (--) | Ap (um) | Sw (--) | Sg (--) | So (--) | '
        header += 'Cl (wt.%) | Cm (wt.%)| dno (kg/m^3) | dng (kg/m^3) | kx_oil (Darcy) |  INDC2  |\n'
        header += '    -----------|-----------|----------|----------|-'
        header += '----------|---------|---------|---------|---------|-'
        header += '----------|----------|--------------|--------------|--------------|----------|'
        outdata = []
        outrows = np.floor(np.linspace(0, self.col - 1, num=n_rows,
                                       endpoint=True))
        for i in outrows:
            i = int(i)
            outdata.append('    %11.2g %11.3g %11.4g %9.2g ' %
                           ((self.dpth[i, 0] - self.seafloor) / 1.e3, 
                           self.T[i, 0], self.pw[i, 0] / 1.e6, 
                           self.pcgw[i, 0] / 1.e6))
            outdata.append('%11.1g %9.3g %9.4g %9.4g %9.4g ' %
                           (self.fracture_index[i, 0], self.w[i, 0] * 1.e6, 
                           self.sw[i, 0], self.sg[i, 0], self.so[i, 0]))
            outdata.append('%11.3g %10.3g' %
                           (self.cl[i, 0] * 100, self.cm[i, 0] * 100))
            outdata.append('%14.3g %13.3g  %14.3g %11.1g\n' %
                           (self.dno[i, 0], self.dng[i, 0], 
                           self.kx[i, 0] * 1e12, self.indc2[i, 0]))
        print(''.join(header))
        print(''.join(outdata))


    def extract_solution(self):
        """
        Create a matrix of data from the present solution for saving

        Extract a matrix of data with depth on the row-axis in the first
        column and containing the present model solution.  These are the
        data that would normally be saved to preserve a model solution.

        Returns
        -------
        header : str
            A string containing the header information
        data : list
            A two-dimensional list of data

        """
        header = 'UT Fracture Model Output\n\n'
        header += 'Simulation boundary conditions were:\n\n'
        header += '    qw, (kg/m^2/yr) = %g\n' % (self.qw)
        header += '    qg, (kg/m^2/yr) = %g\n' % (self.qg)
        header += '    qo, (kg/m^2/yr) = %g\n' % (self.qo)
        header += '        qt, (W/m^2) = %g\n' % (self.qt)
        header += '        curr_t, (s) = %g\n\n' % (self.curr_t)
        header += 'Data are organized in columns, with each column\n'
        header += 'defined as follows:\n\n'
        out_names = ['depth below seafloor (km)', 'temperature (deg C)',
                     'pore water pressure (Mpa)',
                     'gas-water capillary pressure (Mpa)',
                     'fracture presence:  1-yes, 2-no',
                     'fracture aperture (um)',
                     'water saturation fraction (--)',
                     'gas saturation fraction (--)',
                     'oil saturation fraction (--)',
                     'brine salt concentration (kg/kg)',
                     'dissolved methane concentration (kg/kg)',
                     'oil-water capillary pressure (MPa)',
                     'intrinsic permeability (m2)',
                     'effective water permeability (m2)',
                     'effective gas permeability (m2)',
                     'effective oil permeability (m2)',
                     'brine density (kg/m3)',
                     'gas density (kg/m3)',
                     'oil density (kg/m3)',
                     'gas mass fraction in hydrocarbon (-)',
                     'twx', 'twx1', 'tgx', 'tgx1', 'tox', 'tox1', 'q_sink']
        for i in range(len(out_names)):
            header += '    Col %2.2d = %s\n' % (i, out_names[i])
        data = []
        for i in range(self.col):
            data.append([(self.dpth[i, 0] - self.seafloor) / 1.e3,
                self.T[i, 0], self.pw[i, 0] / 1.e6, self.pcgw[i, 0] / 1.e6,
                self.fracture_index[i, 0], self.w[i, 0] * 1.e6, self.sw[i, 0],
                self.sg[i, 0], self.so[i, 0], self.cl[i, 0], self.cm[i, 0],
                self.pcow[i, 0] / 1.e6, self.kx[i, 0], self.krw[i, 0], 
                self.krg[i, 0], self.kro[i, 0], self.dnw[i, 0], 
                self.dng[i, 0], self.dno[i, 0], self.x_g_hc[i, 0], 
                self.twx[i, 0], self.twx1[i, 0], self.tgx[i, 0], 
                self.tgx1[i, 0], self.tox[i, 0], self.tox1[i, 0], 
                self.q_sink[i,0]])

        return header, data
    
    
    def to_fate_model(self):
        
        header = 'UT Fracture Model Output from the Three-Phase Model\n'
        header += 'UT Fracture Model\n\n'
        
        header += 'Seafloor = %g m\n' % (self.seafloor)
        header += 'Simulated fracture length = %g m\n' % (self.dy[0,0])
        
        header += 'Oil initial density = %g kg/m^3\n\n' % \
            (self.dno[-1,0])
        
        header += 'Each column of data is as follows:\n\n'
        
        # Calculate the pore velocities
        pore_water, pore_oil, pore_gas = self.calc_pore_velocity()

        # Create empty matrix to store daa
        out_matrix = np.zeros((self.col, 14))

        
        header += 'Col 00: Depth below seafloor (m)\n'
        out_matrix[:, 0] = self.dpth[:,0] - self.seafloor
        
        header += 'Col 01: Temperature (deg C)\n'
        out_matrix[:, 1] = self.T[:,0] 
        
        header += 'Col 02: Salinity (ppt)\n'
        out_matrix[:, 2] = self.cl[:,0]
        
        header += 'Col 03: Pore water pressure (MPa)\n'
        out_matrix[:, 3] = self.pw[:,0] / 1.e6
        
        header += 'Col 04: Oil pressure (MPa)\n'
        out_matrix[:, 4] = ( self.pw[:,0] + self.pcow[:,0]  ) / 1.e6
        
        header += 'Col 05: Gas pressure (MPa)\n'
        out_matrix[:, 5] = ( self.pw[:,0] + self.pcgw[:,0]  ) / 1.e6
        
        header += 'Col 06: Water velocity (m/s)\n'
        out_matrix[:, 6] = pore_water[:, 0]

        header += 'Col 07: Oil velocity (m/s)\n'
        out_matrix[:, 7] = pore_oil[:, 0]
        
        header += 'Col 08: Gas velocity (m/s)\n'
        out_matrix[:, 8] = pore_gas[:, 0]
        
        header += 'Col 09: Aperture (um)\n'
        out_matrix[:, 9] = self.w[:,0] * 1.e6
        
        header += 'Col 10: Aperture filled by oil (um)\n' 
        # The saturations at the seabed are zero...set to one cell below
        # the seabed
        out_matrix[0,10] = self.w[1,0] * self.so[1,0] * 1.e6
        out_matrix[1:,10] = self.w[1:,0]  * self.so[1:,0] * 1.e6
        
        header += 'Col 11: Aperture filled by gas (um)\n'
        out_matrix[0,11] = self.w[1,0] * self.sg[1,0] * 1.e6
        out_matrix[1:,11] = self.w[1:,0]  * self.sg[1:,0] * 1.e6
        
        header += 'Col 12: Oil density (kg/m^3)\n'
        out_matrix[:, 12] = self.dno[:,0]
        
        header += 'Col 13: Gas density (kg/m^3)\n'
        out_matrix[:, 13] = self.dng[:,0]
        
        return (header, out_matrix)
    
    def calc_pore_velocity(self):
        
        A = self.dy[0, 0] * self.dz[0, 0]
        A_bottom = self.wb * self.dy[-1,0] 
        
       # Bulk volumetric flux, or Darcy's flux in m3/m2/sec
        qw_adv = np.zeros((self.col, 1))
        qg_adv = np.zeros((self.col, 1))
        qo_adv = np.zeros((self.col, 1))

        qw_adv[0:-1, 0] = (self.twx[0:-1, 0] * (self.pw[1:self.col, 0] - 
                             self.pw[0:-1, 0]) -  self.twx1[0:-1, 0] * \
                           (self.dpth[1:self.col, 0] - self.dpth[0:-1, 0])) / A
            
        qw_adv[-1, 0] = self.qw * A_bottom / (86400 * 365) / \
            self.dnw[-1, 0] / A

        qg_adv[0:-1, 0] = (self.tgx[0:-1, 0] * (self.pw[1:self.col, 0] - 
                        self.pw[0:-1, 0]) + self.tgx[0:-1, 0] * \
                           (self.pcgw[1:self.col, 0] - self.pcgw[0:-1, 0]) - \
                             self.tgx1[0:-1, 0] * (self.dpth[1:self.col, 0] - 
                                                   self.dpth[0:-1, 0])) / A
        if self.dng[-1, 0] > 0:
            qg_adv[-1, 0] = self.qg * A_bottom / (86400 * 365) / \
                self.dng[-1, 0] / A

        qo_adv[0:-1, 0] = (self.tox[0:-1, 0] * (self.pw[1:self.col, 0] - 
            self.pw[0:-1, 0]) + self.tox[0:-1, 0] * (self.pcow[1:self.col, 0] 
            - self.pcow[0:-1, 0]) - self.tox1[0:-1, 0] * \
            (self.dpth[1:self.col, 0] - self.dpth[0:-1, 0])) / A
        qo_adv[-1, 0] = self.qo * A_bottom / (86400 * 365) / \
            self.dno[-1, 0] / A

        # Pore velocity in m/sec
        pore_water = qw_adv * A / (self.w * self.dy * self.sw)

        pore_oil = np.zeros((self.col, 1))
        for i in range(self.col):
            if self.so[i, 0] > 0:
                pore_oil[i, 0] = qo_adv[i, 0] * A / (self.w[i, 0] * 
                    self.dy[i, 0] * self.so[i, 0])

        pore_gas = np.zeros((self.col, 1))
        for i in range(self.col):
            if self.sg[i, 0] > 0:
                pore_gas[i, 0] = qg_adv[i, 0] * A / (self.w[i, 0] * 
                    self.dy[i, 0] * self.sg[i, 0])
        
        # These calculations give a velocity of zero in the first 
        # cell at the seabed...set to the first cell below the seabed
        pore_water[0,0] = pore_water[1,0]
        pore_oil[0,0] = pore_oil[1,0]
        pore_gas[0,0] = pore_gas[1,0]
        
        return (pore_water, pore_oil, pore_gas)
 
    
    def from_fate_model(self, header, data):
        """
        Receive fate model results
        
        Get the model results from the fate model in a matrix of data.  This 
        method populates the fate model parameters.

        Parameters 
        ----------
        header : str
            String describing each column of `data`
        data : ndarray
            Array of fate model results
        
        Notes
        -----
        The fates model output data are organized as follows:
            
            - Depth below the seafloor (m)
            - Total petroleum sink flux at each grid cell (kg/s)
            - Total petroleum flow rate at each grid cell (kg/s)
            - Flow rates (kg/s) of each component of the petroleum mixture
            
        """
        if self.curr_timestep > self.N_pre_qsink:
            # Only include dissolution if the current time step is beyond
            # the N_pre_qsink phase
            
            if self.curr_timestep <= self.N_qsink_phase:
                # Phase in the dissolution mass flux until the current 
                # timestep exceeds N_qsink_phase
                dq = 1. - (self.N_qsink_phase - self.curr_timestep) / \
                    (self.N_qsink_phase - self.N_pre_qsink)
                print(' -> Phasing in dissolution mass flux:  %g\n' % 
                    (dq))
            else:
                # We should be using the full dissolution loss
                print(' -> Dissolution mass flux 100 percent.\n')
                dq = 1.
        else:
            # Do not include dissolution losses yet...model is adjusting
            # to non-uniform petroleum composition
            print(' -> Dissolution mass flux suppressed:  %d, %d\n' % 
                (self.curr_timestep, self.N_pre_qsink))
            dq = 0.
        
        # Compute the dissolution losses        
        self.q_sink[:,0] = data[:,1] / self.vb[:,0] * dq
        
        # Update the total mass flow rate in each cell
        self.mp_total[:,0] = self.mp_total[:,0] * (1. - dq) + \
            data[:,2] * dq
        
        # Update the composition as an array of mass fractions at each
        # grid point
        for i in range(self.col):
            self.mf_i[i,:] = self.mf_i[i,:] * (1. - dq) + \
                data[i,3:] * dq
        

    def save_data(self, fname, t=-999):
        """
        Save the present model solution

        Use the `data_matrix` method to obtain a snapshot of the data and
        the header information, then pass this to `np.savetxt()` to save
        the data.  Note, this will only be the present model solution, not
        a time series of solution data.

        Parameters
        ----------
        fname : str
            File name to save the data file
        t : float, default=-999
            Time associated with the present solution.  This data is appended
            to the header data.  The -999 flag means that the data were saved
            independent of a model simulation and are not associated with any
            particular time step (e.g., when testing input files for
            reasonable initial conditions.)

        """
        # Get the present data
        header, data = self.extract_solution()

        # Add the time information to the header
        header += '\nData correspond to model simulation time %g (hrs)' \
            % (t / 3600.)

        # Format the data as an array
        data = np.array(data)

        # Save the data to the given file
        np.savetxt(fname, data, header=header)
    
    def save_grid(self, grid_file, oil_data_file, sol_data_file):
        """
        Save all of the parameters necessary to recreate the `ModelGrid`
        
        Save the input parameters necessary to recreate the `ModelGrid` using
        a new call to `ModelGrid`.
        
        Parameters
        ----------
        grid_file : str
            A file name and optional absolute or relative file path to the
            data file to write
        oil_data_file : str
            An absolute path and file name for the location of the oil 
            property data that was used.  If you want an auto-load to work,
            you must use an absolute path; if you simply want a record of what 
            was used, the filename will suffice.  This parameter will be 
            written in the `oil_data_file` field of the output dictionary.
        sol_data_file : str
            An absolute path and file name for the location of the oil 
            solubility data that was used.  If you want an auto-load to work,
            you must use an absolute path; if you simply want a record of what 
            was used, the filename will suffice.  This parameter will be 
            written in the `oil_data_file` field of the output dictionary.
        
        Returns
        -------
        grid_data : dict
            A dictionary of parameter values needed to recreate the grid
        
        Notes
        -----
        This method write the data file in `yaml` format.  It converts all
        arrays to lists.  For profile data, we write one data point for
        each parameter in the profile at each grid point in the existing
        model grid.
        
        """
        # Create an empty dictionary to hold the input parameters
        # Create an empty dictionary to hold the input parameters
        grid_data = {}

        # List the constant input parameters
        grid_data['seafloor'] = float(self.seafloor)
        grid_data['slope'] = float(self.slope)
        grid_data['row'] = int(self.row)
        grid_data['col'] = int(self.col)
        grid_data['dx_0'] = float(self.dx_0)
        grid_data['dy_0'] = float(self.dy_0)
        grid_data['dz_0'] = float(self.dz_0)
        grid_data['rock_type'] = int(self.rock_type)
        grid_data['mass_frac'] = self.mass_frac.tolist()
        grid_data['surf_T'] = float(self.surf_T)
        grid_data['Tgrad'] = float(self.Tgrad)
        grid_data['T_res'] = float(self.T_res)
        grid_data['S_bkg'] = float(self.S_bkg)
        grid_data['S_res'] = float(self.S_res)
        grid_data['C_frac_0'] = float(self.C_frac_0)
        grid_data['Pcr_0'] = float(self.Pcr_0)

        # Handle the rock object
        grid_data['rock.bulk_density'] = self.rock.bulk_density

        # Handle the fracture object
        grid_data['fracture.w0'] = float(self.fracture.w0)
        grid_data['fracture.tortuosity'] = float(self.fracture.tortuosity)

        # Handle the fluids object
        grid_data['fluid.composition'] = self.fluids.composition
        grid_data['oil_data_file'] = oil_data_file
        grid_data['sol_data_file'] = sol_data_file

        # Handle the profile
        if isinstance(self.profile, type(None)):
            # There is no profile...record the fact
            grid_data['profile'] = False
    
        else:
            # There is a profile, create a grid to capture data and store data
            # on the grid
            grid_data['profile'] = True
            grid_data['profile.ztsp_names'] = self.profile.ztsp
            # Units will automatically be in TAMOC units    
            grid_data['profile.ztsp_units'] = ['m', 'K', 'kg/kg', 'Pa']
            grid_data['profile.chem_names'] = self.profile.chem_names
            grid_data['profile.chem_units'] = self.profile.chem_units
            grid_data['profile.nchems'] = self.profile.nchems
            zpr = self.dpth.flatten()
            grid_data['profile.z'] = zpr.tolist()
            grid_data['profile.temperature'] = self.profile.get_values(zpr,
                'temperature').flatten().tolist()
            grid_data['profile.salinity'] = self.profile.get_values(zpr,
                'salinity').flatten().tolist()
            grid_data['profile.hydrstat_pressure'] = \
                self.profile.get_values(zpr,
                'hydrstat_pressure').flatten().tolist()
            for parm in self.profile.chem_names:
                grid_data['profile.%s' % parm] = self.profile.get_values(zpr,
                parm).flatten().tolist()
            grid_data['profile.chem_names'] = self.profile.chem_names

        # Save out the model porosity to make sure it is set correctly
        grid_data['phi_0'] = self.phi_0.flatten().tolist()
        grid_data['phi'] = self.phi.flatten().tolist()
        
        # Write these data to a text file in yaml format
        import yaml
        with open(grid_file, 'w') as outfile:
            yaml.dump(grid_data, outfile, default_flow_style=False)
        
        return grid_data


    def plot_profiles(self, fig, clf):
        """
        Plot the unsteady profiles that are in the simulation database

        """
        # Determine the data range
        nt = len(self.t)

        # Set up some figure sizing
        width = 8
        height = 8

        # Set up the figure for plotting
        plt.figure(fig, figsize=(width, height))
        if clf:
            plt.clf()

        # Plot each time step
        k_final = False
        for i in range(nt):
            # Only invert the y-axis once
            if i == 0:
                invert = True
            else:
                invert = False
                
            # Determine when we plot the last time step
            if i == nt - 1:
                k_final = True
                
            # Create the plot
            self.plot_profile(fig, i, invert, False, k_final)

        # Add a legend
        ax = plt.subplot(231)
        ax.legend()

        # Display the figure
        plt.tight_layout()
        plt.show()


    def plot_profile(self, fig, iter, invert=True, clear=True, 
        k_final=False):
        """
        Plot one of the profiles in the simulation database

        """
        # Get the data for this time step
        A = np.array(self.y[iter])
        m,n = A.shape
        
        # Make sure the aperture is zero if the fracture is not open
        for i in range(m-1):
            if self.fracture_index[i,0] == 0:
                A[i,5] = 0.
        
        # Grab the right figure
        plt.figure(fig)

        # Clear if we are starting over
        if clear:
            plt.clf()

        # Set the default set of profiles to plot
        names = ['Pressure, (MPa)', 'Temperature, (deg C)', 'Aperture, (um)',
                 'Water fraction, (--)', 'Gas fraction, (--)',
                 'Oil fraction, (--)']
        indices = [2, 1, 5, 6, 7, 8]
        win_num = [1, 2, 3, 4, 5, 6]
        
        # Determine the line width
        if k_final:
            lw = 3
        else:
            lw = 1
        # Plot one time step
        for j in indices:
            window = int('23%1.1d' % (win_num[indices.index(j)]))
            ax = plt.subplot(window)
            ax.plot(A[:, j], A[:, 0], linewidth=lw, label=str(iter))
            ax.set_xlabel(names[indices.index(j)])
            ax.set_ylabel('Depth, (km)')
            if invert:
                yvals = ax.get_ylim()
                if yvals[0] < yvals[1]:
                    ax.invert_yaxis()

        # Display the figure
        plt.tight_layout()
        plt.show()

    def plot_state_variables(self, fig, clear_fig=True):
        """
        Plot the simulation results for the last time step
        
        Plot the same set of model results as would be plotted for the 
        Siahaan model.  These results are all plotted for the last time step
        computed by the model.
        
        Profiles are plotted as a function of depth for the model state
        variables of pore water pressure, total petroleum pressure, fracture
        width, and water and petroleum saturations. The background hydrostatic
        pressure and rock total least principal stresses are also plotted for
        context.
        
        Parameters
        ----------
        fig : int
            Initial figure number to use for the plots.  This function
            create three successive plots
        clear_fig : bool
            Flag indicating whether or not to clear the figures before
            plotting.
        
        """
        # Make sure depth is increasing in plots
        def increasing_depth(ax):
            """
            Invert the y-axis as needed
            
            """
            yvals = ax.get_ylim()
            if yvals[0] < yvals[1]:
                ax.invert_yaxis()
            
        # Open a figure for plotting pressures
        plt.figure(fig)
        if clear_fig:
            plt.clf()
        
        # Get the hydrostatic pressure and Shmin profiles
        ph = self.hydrstat_pressure
        Shmin = self.total_stress
        
        # Get the volume flux of petroleum at the seabed
        qg_0 = self.qg / (86400. * 365.) / self.dng[0,0]
        qo_0 = self.qo / (86400. * 365.) / self.dno[0,0]
        qw_0 = self.qw / (86400. * 365.) / self.dnw[0,0]
        
        # Plot the pressures
        plt.plot(ph, self.dpth[:,0], '-', label='Hydrostatic pressure')
        plt.plot(Shmin, self.dpth[:,0], '-', label='Least principal stress')
        plt.plot(self.pw[:,0], self.dpth[:,0], '.-', 
            label='Pore water pressure; qw_0 = %g m/s' % (qw_0))
        plt.plot(self.pw[:,0] + self.pcgw[:,0], self.dpth[:,0], '.-', 
            label='Total gas pressure; qg_0 = %g m/s' % (qg_0))
        plt.plot(self.pw[:,0] + self.pcow[:,0], self.dpth[:,0], '.-',
            label='Total oil pressure; qo_0 = %g m/s' % (qo_0))
        plt.legend()
        plt.xlabel('Pressure, Pa')
        plt.ylabel('Depth, m')
                
        # Finalize the plot
        increasing_depth(plt.gca())
        plt.show()
        fig += 1
        
        # Plot the saturations
        plt.figure(fig)
        if clear_fig:
            plt.clf()
            
        plt.plot(self.sw[:,0], self.dpth[:,0], '.-', label='Water saturation')
        plt.plot((self.sg[:,0]), self.dpth[:,0], '.-', label='Gas saturation')
        plt.plot(self.so[:,0], self.dpth[:,0], '.-', label='Oil saturation')
        ymin, ymax = plt.ylim()
        plt.plot([self.fluids.swr, self.fluids.swr], [ymin, ymax], 'b:',
            label='S_w,irr')
        plt.plot([self.fluids.sgr, self.fluids.sgr], [ymin, ymax], 'g:',
            label='S_g,irr')
        plt.plot([self.fluids.sor, self.fluids.sor], [ymin, ymax], 'm:',
            label='S_o,irr')
        plt.xlabel('Saturation, --') 
        plt.ylabel('Depth, m')
        increasing_depth(plt.gca())
        plt.legend()
        plt.show()
        fig += 1
        
        # Plot fracture width
        plt.figure(fig)
        if clear_fig:
            plt.clf()
        
        plt.plot(self.w[:,0] * 1.e6, self.dpth[:,0], '.-', 
            label='Fracture width')
        plt.xlabel('Fracture width, um')
        plt.ylabel('Depth, m')
        increasing_depth(plt.gca())
        plt.legend()
        plt.show()
        fig += 1
        
        # Plot the relative permeabilities
        plt.figure(fig)
        if clear_fig:
            plt.clf()
        
        # Compute the relative permeabilities
        ax = plt.subplot(211)
        ax.plot(self.krw[:,0], self.dpth[:,0], '.-', 
            label='Water relative permeability')
        ax.plot(self.krg[:,0], self.dpth[:,0], '.-', 
            label='Gas relative permeability')
        ax.plot(self.kro[:,0], self.dpth[:,0], '.-', 
            label='Oil relative permeability')
        ax.set_xlabel('Relative permeability, --')
        ax.set_ylabel('Depth, m')
        increasing_depth(ax)
        plt.legend()
        
        ax = plt.subplot(212)
        ax.plot(self.krw[:,0], self.krg[:,0], '.-', label='Gas')
        ax.plot(self.krw[:,0], self.kro[:,0], '.-', label='Oil')
        ax.plot(self.krw[0,0], self.krg[0,0], 'o')
        ax.plot(self.krw[0,0], self.kro[0,0], 'o')
        ax.set_xlabel('Water relative permeability, --')
        ax.set_ylabel('Petroleum relative permeability, --')
        plt.legend()
        plt.show()
        fig += 1
        
        # Plot the water and petroleum mass fluxes
        plt.figure(fig)
        if clear_fig:
            plt.clf()
        
        # Calculate the mass fluxes
        uw, uo, ug = self.calc_pore_velocity()
        md_w = self.dnw[:,0] * uw[:,0] * (self.w[:,0] * self.sw[:,0]) * \
            self.dy[:,0]
        md_g = self.dng[:,0] * ug[:,0] * (self.w[:,0] * self.sg[:,0]) * \
            self.dy[:,0]
        md_o = self.dno[:,0] * uo[:,0] * (self.w[:,0] * self.so[:,0]) * \
            self.dy[:,0]

        ax = plt.subplot(121)
        ax.plot(md_g, self.dpth[:,0], '.-', 
            label='Petroleum gas')
        ax.plot(md_o, self.dpth[:,0], '.-', 
            label='Petroleum liquid')
        plt.xlabel('Mass flow rate, kg/s')
        plt.ylabel('Depth, m')
        increasing_depth(ax)
        plt.legend()
        
        ax = plt.subplot(122)
        ax.plot(md_w, self.dpth[:,0], '.-', label='Water')
        plt.xlabel('Mass flow rate, kg/s')
        plt.ylabel('Depth, m')
        increasing_depth(ax)
        plt.legend()
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    # Initialize a simulation
    rock = Lithology()
    fluids = SeepFluids()
    fracture = Fracture()
    
    # Input to ModelGrid: seafloor, slope, row, col, dx_0, dy_0, dz_0, rock, rock_type, fluids, fracture, surf_T, Tgrad, T_res, S_bkg, S_res
    grid = ModelGrid(2000., 0., 1, 41, 20., 1., 1., rock, 1, fluids, 
        fracture, 4.33, 0.0327125, 30.5, 0.035, 0.035)
    
    # water, oil and gas bottom mass flux in kg/m2/year, Geothermal heat flux in W/m2
    qw = 0.
    qo = 4. / 3. * np.pi * (3.5e-3) ** 3 * 33. * 60. * 24 * 365 * 852 / \
        (np.pi * 0.001 ** 2)
    qg = 0
    qt = 40.1e-3

   # grid.simulate(qw, qg, qo, qt, curr_t=0., dt_ini=10., N_save=30, N_show=30, N=10000)

    # We are simulating forward from a previously saved simulation results at current_time and current_timestep
    # in filename
    
    current_time = 3.97965e+289  * 3600           # in seconds
    current_timestep = 7350
    file_name = './output/ut_model_iter_007350.dat'
    grid.re_simulate(qw, qg, qo, qt, load_file_dir=file_name, 
        curr_t=current_time, curr_timestep=current_timestep,
        dt_ini=60*30., N_save=30, N_show=30, N=100000)
    
    grid.plot_profiles(1)
    
