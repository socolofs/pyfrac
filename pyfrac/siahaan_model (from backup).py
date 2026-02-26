"""
siahaan_model.py
----------------
 

"""
# S. Socolofsky, Texas A&M University, August 2024, <socolofs@tamu.edu>

from tamoc import ambient
from pyfrac import ssf, eos_tools

import numpy as np
import matplotlib.pyplot as plt

# Use SI units throughout
G = 9.81    # acceleration of gravity, m/s^2


class FractureRock(object):
    """
    Parameters and properties of fractured rock
    
    Parameters
    ----------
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
        Bulk weight of the rock matrix, Pa/m, used to compute the least 
        principle axial stress of the rock matrix.  This value is ignored if 
        `shmin` is provided in the `profile_data`.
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
    def __init__(self, z_top, z_bot, w0, profile_data=None, profile_names=None,
        s_f=None, m_f=None, beta=0.0203e6, sigma_0=None, Shmin_f=None, E=None, 
        C_frac=1.845e-7, fc=4.65e-5, T0=277.48, Tgrad=0.03, Tz_f=None, 
        S_bkg=35., ph_0=None, phi=1.0, tau=4.16667, Swirr=0.1, Spirr=0., 
        gamma=0.035, theta=np.pi):
          
        super(FractureRock, self).__init__()
        
        # Store the input parameters
        self.z_top = z_top
        self.z_bot = z_bot
        self.w0 = w0
        self.profile_data = profile_data
        self.profile_names = profile_names
        self.s_f = s_f
        self.m_f = m_f
        self.beta = beta
        self.sigma_0 = sigma_0
        self.Shmin_f = Shmin_f
        self.C_frac = C_frac
        self.fc = fc
        self.E = E
        self.T0 = T0
        self.Tgrad = Tgrad
        self.Tz_f = Tz_f
        self.S_bkg = S_bkg
        self.ph_0 = ph_0
        self.phi = phi
        self.tau = tau
        self.Swirr = Swirr
        self.Spirr = Spirr
        self.gamma = gamma
        self.theta = theta
        
        # Create an array of profile data and extract the depth
        if isinstance(self.profile_data, type(None)):
            profile = np.zeros((50,10))
            z = np.linspace(self.z_top, self.z_bot, num=50)
            
        else:
            profile = np.zeros((self.profile_data.shape[0], 10))
            z = self.profile_data[:,0]
        
        # Get the distance along the fracture
        if isinstance(self.s_f, type(None)):
            s = np.copy(z) - z[0]
        else:
            s = self.profile_data[:,self.profile_names.index(self.s_f)]
        
        # Get the fracture slope
        if isinstance(self.m_f, type(None)):
            m = np.ones(z.shape) * np.inf
        else:
            m = self.profile_data[:,self.profile_names.index(self.m_f)]
        
        # Insert distance along the fracture as the primary variable to the
        # data array.  Then, insert depth and slope after place holders for
        # temperature, salinity, and hydrostatic pressure
        profile[:,0] = s
        profile[:,4] = z
        profile[:,5] = m
        
        # Record the limits of the s-coordinate
        self.s_min = s[0]
        self.s_max = s[-1]
        
        # Insert temperature
        if isinstance(self.Tz_f, type(None)):
            # Use linear profile
            Ta = self.T0 + self.Tgrad * (profile[:,4] - self.z_top)
        else:
            # Data are provided in `profile_data`
            Ta = self.profile_data[:,
                self.profile_names.index(self.Tz_f)]
        profile[:,1] = Ta
        
        # Insert salinity
        if not isinstance(self.S_bkg, str):
            # Use constant background concentration
            Sa = self.S_bkg
        else:
            # Data are provided in `profile_data`
            Sa = self.profile_data[:,
                self.profile_names.index(self.S_bkg)]
        profile[:,2] = Sa
        
        # Insert hydrostatic pressure...        
        # First, get the pressure at the seabed
        if isinstance(self.ph_0, type(None)):
            # Compute by integrating the pressure over the water depth
            p_atm = 101325.
            zp = np.linspace(0, z_top, num=250)
            p0 = 101325.
            for i in range(1, len(zp)):
                p0 += eos_tools.seawater_density(273.15 + 10., 35., p0) * \
                    9.81 * (zp[i] - zp[i-1])
        else:
            # Use the input value
            p0 = self.ph_0

        # Integrate the pressure through the rock matrix
        from scipy.interpolate import make_interp_spline
        ts = make_interp_spline(profile[:,4], profile[:,1:3], k=1)
        zp = np.arange(self.z_top, self.z_bot, 50. * 0.3048)
        ph = np.zeros(zp.shape)
        ph[0] = p0
        for i in range(1, len(zp)):
            Ta, Sa = ts(zp[i])
            ph[i] = ph[i-1] + eos_tools.seawater_density(Ta, Sa, ph[i]) * \
                G * (zp[i] - zp[i-1])
        ph_z = make_interp_spline(zp, ph, k=1)
        profile[:,3] = ph_z(profile[:,4])
        
        # Set the profile of Sh_min
        if isinstance(self.Shmin_f, type(None)):
            if isinstance(self.sigma_0, type(None)):
                # Start at hydrostatic pressure
                sigma_0 = ph[0]
            else:
                # Start where user specified
                sigma_0 = self.sigma_0
            # Use linear profile
            shmin = sigma_0 + self.beta * (profile[:,4] - 
                self.z_top)
        else:
            # Data are provided in `profile_data`
            shmin = self.profile_data[:,
                self.profile_names.index(self.Shmin_f)]
        profile[:,6] = shmin
        
        # Ensure ph_0 is not above sigma_0
        if profile[0,3] > profile[0,6]:
            profile[:,3] = profile[:,3] + (profile[0,6] - profile[0,3])
        
        # Insert E
        if isinstance(self.E, type(None)):
            # C_frac is provided instead of E
            if isinstance(self.C_frac, float):
                E = 1. / (self.C_frac * self.fc)
            else:
                E = 1. / (self.profile_data[:,
                    self.profile_names.index(self.C_frac)] * self.fc)
        elif isinstance(self.E, float):
            E = self.E
        else:
            E = self.profile_data[:,
                self.profile_names.index(self.E)]
        profile[:,7] = E
        
        # Initialize x- and y-coorindates of fracture to zero
        profile[:,8] = 0.   
        profile[:,9] = 0.
        
        # Replace x- and y-coordinate data if they exist
        if not isinstance(self.profile_names, type(None)):
            # Profile data exists
            if 'x' in profile_names:
                # We have data for x-coordinates
                profile[:,8] = np.copy(self.profile_data[:,
                    self.profile_names.index('x')])        
            if 'y' in profile_names:
                # We have data for y-coordinates
                profile[:,9] = np.copy(profile_data[:,      
                    self.profile_names.index('y')])      

        # Create a tamoc.ambient.profile object with these data
        self.profile = ambient.Profile(profile, ['s', 'Ta', 'Sa', 'ph'],
            chem_names=['z', 'm', 'Shmin', 'E', 'x', 'y'], 
            chem_units=['m', 'm', 'Pa', 'Pa', 'm', 'm'],
            stabilize_profile=False)
            
        # Add the atmospheric gas concentration to the in situ water
        self.profile.add_computed_gas_concentrations()
        
    def depth(self, s):
        """
        Total depth
        
        Returns the depth below the sea surface of a point along the 
        fracture path.
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        z : float
            Depth, m
        
        """
        # General form of linear total stress mode
        z = self.profile.get_values(s, 'z')[0]
        
        return z
        
    def slope(self, s):
        """
        Slope of the fracture segment below the given point
        
        Slope of the fracture segment below the position `s` along the 
        fracture path.
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        m : float
            Slope, --
        
        """
        # General form of linear total stress mode
        m = self.profile.get_values(s, 'm')[0]
        
        # Make sure to get correct value if slope is infinite
        if np.isnan(m):
            m = np.inf
        
        return m

    def x_coord(self, s):
        """
        Horizontal x-coordinate
        
        Returns the lateral position along the x-axis
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        x : float
            Lateral distance along the x-axis, m
        
        """
        # General form of linear total stress mode
        x = self.profile.get_values(s, 'x')[0]
        
        return x

    def y_coord(self, s):
        """
        Horizontal y-coordinate
        
        Returns the lateral position along the y-axis
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        h : float
            Lateral distance along the y-axis, m
        
        """
        # General form of linear total stress mode
        y = self.profile.get_values(s, 'y')[0]
        
        return y
    
    def T_ambient(self, s):
        """
        Ambient background temperature of rock
        
        Returns the background rock temperature either from the linear model
        defined by `T0` and `Tgrad` or the temperature provided in a profile
        of values versus distance along the fracture.
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        Ta : float
            Ambient temperature, K
        
        """
        # General form of linear total stress mode
        Ta = self.profile.get_values(s, 'Ta')[0]
        
        return Ta

    def S_ambient(self, s):
        """
        Ambient background salinity of rock pore water
        
        Returns the background salinity of water in the rock either from the
        constant value by `S_bkg` or the salinity provided in a profile
        of values versus distance along the fracture.
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        Sa : float
            Ambient salinity, psu
        
        """
        # General form of linear total stress mode
        Sa = self.profile.get_values(s, 'Sa')[0]
        
        return Sa
    
    def p_hydrostatic(self, s):
        """
        Hydrostatic pressure in pore water
        
        Returns the hydrostatic pressure in the pore water.
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        ph : float
            Hydrostatic pressure, Pa
        
        """
        # General form of linear total stress mode
        ph = self.profile.get_values(s, 'ph')[0]
        
        return ph

    def S_hmin(self, s):
        """
        Least principle stress
        
        Returns the least principle stress either from the linear model
        defined by `beta` and `sigma_0` or the stress provided in a profile
        of values versus distance along the fracture.
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        S_hmin : float
            Least principle stress, Pa
        
        """
        # General form of linear total stress model
        total_stress = self.profile.get_values(s, 'Shmin')[0]
        
        return total_stress
 
    def elastic_modulus(self, s):
        """
        Modulus of elasticity
        
        Returns the modulus of elasticity either from the constant value
        provided as input or from the profiles of values as a function of 
        distance along the fracture.
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        
        Returns
        -------
        E : float
            Modulus of elasticity, Pa
        
        """
        # General form of linear total stress model
        E = self.profile.get_values(s, 'E')[0]
        
        return E
    
    def fracture_width(self, s, pw):
        """
        Fracture width
    
        Solve equation (3.15) in Siahaan (2002) for (W_0 - Delta V) to give
        the local fracture width.  The Siahaan and UT Fracture Model both 
        assume that the water pressure is responsible for holding the crack
        open; hence, sigma_min = S_hmin - pw, where `pw` is the pressure of
        the water inside the fracture.
        
        Parameters
        ----------
        s : float
            Distance along fracture, m
        pw : float
            Pressure of the pore water in the fracture, Pa
    
        Returns
        -------
        w : float
            Fracture width, m
    
        """
        # Compute the axial stress holding the fracture open, making sure
        # that the value is not negative
        sigma_min = np.max(np.array([self.S_hmin(s) - pw, 0.]))
        
        # Get the modulus of elasticity of the rock
        E = self.elastic_modulus(s)
        
        # Compute W_0 - \Delta V with fc = Nt a / A
        w = self.w0 * np.exp(-sigma_min / (E * self.fc))
        
        return w
    
    def bulk_permeability(self, w):
        """
        Bulk permeability of fractured rock
        
        The expression in the UT Fracture Model is modified from the value in
        Siahaan (2002) 1.) so that there is only one fracture and 2.) to
        include the tortuosity of the pathways around the fracture asperities.
        The equation used here is::
        
            k_z = w^2 / 12 * (phi / tau)
        
        where `phi` is the fracture porosity and `tau` is the tortuosity.
        
        Parameters
        ----------
        w : float
            Fracture width, m
        
        Returns
        -------
        kz : float
            Bulk rock permeability, m^2
        
        """
        return w**2 / 12. * self.phi / self.tau
        
    def relative_permeability(self, Sw, model=1):
        """
        Relative permeability of water and petroleum
        
        Relative permeability computed from the selected `model`.  Two options
        are implemented:  0 - Cory's (1954) model or 1 - the simplified model
        in the UT Fracture Model.  The default model is model 1.        
        
        Parameters
        ----------
        Sw : float
            Water saturation, --
        model : int, default=1
            Selected two-phase permeability model:  0 - Cory's (1954) model or
            1 - the simplified UT Fracture Model.
        
        Returns
        -------
        krw : float
            Relative permeability of water, --
        krp : float
            Relative permeability of petroleum, --
        
        """
        return ssf.twophase_relative_permeability(Sw, self.Swirr, 
            self.Spirr, model)
    
    def capillary_pressure(self, w):
        """
        Capillary pressure
        
        Capillary pressure following Equation (5.10) in Siahaan (2002).  
        
        Parameters
        ----------
        w : float
            Fracture width, m
        
        Returns
        -------
        Pc : float
            Capillary pressure, Pa
        
        """
        return (2. * self.gamma * (-np.cos(self.theta)) / w)
    
    def plot_profiles(self, fig=1, clf=True):
        """
        Plot profiles of the constant rock and ambient properties
        
        Plot profiles of the fracture position, ambient temperature, 
        salinity, and pressure, the minimum principle rock stress, 
        and the modulus of elasticity.  These are plotted on a 2x4
        grid of subplots within the single figure `fig`.
        
        Parameters
        ----------
        fig : int
            Figure number to plot
        clf : bool
            Flag indicating whether to clear the figure before plotting
        
        """
        # Create the figure
        plt.figure(fig, figsize=(10,8))
        if clf:
            plt.clf()
        
        # Create an array of positions to plot
        s = np.linspace(self.s_min, self.s_max, num=250)

        # Extract data for plotting
        z = np.zeros(len(s))
        x = np.zeros(len(s))
        y = np.zeros(len(s))
        Ta = np.zeros(len(s))
        Sa = np.zeros(len(s))
        Ph = np.zeros(len(s))
        shmin = np.zeros(len(s))
        E = np.zeros(len(s))
        C_frac = np.zeros(len(s))
        w0 = np.zeros(len(s))
        for i in range(len(s)):
            z[i] = self.depth(s[i])
            x[i] = self.x_coord(s[i])
            y[i] = self.y_coord(s[i])
            Ta[i] = self.T_ambient(s[i])
            Sa[i] = self.S_ambient(s[i])
            Ph[i] = self.p_hydrostatic(s[i])
            shmin[i] = self.S_hmin(s[i])
            E[i] = self.elastic_modulus(s[i])
            C_frac[i] = 1. / (E[i] * self.fc)
            w0[i] = self.fracture_width(s[i], Ph[i])

        def decorate(ax, label_y=False):
            """
            Perform standard decorations for the given subplot axis
            
            """
            ax.invert_yaxis()
            if label_y:
                ax.set_ylabel('Depth, m')

        # Plot position along the fracture path
        ax = plt.subplot(241)
        ax.plot(x - x[0], z)
        decorate(ax, True)
        ax.set_xlabel('x-offset, m')
        
        ax = plt.subplot(242)
        ax.plot(y - y[0], z)
        decorate(ax, False)
        ax.set_xlabel('y-offset, m')
        
        # Plot temperature and salinity
        ax = plt.subplot(243)
        ax.plot(Ta - 273.15, z)
        decorate(ax, False)
        ax.set_xlabel('Temperature, deg C')
        
        ax = plt.subplot(244)
        ax.plot(Sa, z)
        decorate(ax, False)
        ax.set_xlabel('Salinity, psu')
        
        # Plot hydrostatic pressure and shmin
        ax = plt.subplot(245)
        ax.plot(Ph, z, 'b-', label='Hydrostatic pressure')
        ax.plot(shmin, z, 'm-', label='Minimum principle stress')
        decorate(ax, True)
        ax.set_xlabel('Stress, Pa')
        ax.legend()
        
        # Plot the modulus of elasticity
        ax = plt.subplot(246)
        ax.plot(E, z)
        decorate(ax, False)
        ax.set_xlabel('Elastic modulus, Pa')
        
        # Plot the compressibility factor
        ax = plt.subplot(247)
        ax.plot(C_frac, z)
        decorate(ax, False)
        ax.set_xlabel('Compressibility, 1/Pa')
        
        # Plot initial fracture width
        ax = plt.subplot(248)
        ax.plot(w0 * 1.e6, z)
        decorate(ax, False)
        ax.set_xlabel('Resting fracture width, um')
        
        # Finish the plot
        plt.tight_layout()
        plt.show()        


class Reservoir(object):
    """
    
    """
    def __init__(self, arg):
        super(Reservoir, self).__init__()
        self.arg = arg
    
    
class TwoPhaseModel(object):
    """
    Simulation class for two-phase water and petroleum transport
    
    Parameters
    ----------
    geo_sequence : list
        A list containing one or more `FractureRock` or `Reservoir` objects
    
    """
    def __init__(self, geo_sequence):
        super(TwoPhaseModel, self).__init__()
        
        # Make sure the geological sequence is a list of structures
        if not isinstance(geo_sequence, list):
            geo_sequence = [geo_sequence]
                
        # Store the input parameters            
        self.geo_sequence = geo_sequence
        
        # Indicate that no simulation has been started
        self.sim_stored = False
    
    def initialize_for_constant_masses(self, delta_s, qw_0, qp_0, mass_frac, 
        oil, fp_type, dx=1., dy=1.):
        """
        Set up a model domain assuming a constant oil mass flux
        
        Set up the model domain assuming there is no mass exchange so that 
        the steady-state solution has the same petroleum mass flux at 
        every height.
        
        Parameters
        ----------
        delta_s : float
            Maximum step size to allow in the simulation output, m
        qw_0 : float
            Magnitude of the upward volume flux (m^3/m^2/s) of water at the
            top of the simulation domain
        qp_0 : float
            Magnitude of the upward volume flux (m^3/m^2/s) of petroleum
            at the top of the simulation domain
        mass_frac : ndarray
            An array of mass fractions for each chemical component in the oil
            mixture.
        oil : dbm.FluidMixture
            A `dbm` `FluidMixture` object that contains the equation of state
            of the petroleum fluid
        fp_type : int
            Defines the fluid type (0 = gas, 1 = liquid, 2 = mixed-phase) that
            is expected to be contained in the particle. This is needed 
            because the Peng-Robinson equation of state returns values for 
            both phases of a mixture. This variable allows the class to 
            automatically return the values for the desired phase or mixture.
        dx : float, default=1.
            Length of the domain normal to the fractures, m.
        dy : float, default=1.
            Length of the domain into the page, m.
        
        """        
        # Store the input parameters
        self.delta_s = delta_s
        self.qw_0 = qw_0
        self.qp_0 = qp_0
        self.mass_frac = mass_frac
        self.oil = oil
        self.fp_type = fp_type
        self.dx = dx
        self.dy = dy
        
        # Create an array of model depths
        s_min = self.geo_sequence[0].s_min
        s_max = self.geo_sequence[-1].s_max
        self.s = np.arange(s_min, s_max + delta_s, delta_s)
        # Make sure the last point is not beyond s_max
        if self.s[-1] > s_max:
            self.s[-1] = s_max
        
        # Get the default model initial conditions and output vector spaces
        self.g_idx, self.pw, self.pp, self.w, self.Sw, self.Ta, self.Sa = \
            ssf.initial_conditions(self.s, self.geo_sequence, self.dy)
            
        # Create an array of model petroleum mass fluxes
        self.md_p = np.zeros(self.s.shape)
        self.md_p[:] = self.qp_0 * eos_tools.petroleum_density(
            self.mass_frac, self.oil, self.Ta[0], self.pp[0], self.fp_type) \
            * self.w[0] * self.dy * (1. - self.Sw[0])
        self.comp_masses = np.zeros((len(self.s), len(self.mass_frac)))
        for i in range(len(self.s)):
            self.comp_masses[i,:] = self.md_p[i] * self.mass_frac
        
        # Create an array of model water mass fluxes
        self.md_w = np.zeros(self.s.shape)
        self.md_w[:] = self.qw_0 * eos_tools.seawater_density(self.Ta[0], 
            self.Sa[0], self.pw[0]) * self.w[0] * self.dy * self.Sw[0]
        
        # Record the model domain
        self.s_min = self.s[0]
        self.s_max = self.s[-1]
        
        # Set up the depth coordinate
        self.z = np.zeros(self.s.shape)
        for i in range(len(self.s)):
            self.z[i] = self.geo_sequence[self.g_idx[i]].depth(self.s[i])
        
    
    def initialize_with_fate_model_data(self, s, md_w, md_p, comp_masses, 
        oil, fp_type, dx, dy):
        """
        Set up a model domain using mass-flux data from the fates model
        
        Set up the model domain using output from the fates model.  This 
        domain may have a mass flux of petroleum that varies with height due
        to steady-state mass losses and inflow computed by the fates model.
        
        Parameters
        ----------
        s : ndarray
            Array of model positions along the fracture, m
        md_w : ndarray
            Array of water mass fluxes in the fracture network, kg/s
        md_p : ndarray
            Array of total petroleum mass fluxes, one value for each depth, 
            kg/s
        comp_masses : ndarray
            Array of mass fluxes for each component of the fluid mixture, 
            one row of data for each depth, kg/s            
        oil : dbm.FluidMixture
            A `dbm` `FluidMixture` object that contains the equation of state
            of the petroleum fluid
        fp_type : int
            Defines the fluid type (0 = gas, 1 = liquid, 2 = mixed-phase) that
            is expected to be contained in the particle. This is needed because
            the Peng-Robinson equation of state returns values for both phases
            of a mixture. This variable allows the class to automatically
            return the values for the desired phase or mixture.
        dx : float, default=1.
            Length of the domain normal to the fractures, m.
        dy : float, default=1.
            Length of the domain into the page, m.
        
        """
        # Store the input parameters
        self.s = s
        self.md_w = md_w
        self.md_p = md_p
        self.comp_masses = comp_masses
        self.oil = oil
        self.fp_type = fp_type
        self.dx = dx
        self.dy = dy
        
        # Store the model step size
        self.delta_s = self.s[1] - self.s[0]
        
        # Get the default model initial conditions and output vector spaces
        self.g_idx, self.pw, self.pp, self.w, self.Sw, self.Ta, self.Sa = \
            ssf.initial_conditions(self.s, self.geo_sequence, self.dy)
        
        # Compute model variables not provided as input
        self.mass_frac = self.comp_masses[0,:] / np.sum(self.comp_masses[0,:])
        self.qp_0 = self.md_p[0] / (eos_tools.petroleum_density(
            self.mass_frac, self.oil, self.Ta[0], self.pp[0], 
            self.fp_type) * self.w[0] * self.dy * (1. - self.Sw[0]))
        self.qw_0 = self.md_w[0] / (eos_tools.seawater_density(self.Ta[0], 
            self.Sa[0], self.pw[0]) * self.w[0] * self.dy * self.Sw[0])

        # Record the model domain
        self.s_min = self.s[0]
        self.s_max = self.s[-1]
        
        # Set up the depth coordinate
        self.z = np.zeros(self.s.shape)
        for i in range(len(self.s)):
            self.z[i] = self.geo_sequence[self.g_idx[i]].depth(self.s[i])
        
    def simulate(self, full_echo=True):
        """
        Simulate flow through the geologic sequence
        
        Simulate the flow from the top of the geologic sequence to the bottom
        of the sequence.  This method works after the initial conditions are
        set using either the `initialize_for_constant_masses` or the
        `initialize_with_fates_output` method is run.
        
        Parameters
        ----------
        full_echo : bool, default=True
            Flag indicating whether to print the full progress to the screen
            or to minimize the printed output during the simulation.
        
        """
        # Store the input parameters
        self.full_echo = full_echo
        print('\n    Hydraulic model md_p[0] = ', self.md_p[0])
        
        # Compute the model solution
        print('\n      . Running Subsurface Fracture Hydraulic Model...')
        self.mw, self.mp = ssf.solve_down(self.s, self.dx, self.dy, 
            self.md_w, self.md_p, self.comp_masses, self.oil, self.fp_type, 
            self.geo_sequence, self.g_idx, self.pw, self.pp, self.w, self.Sw, 
            self.Ta, self.Sa, self.full_echo)
        print('        Simulation Complete.')
        
        # Get the depth coordinate that matches the s-coordinate system
        self.z = np.zeros(self.s.shape)
        for i in range(len(self.z)):
            self.z[i] = self.geo_sequence[self.g_idx[i]].depth(self.s[i])

        # Set the simulation storage flag
        self.sim_stored = True
    
    def create_ut_model(self, ngrids, Pcr=1.e6, use_soln=True):
        """
        Create a UT Model from the present Steady-State solution
        
        """
        # This assumes there is only one `geo_sequence`
        if len(self.geo_sequence) > 1:
            print('\nERROR:  Hot-start files for the UT Unsteady Fracture')
            print('        model can only be created from model runs with')
            print('        one geo_sequence element.\n')
            return 0
        
        # Make sure the solution exists
        if not self.sim_stored:
            print('\nERROR:  You must run a simulation before writing a ')
            print('        hot-start file.\n')
            return 0
        
        # Step 1:  Create a blank ModelGrid object with the present rock
        # properties ...
        from pyfrac import ut_model, utf
        
        # Get the model grid geometry
        seafloor = self.geo_sequence[0].z_top
        reservoir = self.geo_sequence[0].z_bot
        col = ngrids
        dx_0 = (reservoir - seafloor) / (ngrids - 1)
        dy_0 = self.dy
        dz_0 = self.dx
        
        # Create the Lithology object
        rock = ut_model.Lithology(
            bulk_density = self.geo_sequence[0].beta * G
        )
        rock_type = 1
        
        # Create a SeepFluids object
        fluids = ut_model.SeepFluids(self.oil)
        mass_frac = self.mass_frac
        
        # Create the Fracture object
        fracture = ut_model.Fracture(
            w0 = self.geo_sequence[0].w0,
            tortuosity = self.geo_sequence[0].tau
        )
        
        # Get the ambient conditions
        T_res = self.geo_sequence[0].T_ambient(self.s[-1]) - 273.15
        S_res = self.geo_sequence[0].S_ambient(self.s[-1]) / 1000.
        
        # Create a profile of ambient and rock properties
        sg = np.linspace(self.s[0], self.s[-1], num=ngrids)
        data = np.zeros((len(sg), 7))
        ztsp_names = []
        ztsp_units = []
        chem_names = []   
        chem_units = []
        for i in range(len(sg)):
            # Depth, m
            data[i,0] = self.geo_sequence[0].depth(sg[i])
            if i == 0:
                ztsp_names.append('z')
                ztsp_units.append('m')
            
            # Temperature, K
            data[i,1] = self.geo_sequence[0].T_ambient(sg[i])
            if i == 0:
                ztsp_names.append('temperature')
                ztsp_units.append('K')
            
            # Salinity, kg/kg
            data[i,2] = self.geo_sequence[0].S_ambient(sg[i]) / 1000.
            if i == 0:
                ztsp_names.append('salinity')
                ztsp_units.append('kg/kg')
            
            # Hydrostatic pressure, Pa
            data[i,3] = self.geo_sequence[0].p_hydrostatic(sg[i])
            if i == 0:
                ztsp_names.append('hydrstat_pressure')
                ztsp_units.append('Pa')
            
            # Total stress, Pa
            data[i,4] = self.geo_sequence[0].S_hmin(sg[i])
            if i == 0:
                chem_names.append('total_stress')
                chem_units.append('Pa')
            
            # C_frac, 1 / Pa
            data[i,5] = 1. / (self.geo_sequence[0].elastic_modulus(sg[i]) * 
                self.geo_sequence[0].fc)
            if i == 0:
                chem_names.append('C_frac')
                chem_units.append('Pa^(-1)')
            
            # Pcr, Pa
            data[i,6] = Pcr
            if i == 0:
                chem_names.append('Pcr')
                chem_units.append('Pa')
        
        # Create a tamoc.ambient.Profile object with these data
        from tamoc import ambient
        profile = ambient.Profile(
            data, 
            ztsp=ztsp_names, 
            ztsp_units=ztsp_units,
            chem_names=chem_names,
            chem_units=chem_units,
            stabilize_profile=False)
        
        # Set wb to match the boundary condition in the steady-state model
        wb = self.geo_sequence[0].w0 * (1. - self.geo_sequence[0].Swirr)
        
        # The steady-state model uses the original, simple relative 
        # permeability model
        perm_model = 1
        
        # Create the UT ModelGrid
        grid = ut_model.ModelGrid(seafloor, col, dx_0, dy_0, dz_0, rock, 
            rock_type, fluids, mass_frac, fracture, T_res=T_res, S_res=S_res,
            profile=profile, wb=wb, perm_model=perm_model)
            
        # Stop here if the user does not want to use the solution
        if not use_soln:
            return grid
        
        # Step 2:  Save the present steady-state model solution to the
        # UT model grid ...
        
        # Set up an interpolator that will pull the steady-state results
        # at the grid points of the UT model
        zp = np.zeros(len(self.s))
        fp = np.zeros((len(self.s), 6))
        for i in range(len(zp)):
            
            # Depth vector, m
            zp[i] = self.geo_sequence[0].depth(self.s[i])
            
            # Temperature, K
            fp[i,0] = self.Ta[i]
            
            # pore water pressure, Pa
            fp[i,1] = self.pw[i]
            
            # fracture aperature
            fp[i,2] = self.w[i]
            
            # water saturation fraction, --
            fp[i,3] = self.Sw[i]
                        
            # oil saturation fraction, --
            fp[i,4] = (1. - self.Sw[i])
            
            # brine salt concentration, kg/kg
            fp[i,5] = self.Sa[i] / 1000.
        
        from scipy.interpolate import make_interp_spline
        fz = make_interp_spline(zp, fp, k=1)
            
        # Insert these data into the UT ModelGrid object
        ans = fz(grid.dpth[:,0])
        grid.T[:,0] = ans[:,0] - 273.15   # UT model in deg C
        grid.T[-1,0] = T_res
        grid.pw[:,0] = ans[:,1]
        grid.w[:,0] = ans[:,2]
        grid.sw[:,0] = ans[:,3]
        if self.fp_type == 0:
            # The steady-state model tracks gas
            grid.sg[:,0] = ans[:,4]
            grid.so[:,0] = 0.
        else:
            # The steady-state model tracks gas
            grid.so[:,0] = ans[:,4]
            grid.sg[:,0] = 0.
        grid.cl[:,0] = ans[:,5]
        grid.cl[-1,0] = S_res
        
        # Insert some other known values
        grid.fracture_index[:,0] = 1    # fracture is open
        grid.sh[:,0] = 0.               # no hydrate
        grid.cm[:,0] = 0.               # assume no dissolved methane
        grid.indc1[:,0] = 0             # not used in UT model
        grid.indc2[:,0] = 3             # petroleum present
        grid.phi[:,0] = grid.w[:,0]     # fracture permeability
        
        
        # Compute some of the model parameters using functions built-in
        # to the UT model ...
        
        # Fluid densities, viscosities, and dissolved gases
        grid.ppt_update()   
        
        # Compute oil and gas capillary pressure with fracture aperture
        grid.update_capillary_pressure()
        
        # Update the effective stress with the present total stress and 
        # hydrostatic pressrue
        grid.propogate_fracture()
        
        # Update the matrix permeability
        grid.update_permeability()
        
        # Update the advection operator
        grid.update_adv_operator()
        
        # Update the transmissivities
        for i in range(grid.col):
            for j in range(grid.row):
                grid.update_relative_perm(i, j)
                grid.update_bulk_thermal_conductivity(i, j)
                utf.calc_trans(i, j, grid)
         
        
        # Return the UT model
        return grid
    
    def write_ut_start_files(self, grid_file, start_file, ngrids, 
        oil_data_file, sol_data_file):
        """
        Write files needed to run a `ut_model` simulation
        
        Create a `ut_model.ModelGrid` object from the present model rock 
        properties, transport fluids, and model solution.  Then, save the 
        model grid and hot-start file, which are needed to initialize a 
        `ut_model` simulation.
        
        Parameters
        ----------
        grid_file : str
            A string file name and optional relative or absolute file path
            to the file that will report the `ModelGrid` parameter values
        start_file : str
            A string file name and optional relative or absolute file path
            to the file that will contain the hot-start values for the 
            `ut_model`
        ngrids : int
            The number of grid cells to include in the UT model grid.  Because
            in general, the Siahaan model is in s-coordinates along a 
            potentially non-vertical fracture path and the UT Model is 
            strictly one-dimensional vertical with a fixed vertical step size,
            we should not extract the model grid from the present Siahaan 
            model.
        oil_data_file : str
            Absolute file path and file name for the oil property data used
            to create the `oil` object used in these simulations
        sol_data_file : str
            Absolute file path and file name for the solubility data used
            to create the `oil` object used in these simulations
         
        Returns
        -------
        ut_model : ModelGrid
            A `ut_model.ModelGrid` object that has the present Siahaan model
            solution projected on it.
        
        """
        # Get a UT ModelGrid with the present model solution
        grid = self.create_ut_model(ngrids)
        
        # Set the model boundary conditions (kg/m^2/yr)
        grid.qw = self.qw_0 * grid.dnw[0,0] * 86400. * 365.
        if self.fp_type == 0:
            # Steady-state model tracks gas
            grid.qg = self.qp_0 * grid.dng[0,0] * 86400. * 365.
            grid.qo = 0.
        else:
            # Steady-state model tracks oil
            grid.qg = 0.
            grid.qo = self.qp_0 * grid.dno[0,0] * 86400. * 365.
        grid.qt = 40.1e-3
        
        # Set the model current time to a negative value, meaning steady state
        grid.curr_t = -1
        
        # The model should have all variables created so that we can now
        # save the hot-start file
        grid.save_data(start_file, t=-1)
        
        # Save also the grid file so that we can rebuild this model easily
        grid.save_grid(grid_file, oil_data_file, sol_data_file)
        
        return grid
    
    
    def plot_state_variables(self, fig, clear_fig=True):
        """
        Plot the simulation results for state variables
        
        Plot profiles as a function of depth for the model state variables
        of pore water pressure, total petroleum pressure, fracture width,
        and water and petroleum saturations.  The background hydrostatic 
        pressure and rock total least principal stresses are also plotted
        for context.
        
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
        ph = np.zeros(self.s.shape)
        Shmin = np.zeros(self.s.shape)
        for i in range(len(ph)):
            ph[i] = self.geo_sequence[self.g_idx[i]].p_hydrostatic(self.s[i])
            Shmin[i] = self.geo_sequence[self.g_idx[i]].S_hmin(self.s[i])
        
        # Get the volume flux of petroleum at the seabed
        qp_0 = self.mp[0] / (eos_tools.petroleum_density(self.comp_masses[0,:], 
            self.oil, self.Ta[0], self.pp[0], self.fp_type) * self.w[0] * 
            self.dy * (1. - self.Sw[0]))
        
        # Plot the pressures
        plt.plot(ph, self.z, '-', label='Hydrostatic pressure')
        plt.plot(Shmin, self.z, '-', label='Least principal stress')
        plt.plot(self.pw, self.z, '.-', 
            label='Pore water pressure; qw_0 = %g m/s' % (self.qw_0))
        plt.plot(self.pp, self.z, '.-', 
            label='Total petroleum pressure; qp_0 = %g m/s' % (qp_0))
        plt.legend()
        plt.xlabel('Pressure, Pa')
        plt.ylabel('Depth, m')
        
        # Plot the sequence boundaries
        plot_sequence_boundaries(fig, self.geo_sequence)
        
        # Finalize the plot
        increasing_depth(plt.gca())
        plt.show()
        fig += 1
        
        # Plot the saturations
        plt.figure(fig)
        if clear_fig:
            plt.clf()
            
        plt.plot(self.Sw[1:], self.z[1:], '.-', label='Water saturation')
        plt.plot((1. - self.Sw[1:]), self.z[1:], '.-', 
            label='Petroleum saturation')
        ymin, ymax = plt.ylim()
        for sequence in self.geo_sequence:
            plt.plot([sequence.Swirr, sequence.Swirr], [ymin, ymax], 'k:',
                label='Saturation limits')
            plt.plot([1.-sequence.Swirr, 1.-sequence.Swirr], 
                [ymin, ymax], 'k:')
        plt.xlabel('Saturation, --') 
        plt.ylabel('Depth, m')
        plot_sequence_boundaries(fig, self.geo_sequence)
        increasing_depth(plt.gca())
        plt.legend()
        plt.show()
        fig += 1
        
        # Plot fracture width
        plt.figure(fig)
        if clear_fig:
            plt.clf()
        
        plt.plot(self.w * 1.e6, self.z, '.-', label='Fracture width')
        plt.xlabel('Fracture width, um')
        plt.ylabel('Depth, m')
        plot_sequence_boundaries(fig, self.geo_sequence)
        increasing_depth(plt.gca())
        plt.legend()
        plt.show()
        fig += 1
        
        # Plot the relative permeabilities
        plt.figure(fig)
        if clear_fig:
            plt.clf()
        
        # Compute the relative permeabilities
        krw = np.zeros(self.z.shape)
        krp = np.zeros(self.z.shape)
        for i in range(len(krw)):
            krw[i], krp[i] = \
                self.geo_sequence[self.g_idx[i]].relative_permeability(
                self.Sw[i])
        
        ax = plt.subplot(211)
        ax.plot(krw[1:], self.z[1:], '.-', 
            label='Water relative permeability')
        ax.plot(krp[1:], self.z[1:], '.-', 
            label='Petroleum relative permeability')
        ax.set_xlabel('Relative permeability, --')
        ax.set_ylabel('Depth, m')
        increasing_depth(ax)
        plt.legend()
        
        ax = plt.subplot(212)
        ax.plot(krw[1:], krp[1:], '.-')
        ax.plot(krw[1], krp[1], 'o')
        ax.set_xlabel('Water relative permeability, --')
        ax.set_ylabel('Petroleum relative permeability, --')
        plt.show()
        fig += 1
        
        # Plot the water and petroleum mass fluxes
        plt.figure(fig)
        if clear_fig:
            plt.clf()
        
        ax = plt.subplot(121)
        ax.plot(self.md_p[0], self.z[0], 'o', label='Seafloor')
        ax.plot(self.mp, self.z, '.-', label='Petroleum')
        plt.xlabel('Mass flow rate, kg/s')
        plt.ylabel('Depth, m')
        plot_sequence_boundaries(fig, self.geo_sequence)
        increasing_depth(ax)
        plt.legend()
        
        ax = plt.subplot(122)
        ax.plot(self.md_w[0], self.z[0], 'o', label='Seafloor')
        ax.plot(self.mw, self.z, '.-', label='Water')
        plt.xlabel('Mass flow rate, kg/s')
        plt.ylabel('Depth, m')
        plot_sequence_boundaries(fig, self.geo_sequence)
        increasing_depth(ax)
        plt.legend()
        plt.tight_layout()
        plt.show()
            
    def prepare_model_output(self):
        """
        Create a table of simulation results
        
        Create a table of the key simulations results. These data also include
        all data required to run the subsurface fracture model, which requires
        several derived output variables. The calculations in this function
        follow the equations used by Kehua You in the Matlab version of this
        model.
        
        This function repeats the calculations as included in the original
        Python version of the UT Fracture Model.  
        
        Returns
        -------
        header : str
            A string describing all of the data in the output table.
        data : ndarray
            A numpy array of output variables computed at each water depth
            in the first column of output data
                
        """
        # Write the file description
        header = 'Steady-State Fracture Model Output from the PyFrac\n'
        header += 'Siahaan Hydraulic Model\n\n'
        
        # Write some single-value simulation results
        header += 'Seafloor = %g m\n' % (self.z[0])
        header += 'Simulated fracture length = %g m\n' % (self.dy)
        header += 'Oil initial density = %g kg/m^3\n\n' % (
            eos_tools.petroleum_density(self.comp_masses[-1,:], self.oil, 
            self.Ta[-1], self.pp[-1], self.fp_type))
        
        # Write the header to the table of data and fill the dataset
        header += 'Each column of data is as follows:\n\n'
        
        # Create an array to hold the output data
        nz, = self.s.shape
        data = np.zeros((nz,12))
        
        # Write each output value with a corresponding header tag
        header += 'Col 00: Position along fracture (m)\n'
        data[:,0] = self.s
        
        header += 'Col 01: Temperature (deg C)\n'
        data[:,1] = self.Ta - 273.15
        
        header += 'Col 02: Salinity (psu)\n'
        data[:,2] = self.Sa
                
        header += 'Col 03: Pore water Pressure (MPa)\n'
        data[:,3] = self.pw / 1.e6
        
        header += 'Col 04: x (m)\n'
        header += 'Col 05: y (m)\n'
        header += 'Col 06: z (m)\n'
        for i in range(len(self.s)):
            data[i,4] = self.geo_sequence[self.g_idx[i]].x_coord(self.s[i])
            data[i,5] = self.geo_sequence[self.g_idx[i]].y_coord(self.s[i])
            data[i,6] = self.geo_sequence[self.g_idx[i]].depth(self.s[i])
        
        header += 'Col 07: Oil Pressure (MPa)\n'
        data[:,7] = self.pp / 1.e6
        
        header += 'Col 08: Oil velocity (m/s)\n'
        for i in range(nz):
            data[i,8] = self.mp[i] / eos_tools.petroleum_density(
                self.comp_masses[i,:], self.oil, self.Ta[i], self.pp[i], 
                self.fp_type) / (self.w[i] * self.dy * (1. - self.Sw[i]))
        
        header += 'Col 09: Aperture (um)\n'
        data[:,9] = self.w * 1.e6
        
        header += 'Col 10: Aperture filled by oil (um)\n'
        data[:,10] = self.w * 1.e6 * (1. - self.Sw)
        
        header += 'Col 11: Oil density (kg/m^3)\n'
        for i in range(nz):
            data[i,11] = eos_tools.petroleum_density(self.comp_masses[i,:], 
                self.oil, self.Ta[i], self.pp[i], self.fp_type)        
        
        return (header, data)
    
    def write_results(self, fname):
        """
        Write a summary data file of the simulation results
        
        Write a file containing the results of a hydraulic model simulation.
        These results also contain all inputs required to run a coupled
        simulation using the subsurface fracture model. These include derived
        output variables, which are computed following the methods used by
        Kehua You in the Matlab version of this model.
        
        Parameters
        ----------
        fname : str
            File name to save the data file
        
        Returns
        -------
        header : list
            A list of strings with each entry being a separate line of the
            file header.
        data : ndarray
            An array of data with each row corresponding to an output position
            along the fracture and each column described by the `Col` strings
            in the `header`.
        
        """
        # Get the derived output data
        header, data = self.prepare_model_output()
        
        # Save the data to the given file
        np.savetxt(fname, data, header=header)
        
        # Return the data 
        return (header.strip().split('\n'), data)

# Helper functions ------------------------------------------------------------
                    
def plot_sequence_boundaries(fig, geo_sequence):
    """
    Plot the top and bottom of each sequence of a `geo_sequence`
    
    Parameters
    ----------
    fig : int
        Figure to plot the lines
    geo_sequence : list
        A list of `FractureRock` and/or `Reservoir` objects
    
    """
    # Activate the figure
    plt.figure(fig)
    
    # Get the limits of the x-axis
    xmin, xmax = plt.xlim()
    
    # Plot the sequence boundaries
    for sequence in geo_sequence:
        plt.plot([xmin, xmax], [sequence.z_top, sequence.z_top], 'k-')
        plt.plot([xmin, xmax], [sequence.z_bot, sequence.z_bot], 'k-')
    
    return()        



    

    
    
    
         