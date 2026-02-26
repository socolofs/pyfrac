"""
subsurface_fracture_model
-------------------------

Simulate the evolution of a petroleum fluid transiting a single pathway
through a subsurface fracture.

WARNING!!!
----------

THIS MODULE IS UNDER CONSTRUCTION AND DOES NOT YET REPRESENT A COMPLETE
SIMULATION OF THE OCEAN SUBSURFACE. PLEASE DO NOT USE THIS MODULE FOR ANY
CRITICAL CALCULATIONS, DESIGN, OR DECISION-MAKING PURPOSES. Scott A.
Socolofsky, 10/28/2022.

Notes
-----

- What does the water and gas saturation in the UT model data mean, and what do
  we do when the gas saturation goes to zero, which I think would mean that the
  aperture is closed off to gas. See _gen_fracture_path.

- What about the fraction filled with water?

- How do we adapt the single fracture model to a pipe fracture?

"""
# S. Socolofsky, Texas A&M University, October 2022, <socolofs@tamu.edu>

from tamoc import seawater, ambient, dbm, dbm_utilities
from tamoc import chemical_properties

from pyfrac import lfm

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from tamoc import dbm_f
except ImportError:
    from tamoc import dbm_p as dbm_f

class Model(object):
    """
    Master class object for subsurface fracture simulations
    
    Parameters
    ----------
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains the ambient property data
        from a UT fracture model simulation. The minimum data fields needed for
        a simulation are temperature, salinity, pressure.  The key variable
        to this profile should be distance along the fracture pathway.
    fracture : `SlotFracture`
        A `SlotFracture` object that contains all of the fracture geometric
        information
    p : `ModelParams`, default=None
        Object containing the fixed model parameters for the simulation.  If
        `None`, then the default parameters will be used.
    
    Attributes
    ----------
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains the ambient property data
        from a UT fracture model simulation. The minimum data fields needed for
        a simulation are temperature, salinity, pressure
    fracture : `SlotFracture`
        A `SlotFracture` object that contains all of the fracture geometric
        information
    x0 : ndarray
        Position of the origin of the fracture network (x, y, z) in meters
    p : `ModelParams`
        Object containing the fixed model parameters for the simulation
    sim_stored : bool
        Flag indicating whether or not the simulation has been run so that data
        would be available for post-processing
    
    """
    def __init__(self, profile, fracture, p=None):
        super(Model, self).__init__()
        
        # Store the input variables
        self.profile = profile
        self.fracture = fracture
        
        # Extract some useful attributes from the fracture object
        self.x0 = fracture.x0
        
        # Get the model parameters object
        if isinstance(p, type(None)):
            self.p = ModelParams()
        else:
            self.p = p
        
        # Set the simulation flag to false
        self.sim_stored = False
        
    def simulate(self, t0, s0, mass_frac, d_mdot, T0, fluid, dt_max=86400., 
        s_max=None, fp_type=None, full_echo=True):
        """
        Simulate the petroleum fluid migration along the fracture network
        
        Parameters
        ----------
        t0 : float
            Time at the beginning of the simulation (s)
        s0 : float
            Initial position along the fracture pathway (m)
        mass_frac : ndarray
            Array of mass fractions (--) for each component in the petroleum
            fluid model
        d_mdot : float
            Value to increase the mass flux by at the base of the solution
            compared to the value coming from the UT Fracture Model, (kg/s)
        T0 : float
            Initial temperature of the released oil (K).  Set to `None` if 
            the ambient temperature at the initial point should be used.
        fluid : `dbm.FluidMixture`
            A discrete bubble model (`dbm`) fluid mixture object that provides 
            the thermodynamic properties of thhe petroleum fluid
        dt_max : float, default=86400
            The maximum time step to take in the model output (s).  This is not
            the numerical time step used by the ODE solver, but rather, the 
            maximum time step desiredi in the output data.
        s_max : float, default=None
            Maximum distance along the fracture to compute (m). If `None`, then
            the simulation will proceed to the seafloor or the end of the given
            fracture network
        fp_type : int, default=None
            A flag indicating the thermodynamic phase of the petroleum fluid
            that should be tracked:  0 = gas only, 1 = liquid only, 2 = a two-
            phase mixture of gas and liquid.  This flag supercedes any value
            stored in the `fluid` object.  If set to `None`, then this flag 
            will be set to the phase equilibrium at reservoir conditions.       
        full_echo : bool, True
            Flag indicating whether to print the full progress to the screen
            or to minimize the printed output during the simulation.
        
        """
        # Store the input data for this simulation
        self.t0 = t0
        self.s0 = s0
        self.mass_frac = mass_frac
        self.d_mdot = d_mdot
        self.T0 = T0
        self.fluid = fluid
        self.dt_max = dt_max
        self.s_max = s_max
        self.fp_type = fp_type
        self.full_echo = full_echo
        
        # If the user set s_max = None, use the full fracture pathway
        if isinstance(self.s_max, type(None)):
            self.s_max = self.fracture.s_max
        
        # Create an initial state-space vector from the given input variables
        self.y0, self.m0_dot = lfm.main_ic(self.s0, self.d_mdot, self.T0, 
            self.fracture, self.mass_frac, self.fluid, self.profile, self.p)
        
        # Create a local LagParcel object to translate the state space
        self.y_local = LagParcel(self.t0, self.y0, self.m0_dot, self.fracture, 
            self.fluid, self.profile, self.p, self.fp_type)
        
        # Compute the evolution along this flow path
        if self.full_echo:
            print('\n    Subsurface Fracture Model              --\n')
            print('\n    Maximum path length to compute: %g (m)\n' % 
                self.s_max)
        else:
            print('\n      . Running Fracture Fates Model...')
        self.t, self.y, self.derived_vars = lfm.calculate(
                self.t0, self.y0, self.y_local, self.p, self.dt_max, 
                self.s_max, self.full_echo
            )
        print('        Simulation Complete.')
        
        # Create an interpolator to the model solution with depth (m) as
        # the interpolator key and the returned data organized as (t, y)
        self._make_soln_interpolator()
        
        # Set the simulation flag to true
        self.fracture.sim_stored = True
        self.sim_stored = True

    def _make_soln_interpolator(self):
        """
        Make an interpolator to the model solution
        
        Make an interpolator with depth as the key-index that returns the
        simulation time and state space vector y.  This method is internal
        to the class and creates the attribute `yp`.
        
        """
        # Get the size of the state-space solution matrix
        m, n = self.y.shape
        
        # Create variables to store the depth and the solution (t, y)
        z = np.zeros(m)
        y = np.zeros((m, n+1))
        
        # The interpolator must have increasing values for the key-variable,
        # which is depth, thus, we must fill it in reverse order from 
        # self.y, which was computed from the reservoir to the mud line.
        j = 0
        for i in range(m-1, -1, -1):
            
            # Update the Lagrangian element with this output
            self.y_local.update(self.t[i], self.y[i,:])
            
            # Get the depth at this position along the fracture
            z[j] = self.y_local.xp[2]
            
            # Extract the time and state space
            y[j,0] = self.t[i]
            y[j,1:] = self.y[i,:]

            # Update the index to z and y
            j += 1
        
        # Create an interpolator with these data
        from scipy.interpolate import make_interp_spline
        self.yp = make_interp_spline(z, y, k=1)
        self.z_min = np.min(z)
        self.z_max = np.max(z)
        
    def y_int(self, z):
        """
        Get an interpolated solution at depth `z`
        
        Parameters
        ----------
        z : float
            Depth below the sea surface (m)
        
        Returns
        -------
        tp : float
            Simulation time interpolated from model solution (s)
        yp : float
            State space vector interpolated from model solution
        
        Notes
        -----
        This method also updates the `y_local` object to the current 
        interpolated location.
        
        """
        # Get the interpolated solution
        if z < self.z_min:
            interp_soln = self.yp(self.z_min)
        elif z > self.z_max:
            interp_soln = self.yp(self.z_max)
        else:
            interp_soln = self.yp(z)

        # Extract t and y
        tp = interp_soln[0]
        yp = interp_soln[1:]
        
        # Update the `y_local` variable
        self.y_local.update(tp, yp)
        
        # Return the state space variables
        return (tp, yp)
        
    def project_on_siahaan_model(self, s_hyd, qp0=None):
        """
        Compute the model output on the grid of the hydraulic model
        
        Parameters
        ----------
        s_hyd : ndarray
            Array of depths for the grid cells in the hydraulic model, m
        qp0 : ndarraydefault=None
            Boundary condition for volume flux of petroleum at the seabed, 
            m^3 / m^2 / s.  If `None`, then assume the computed volume flux
            matches the desired boundary condition at the seabed.
        
        Returns
        -------
        mp : ndarray
            Array of petroleum mass flux with one value at each depth (kg/s)
        comp_masses : ndarray
            Array of the mass fluxes of each component of the petroleum 
            mixture with a row of values computed for each depth (kg/s)
        dm_needed : float
            Value of the mass-flux offset needed to adjust the present 
            model solution to match the given `qp_0` petroleum mass flux
            at the seabed (kg/s)
        
        """
        # Make sure there are output data
        if not self.sim_stored:
            print('You must run the simulate() method first.')
            print('Stopping...')
            return (0)
                            
        # Get the total mass flux and mass fluxes of each component at each
        # height
        mp = np.zeros(len(s_hyd))
        comp_masses = np.zeros((len(s_hyd), len(self.y[0,1:-1])))
        for i in range(len(s_hyd)):
            
            # Get the full model solution at this height
            ti, yi = self.y_int(s_hyd[i])
            
            # Get the component masses 
            comp_masses[i,:] = self.y_local.mc_dot
            
            # Sum all the mass (do not add the offset twice)
            mp[i] = np.sum(comp_masses[i,:])
        
        # Compute the mass-flux offset to match this fates solution to the 
        # desired petroleum volume flux at the seafloor
        t0, y0 = self.y_int(s_hyd[0]) 
        qp0_m = self.y_local.qp
        if not isinstance(qp0, type(None)):
            print('    Desired and modeled qp0:  ')
            print('        %g (m^3/s) and %g (m^3/s)' % (qp0, qp0_m))
            dq = qp0 - qp0_m
        else:
            print('Simulated seafloor volume flux:  ', qp0_m)
            dq = 0.
        dm_needed = dq * self.y_local.rho * np.sum(self.y_local.Ax)
        
        # Return the total mass and component mass vectors
        return (mp, comp_masses, dm_needed, dq)
    
    def project_on_UT_model(self, dpth):
        """
        Project the fate model results on the unsteady UT Fracture Model
        
        Project the fate model results on the grid of the unsteady UT
        Fracture Model.  At each model grid cell, the fracture model needs 
        data for the mass loss due to dissolution mass transfer (kg/s), the 
        total mass flow rate (kg/s), and the mass fraction (--) of each 
        component of the fluid mixture.  The UT Fracture Model main grid
        coordinate is total depth below the sea surface `dpth`.
        
        Parameters
        ----------
        dpth : ndarray
            Array of grid cell depths (m) for the UT Fracture Model
        
        Returns
        -------
        header : list
            A list of string names for each parameter returned in the 
            `data` array.
        data : ndarray
            Array of data organized by columns that contain the depth (m), 
            mass loss rate by dissolution (kg/s), total mass flow rate (m/s),
            and the mass fractions of each component in the fluid (--).
                
        """
        header = 'Steady-State Fate Model Output from the PyFrac\n'
        header += 'Subsurface Fracture Model\n\n'
        
        # Create an array to hold all the data
        n_comps = len(self.fluid.composition)
        data = np.zeros((len(dpth), n_comps+3))
        
        # Get the data that will transfer to the UT model
        q_sink = np.zeros((len(dpth)))
        m_dot = np.zeros((len(dpth)))
        mc = np.zeros((len(dpth), n_comps))
        for i in range(len(dpth)):
            
            # Get the full model solution at this height
            ti, yi = self.y_int(dpth[i])
            
            # Get the mass flow rate
            m_dot[i] = self.y_local.m_dot
            
            # Get the mass fractions of each component
            mc[i,:] = self.y_local.m / (np.sum(self.y_local.m))
        
        # Compute the mass loss at each grid cell
        q_sink[0] = (m_dot[1] - m_dot[0])
        for i in range(1,len(m_dot)-1):
            q_sink[i] = (m_dot[i+1] - m_dot[i-1]) / 2.
        q_sink[-1] = (m_dot[-1] - m_dot[-2])        
        
        # Write the header to the table of data and fill the dataset
        header += 'Each column of data is as follows:\n\n'
        k = 0
        
        header += 'Col %2.2d: UT Model dpth coordinate (m)\n' % k
        data[:,k] = dpth
        k += 1
        
        header += 'Col %2.2d: q_sink (kg/s)\n' % k
        data[:,k] = q_sink
        k += 1
        
        header += 'Col %2.2d: m_dot (kg/s)\n' % k
        data[:,k] = m_dot
        k += 1
        
        for i in range(len(self.fluid.composition)):
            header += 'Col %2.2d: %s mass fraction (--)\n' % \
                (k, self.fluid.composition[i])
            data[:,k] = mc[:,i]
            k += 1
        
        # Return the data
        return (header, data)
    
    def plot_state_space(self, fig=2, clf=True):
        """ 
        Plot the model state space
        
        Plot the standard model state space variables, starting at figure
        number `fig`.  The flag `clf` determines whether the clear the figure
        before plotting.
        
        Parameters
        ----------
        fig : int, default=2
            Figure number to start plotting.  This method only plots one
            figure.
        clf : bool, default=True
            Flag indicating whether to clear the figure before plotting
        
        """
        plot_state_space(self.t, self.y, self.y_local, self.fracture, 
            self.p, fig, clf)
    
    def plot_component_map(self, comps=None, norm_comp=None, fig=3, clf=True):
        """
        Plot the model solution for each component
        
        Parameters
        ----------
        comps : list, default=None
            A list of string names of the modeled chemical components and
            pseudo-components that should be included in each plot.  If `None`,
            then all modeled components will be plotted.
        norm_comp : str
            A component that should be used to normalize the mass losses.  If
            `None`, then a normalized plot will not be produced.
        fig : int
            The figure number to start plotting figures.
        clf : bool, default=True
            Flag indicating whether to clear the figures before plotting
        
        """
        # If no composition specified, plot all components
        if isinstance(comps, type(None)):
            comps = self.y_local.composition
        
        # Create the plot
        plot_component_map(self.t, self.y, self.derived_vars, self.y_local, 
            self.fracture, self.p, comps, norm_comp, fig, clf)
    
    def plot_fate_diagrams(self, comps=None, norm_comp=None, fig=5, clf=True):
        """
        Create a polar plot summarizing the total fate
        
        Create a polar plot with each component as a separate spoke of the
        diagram.  In one figure, we plot the initial and final mole-fraction
        compositions.  In the other figure, we plot the percent mass loss of
        each component from the reservoir to the
        
        Parameters
        ----------
        comps : list, default=None
            A list of string names of the modeled chemical components and
            pseudo-components that should be included in each plot.  If `None`,
            then all modeled components will be plotted.
        norm_comp : str
            A component that should be used to normalize the mass losses.  If
            `None`, then a normalized plot will not be produced.
        fig : int
            The figure number to start plotting figures.
        clf : bool, default=True
            Flag indicating whether to clear the figures before plotting
        
        """
        # If no composition specified, plot all components
        if isinstance(comps, type(None)):
            comps = self.y_local.composition
        
        # Create the plot
        plot_fate_diagrams(self.t, self.y, self.derived_vars, self.y_local, 
            self.fracture, self.p, comps, norm_comp, fig, clf)
    
    def plot_isotopic_ratio(self, comp='C1', fig=7, clf=True):
        """
        Plot the delta 13-C ratio for component `comp`
        
        Plot the standard delta 13C ratio value for the component given by
        `comp`.  This model only has the capability of tracking 13C methane;
        hence, `comp` should be the name of the component corresponding to 
        methane in the mixture.
        
        Parameters
        ----------
        comp : str
            String component name for the standard 12C methane component.
            This method assumes that the corresponding 13C methane component
            is `comp_13c`
        fig : int
            The figure number to plot
        clf : bool, default=True
        """
        plot_isotopic_ratio(self.y, self.fracture, self.fluid.composition, 
            comp, fig, clf)
        
            
    def prepare_model_output(self, s_out=None, qp0=None):
        """
        Create a table of simulation results
        
        Create a table of the key simulation results. These data also include
        all data required to run a hydraulic model simulation coupled to these
        output results.
        
        Parameters
        ----------
        s_out : ndarray, default=None
            Array of positions where the output should be reported.  These
            may conform to the grid points, for example, in the corresponding
            hydraulic model simulation.  If `None`, then the numerical grid 
            of the fates model will be used.
        qp0 : float, default=None
            The volume flux of total petroleum at the seabed; this is the 
            boundary condition used in the hydraulic model.  If `None`, then
            the simulated volume flux will be used.
        
        Returns
        -------
        header : str
            A string describing all of the data in the output table
        data : ndarray
            A numpy array of output variables computed at each water depth in
            the first column of output data
        
        """
        # Get a relevant value for the output grid
        if isinstance(s_out, type(None)):
            s_out = self.y[0]
            
        # Write the file description
        header = 'Steady-state Fracture Model Output from the PyFrac\n'
        header += 'Subsurface Fracture Model (Fates Model)\n\n'
        
        # Get the data in tabular format
        mp, comp_masses, dm_needed, dq = self.project_on_siahaan_model(
            s_out, qp0)
        
        # Create an empty matrix to hold the results
        ns = len(s_out)
        m,n = comp_masses.shape
        data = np.zeros((ns, n+5))
        
        # Write the header to the table of data and fill the dataset
        header += 'Each column of data is as follows:\n\n'
        k = 0
        
        # Write each output value with a corresponding header tag
        header += 'Col %2.2d: Position along fracture (m)\n' % k
        data[:,k] = s_out
        k += 1
        
        # Get the (x,y,z)-coordinates of each position
        x = np.zeros((ns, 3))
        for i in range(ns):
            x[i,:] = self.fracture.get_x(s_out[i])
        
        header += 'Col %2.2d: x-coodinate of fracture (m)\n' % k
        data[:,k] = x[:,0]
        k += 1
        header += 'Col %2.2d: y-coodinate of fracture (m)\n' % k
        data[:,k] = x[:,1]
        k += 1
        header += 'Col %2.2d: z-coordinate of fracture (m)\n' % k
        data[:,k] = x[:,2]
        k += 1
        
        # Continue with remaining variables 
        header += 'Col %2.2d: Total petroleum mass flux (kg/s)\n' % k
        data[:,k] = mp
        
        for i in range(len(self.fluid.composition)):
            header += 'Col %2.2d:  Mass flux of %s (kg/s)\n' % (k, 
                self.fluid.composition[i])
            data[:,k] = comp_masses[:,i]
            k += 1
        
        # Return the results
        return (header, data)

    def write_results(self, fname, s_out=None, qp0=None):
        """
        Write a summary data file of the simulation results
        
        Write a file containing the results of a fates model simulation.  
        These results also contain all inputs required to runa coupled
        simulation using the hydraulic model.  If `s_out` is provided, the 
        output data are reported at each position `s_out` along the fracture;
        otherwise, the numerical grid of the present fates model is used.
        
        Parameters 
        ----------
        fname : str
            File name to save the data file
        s_out : ndarray, default=None
            Array of positions where the output should be reported.  These
            may conform to the grid points, for example, in the corresponding
            hydraulic model simulation.  If `None`, then the numerical grid 
            of the fates model will be used.
        qp0 : float, default=None
            The volume flux of total petroleum at the seabed; this is the 
            boundary condition used in the hydraulic model.  If `None`, then
            the simulated volume flux will be used.
        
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
        header, data = self.prepare_model_output(s_out, qp0)
        
        # Save the data to the given file
        np.savetxt(fname, data, header=header)
        
        # Return the data
        return (header.strip().split('\n'), data)


class ModelParams(object):
    """
    Fixed parameters used in the subsurface fracture model
    
    Fixed model parameters that the user should not adjust and that are used
    by the subsurface fracture model.  These include parameters such as 
    entrainment coefficients and other model constants that have been fitted
    to data and are not considered further calibration coefficients.
    
    Attributes
    ----------
    t_diss : float, default=None
        Time-scale for the diffusion-limited mass transfer coefficients
        in days. If `None`, then the default value will be used.
    
    """
    def __init__(self, t_diss=None, tortuosity=None):
        super(ModelParams, self).__init__()
        
        # The maximum vertical distance (m) a fluid parcel may rise before
        # recomputing the flash equilibrium of the fluid
        self.dz_equil = 5. 
        
        # Heat capacity of oil mixture
        self.cp = seawater.cp() * 0.5
        
        # Dissolution fraction (kg/kg) below which any component of the mixture 
        # will be considered to be fully dissolved
        self.fdis = 1.e-6
        
        # Time-scale for the diffusion-limited mass transfer coefficients
        if isinstance(t_diss, type(None)):
            self.t_diss = 60. * 60. * 24. * 14.
        else:
            self.t_diss = 60. * 60. * 24. * t_diss
        
        # Mass-transfer reduction factor
        self.K = 1.
        
        # Heat-transfer reduction factor while heat transfer is active
        self.K_T = 1.
        
        # Set a boolean flag stating whether or not to include biodegradation
        self.no_bio = True
        
        # Set a default value for the tortuosity
        if isinstance(tortuosity, type(None)):
            self.tortuosity = 4.6
        else:
            self.tortuosity = tortuosity
    
                
class LagParcel(object):
    """
    Lagrangian element for a parcel within the fracture path
    
    A Lagrangian element object for unpacking the simulation state-space and
    relating state variables to properties of the Lagrangian parcel at a 
    single point in the fracture model simulation.
    
    Parameters
    ----------
    t0 : float
        Initial time (s) that the simulation starts
    y0 : float
        Initial values of the state-space vector
    m0_dot : float
        Net mass flux (kg/s) of the petroleum fluid at the initial condition
    fracture : `SlotFracture`
        A `SlotFracture` object containing the fracture pathway and properties
    fluid : `dbm.FluidMixture`
        A `dbm.FluidMixture` object that contains the equations of state for 
        the petroleum fluid
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains ambient property data for
        the boundary conditions controlling the simulation.  This database must
        at least contain temperature (K), pressure (Pa), and salinity (psu).
        It may also include data for the concentrations of dissolved components
        in the surrounding rock pore water.  Properties such as
        fracture aperture are taken directly from the `fracture` object.
    p : `ModelParams`
        Object containing the fixed model parameters of the simulation
    fp_type : int, default=None
        A flag indicating the thermodynamic phase of the petroleum fluid
        that should be tracked:  0 = gas only, 1 = liquid only, 2 = a two-
        phase mixture of gas and liquid.  This flag supercedes any value
        stored in the `fluid` object.  If set to `None`, then this flag 
        will be set to the phase equilibrium at reservoir conditions.
    
    Notes
    -----
    The state space vector contain the position s along the fracture pathway, 
    the masses of each pseudo-component of the oil model in the present
    Lagrangian parcle, and the heat of the Lagrangian parcel.
    
    The tortuosity used in the simulation is the value stored by this object;
    the parameters object `p` only stores the default value to use when the
    network pathway is straight.  This object uses a non-unity tortuosity if the
    `random_walk` attribute of the `fracture` object is `False`.
    
    """
    def __init__(self, t0, y0, m0_dot, fracture, fluid, profile, p,
        fp_type=None):
        super(LagParcel, self).__init__()
        
        # Store the initial values of the input variables
        self.t0 = t0
        self.y0 = y0
        self.m0_dot = m0_dot
        self.fracture = fracture
        self.fluid = fluid
        self.profile = profile
        self.p = p
        self.fp_type_in = fp_type
        
        # Extract some additional variables for quick and easy-to-read
        # access
        self.composition = self.fluid.composition
        self.m0 = self.y0[1:-1]
        self.diss_indices = self.m0 > 0.
        self.x0 = self.fracture.get_x(self.y0[0])
        
        # Store the initial mass and heat transfer reduction factors
        self.K = self.p.K
        self.K_T = self.p.K_T
        
        # Set the tortuosity
        if self.fracture.random_walk:
            self.tortuosity = 1.
        else:
            self.tortuosity = self.p.tortuosity
        
        # Store variables to track the equilibrium calculations
        self.flash = False
        self.xe, self.ye, self.ze = self.x0[:]
        
        # Perform an initial equilibrium calculation
        self.update_fluid_state(self.y0[0], self.y0[1:-1], self.y0[-1])
        
        # Decide what fp_type to use for the model
        if isinstance(fp_type, type(None)):
            # The user did not specify...compare masses of each 
            # fluid at the reservoir to the machine precision
            dm = np.finfo(np.float64).eps * 3. * np.sum(self.y0[1:-1])
            
            if np.sum(self.me[:,0]) > dm:
                # Gas is present
                if np.sum(self.me[:,1]) > dm:
                    # Oil and gas is present at the reservoir
                    self.fp_type = 2
                    self.dz_equil = 0.
                
                else:
                    # Only gas is present at the reservoir
                    self.fp_type = 0
                    self.dz_equil = self.p.dz_equil
            else:
                # Only oil is present at the reservoir
                self.fp_type = 1
                self.dz_equil = self.p.dz_equil
            
        else:
            # The user gave a value
            self.fp_type = fp_type
            if fp_type < 2:
                self.dz_equil = self.p.dz_equil
            else:
                self.dz_equil = 0.
        
        # Determine whether there is isotopic methane included
        self.composition = self.fluid.composition
        self.isotopic = False
        self.alpha_d = 1.
        for comp in self.composition:
            if '_13c' in comp:
                self.iso_ind = self.composition.index(comp)
                self.iso_comp = comp
                self.norm_comp = comp[:-4]
                self.norm_ind = self.composition.index(self.norm_comp)
                self.isotopic = True
                self.alpha_d = self.fluid.kh_0[self.norm_ind] / \
                    self.fluid.kh_0[self.iso_ind]

        # Update the parcel with the present state space
        self.update(t0, y0)
    
    def update(self, t, y):
        """
        Update the LagParcel object with the given state-space solution
        
        Parameters
        ----------
        t : float
            Present simulation time (s)
        y : ndarray
            Present values of the state-space vector
        
        """
        # Save the current state-space vector
        self.t = t
        self.y = y
        
        # Extract the state-space variables from the state-space vector
        self.s = y[0]
        self.m = y[1:-1]
        self.h = y[-1]
        
        # Get the flash equilibrium
        self.update_fluid_state(self.s, self.m, self.h)
        
        # Update the system densities
        self.density()
        
        # Compute the solubilities at the current conditions
        self.solubility()
        
        # Get the advection speed along the fracture
        self.ue()
        
        # Get the volume flux at this position
        self.volume_flux()
        
        # Compute the correlations for mass transfer coefficient
        self.D = self.fluid.diffusivity(self.T, self.Sa, self.Pw)
        self.kh = seawater.k(self.Ta, self.Sa, self.Pw) / \
            (seawater.density(self.Ta, self.Sa, self.Pw) * seawater.cp())
        self.beta = np.sqrt(self.D / (np.pi * self.p.t_diss))
        self.beta_T = np.sqrt(self.kh / (np.pi * self.p.t_diss))
        
        # Turn off dissolution for dissolved components
        frac_diss = np.ones(np.size(self.m))
        frac_diss[self.diss_indices] = \
            self.m[self.diss_indices] / self.m0[self.diss_indices]
        self.beta[frac_diss < self.p.fdis] = 0.
        self.beta[np.where(np.isnan(self.beta))] = 0.
        
        # Turn off heat transfer when at equilibrium
        if self.K_T > 0. and np.abs(self.Ta - self.T) < 0.5:
            # Parcel temperature is close enough to neglect heat transfer
            self.K_T = 0.
        
        # Apply the mass transfer and heat transfer reduction factors
        self.beta = self.K * self.beta
        self.beta_T = self.K_T * self.beta_T
    
        # Get the biodegradation rates
        self.k_bio = self.fluid.k_bio
        if self.p.no_bio:
            self.k_bio = np.zeros(self.k_bio.shape)  
    
    def update_fluid_state(self, s, m, h):
        """
        Perform an equilibrium calculation to update the fluid state
        
        Perform a fluid equilibrium flash calculation for the Lagrangian
        element at position `s` given total masses `m` in the element.
        
        Parameters
        ----------
        s : float
            Position along the fracture path (m)
        m : ndarray
            Array of masses (kg) for each component of the petroleum
            mixture.
        h : float
            Heat content (J) of the present Lagrangian element
                
        This method does not have an output array, but rather updates the
       following class attributes
        
        Attributes
        ----------
        xp : ndarray
            Position (x, y, z) in (m) corresponding to `s`
        Ta : float
            Ambient water temperature (K)
        Sa : float
            Ambient water salinity (psu)
        Pw : float
            Pressure in the ambient water (Pa)
        Pg : float
            Pressure in any present gas-phase petroleum (Pa)
        Po : float
            Pressure in any present liquid-phase petroleum (Pa)
        Ca : float
            Concentrations of the components in the petroleum mixture
            in the ambient water
        rho_a : float
            Density of the ambient water (kg/m^3)
        T : float
            Temperature of the petroleum phase (K)
        
        xe : float
            Horizontal x-position where equilibrium is computed (m)
        ye : float
            Horizontal y-position where equilibrium is computed (m)
        ze : float
            Vertical position where equilibrum is computed (m)
        Te : float
            Temperature of the petroleum fluid at which equilibrium is
            computed (K)
        Pe : float
            Pressure of the petroleum fluid at which equilibrium is computed 
            (Pa).  For two-phase fluids with different capillary pressures, 
            we use the higher of the pressures in the two phases to compute
            equilibrium.
        me : float
            The masses of each component in each phase resulting from the
            phase equilibrium (kg); me[:,0] is the gas phase and me[:,1] is 
            the liquid phase.
        Ke : float
            The partition coefficients computed from the phase equilibrium
        flash : bool
            A flag indicating whether phase equilibrium has been computed.
            Set to `True` by this method.
        
        """
        # Get the present position in Cartesian space
        self.xp = self.fracture.get_x(s) 

        # Get the local ambient conditions
        self.Ta, self.Sa, self.Pw = self.profile.get_values(
            s, ['temperature', 'salinity', 'pore_water_pressure'])
        self.Ca = self.profile.get_values(s, self.composition)
        self.rho_a = seawater.density(self.Ta, self.Sa, self.Pw)
        
        # Get the pressures in the petroleum fluids
        self.Pg, self.Po = self.profile.get_values(
            s, ['gas_pressure', 'oil_pressure'])
        if self.Pg == 0.:
            self.Pg = self.Po
        if self.Po == 0:
            self.Po = self.Pg
        
        # Get the temperature of the Lagrangian element
        if np.sum(m) == 0:
            # The masses are zero...only contains ambient fluid
            self.T = self.Ta
        elif self.K_T == 0:
            # Heat transfer is turned off...set temperature to ambient fluid
            self.T = self.Ta
        else:
            # Compute from the parcel heat 
            self.T = h / (np.sum(m) * self.p.cp)
        
        # Check if we need to compute a new equilibrium
        if not self.flash or np.abs(self.xp[2] - self.ze) > self.dz_equil:
            
            # Perform the flash equilibrium
            self.xe, self.ye, self.ze = self.xp[:]
            self.se = s
            self.Te = self.T
            self.Pe = np.max(np.array([self.Pg, self.Po]))
            if not self.flash:
                # Use default guess for Ke
                self.me, xe, self.Ke = self.fluid.equilibrium(m,
                    self.Te, self.Pe)
            else:
                # Use Ke computed from the previous equilibrium
                self.me, xe, self.Ke = self.fluid.equilibrium(m,
                    self.Te, self.Pe, self.Ke)
            self.flash = True
        
        return(1)
        
    def density(self):
        """
        Compute the petroleum phase densities
        
        Compute the petroleum fluid densities for the Lagrangian
        element at its present state.  If you want to compute densities
        at a different state, always use the `update()` method to choose
        a different position in the solution state.
        
        This method updates the following class attributes
        
        Attributes
        ----------
        rho_g : float
            Density of the gas-phase petroleum (kg/m^3)
        rho_o : float
            Density of the liquid-phase petroleum (kg/m^3)
        alpha : float
            Volume fraction of the fluid in the gas phase (--)
        
        Notes
        -----
        This method assumes that the most recent equilibrium calculation is
        still valid; hence, it does not compute a new equilibrium.
                
        """        
        # Density of each phase and the gas fraction
        if self.fp_type == 0:
            # This is treated as single-phase gas
            self.rho_o = 0.
            self.rho_g = self.fluid.density(self.me[0,:], self.T, 
                self.Pg)[0,0]
            self.alpha = 1.
        elif self.fp_type == 1:
            # This is treated as single-phase liquid
            self.rho_g = 0.
            self.rho_o = self.fluid.density(self.me[1,:], self.T,
                self.Po)[1,0]
            self.alpha = 0.
        else:
            # This is potentially a mixture of gas and liquid
            if np.sum(self.me[0,:]) > 0.:
                self.rho_g = self.fluid.density(self.me[0,:], self.T,
                    self.Pg)[0,0]
                Vg = np.sum(self.me[0,:]) / self.rho_g
            else:
                self.rho_g = 0.
                Vg = 0.
            if np.sum(self.me[1,:]) > 0.:
                self.rho_o = self.fluid.density(self.me[1,:], self.T,
                    self.Po)[1,0]
                Vl = np.sum(self.me[1,:]) / self.rho_o
            else:
                self.rho_o = 0.
                Vl = 0.
            self.alpha = Vg / (Vg + Vl)
            
        return(1)
    
    def solubility(self):
        """
        Compute the petroleum mixture solubilities
        
        Compute the petroleum fluid solubiliities for the Lagrangian
        element at its present state.  If you want to compute densities
        at a different state, always use the `update()` method to choose
        a different position in the solution state.
        
        This method updates the following class attributes
        
        Attributes
        ----------
        Cs : ndarray
            Solubility of each component in the petroleum mixture (kg/m^3)
        
        Notes
        -----
        This method assumes that the most recent equilibrium calculation is
        still valid; hence, it does not compute a new equilibrium.  Also,
        recall that at equilibrium, the fugacities in the gas and liquid 
        phase are equal; hence, the solubilities in the gas and liquid phases
        are always equal.  As a result, this method only returns one 
        answer for the solubilities.
        
        """
        # Use the masses of the correct fluids to compute solubilities
        if self.fp_type == 0:
            # Single-phase gas
            Cs = self.fluid.solubility(self.m, self.T, self.Pg, self.Sa)[0,:]
        
        elif self.fp_type == 1:
            # Single-phase liquid
            Cs = self.fluid.solubility(self.m, self.T, self.Po, self.Sa)[1,:]
        
        else:
            # Two-phase fluid...return the values for the most
            # prevalent phase
            if np.sum(self.me[0,:]) > np.sum(self.me[1,:]):
                # More gas
                print('Got more gas...', np.sum(self.me[0,:]), 
                    np.sum(self.me[1,:]))
                Cs = self.fluid.solubility(self.m, self.T, self.Pg, 
                    self.Sa)[0,:]
            
            else:
                # More liquid
                Cs = self.fluid.solubility(self.m, self.T, self.Po, 
                    self.Sa)[1,:]
        
        # Correct the solubilities of isotopic compounds if present
        if self.isotopic:
            Cs[self.iso_ind] = Cs[self.norm_ind] / self.alpha_d * \
                (self.m[self.iso_ind] / self.m[self.norm_ind])
        
        # Store the result in the class attribute Cs
        self.Cs = Cs
        
        return (1)
    
    def ue(self):
        """
        Advection speed of the gas and oil
        
        Compute the advection speed of the gas and oil at this point
        in the fracture network.  If you want to compute velocities
        at a different state, always use the `update()` method to choose
        a different position in the solution state.
        
        Thiis method updates the following class attributes
        
        Attributes
        ----------
        xs : float
            Position of Lagrangian element (x, y, z), (m)
        ws : float
            Slot width for gas and oil (m)
        Ax : float
            Basal cross-sectional area for gas and oil (m)
        As : float
            Lateral cross-sectional area for gas and oil (m)
        us : float
            Advection speed (m/s) of the present Lagrangian element.  For 
            single-phase systems, `us` is equal to the speed of the system
            phase.  For mixed-phase systems, the speed is equal to the speed
            of the oil as long as oil is present.
        ug : float
            Total advection speed (m/s) of the gas present in the 
            Lagrangian element
        uo : float
            Total advection speed (m/s) of the oil present in the
            Lagrangian element
        dtpdt : float
            A fractional time step for the phase that is not assigned to
            `us`.  For single-phase systems, this is set to `None`.  For
            two-phase systems, `dtpdt` is the fractional time step for the
            gas.  If gas and oil are present, it is equal to `uo`/`ug`, 
            if only gas is present, it is 1., and if only oil is present,
            it is set to zero.
            
        """
        # Get the total mass flux of the mixture
        self.mc_dot = self.m0_dot * self.m / np.sum(self.m0)
        self.m_dot = np.sum(self.mc_dot)
        
        # Get the volume of gas and oil 
        if self.rho_g > 0.:
            Vg = np.sum(self.me[:,0]) / self.rho_g
        else:
            Vg = 0.
        if self.rho_o > 0.:
            Vo = np.sum(self.me[:,1]) / self.rho_o
        else:
            Vo = 0.

        # Get the geometric properties of the fracture at this position 
        # from the slot fracture object
        self.xs, self.ws, self.Ax, self.As = self.fracture.return_all(self.s,
            Vg, Vo)
            
        # Compute the advection speed of each phase
        self.ug = 0.
        self.uo = 0.
        if self.rho_g > 0.:
            m_dot_g = self.m0_dot * np.sum(self.me[:,0]) / np.sum(self.m0)
            if self.Ax[0] > 0.:
                self.ug = m_dot_g / self.Ax[0] / self.rho_g

        if self.rho_o > 0:
            m_dot_o = self.m0_dot * np.sum(self.me[:,1]) / np.sum(self.m0)
            if self.Ax[1] > 0.:
                self.uo = m_dot_o / self.Ax[1] / self.rho_o

        # Determine the element speed depending on the fp_type flag
        if self.fp_type == 0:
            # This is single-phase gas...
            self.us = self.ug

            self.dtpdt = None
            
        elif self.fp_type == 1:
            # This is single-phase liquid
            self.us = self.uo
            self.dtpdt = None
            
        else:
            # This is potentially a two-phase mixture...get the velocity
            # of each phase
            if self.ug > 0.: 
                if self.uo > 0.:
                    # This is two-phase fluid
                    self.us = self.uo
                    self.dtpdt = np.array([self.uo / self.ug, 1.])
                    
                else:
                    # This is single-phase gas
                    self.us = self.ug
                    self.dtpdt = np.array([1., 0.])
            else:
                # This is single-phase liquid
                self.us = self.uo
                self.dtpdt = np.array([0., 1.])

        return(1)
    
    def volume_flux(self):
        """
        Petroleum volume flux at this position
        
        Compute the new volume flux of petroleum at this position.  This 
        method sets the following class attributes
        
        Attributes
        ----------
        rho : float
            Bulk petroleum density (kg/m^3) equal to the total mass of 
            petroleum (gas and liquid) divided by the total volume occuppied 
            by petroleum.
        qp : float
            The volume flux of petroleum (m^3/s), taken as the total mass
            flux divided by the product of the bulk density and the total
            fracture cross-sectional area.
        
        """
        # Compute the density
        if self.alpha == 1.:
            # Pure gas
            self.rho = self.rho_g
        elif self.alpha == 0.:
            # Pure liquid
            self.rho = self.rho_o
        else:
            # Two-phase fluid
            Vg = np.sum(self.me[0,:]) / self.rho_g
            Vl = np.sum(self.me[1,:]) / self.rho_o
            self.rho = np.sum(self.m) / (Vg + Vl)
        
        # Compute the volume flux at the current position
        self.qp = self.m_dot / (self.rho * np.sum(self.Ax))
        
class SlotFracture(object):
    """
    Master class controlling generation and behavior a slot fracture network
    
    Parameters
    ----------
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains ambient property data for
        the boundary conditions controlling the simulation. This database
        must at least contain entries for temperature (K), pressure (Pa), and
        salinity (psu). It may also include data for fracture aperture (m),
        gas saturation (--), and the concentrations of dissolved compounds in
        the pore waters.
    x0 : np.array
        Planar (x, y) coordinate (m) for the origin of the fracture path
    H : float
        Depth (m) at the seafloor
    Hs : float
        Thickness (m) of the rock matrix between the petroleum reservoir
        supplying the fracture and the seafloor.
    Ls : float
        Length (m) of the fracture pathway through the rock layer
    Lx : float
        Width of the fracture normal to the pathline (m)
    delta_s : float
        Step-size to use when building the network. This scale should normally
        be larger than the fracture meander scale. The model constructs a
        network that matches this scale. When creating a deterministic
        fracture, the model interprets `delta_s` to be the distance along the
        fracture path. When creating a random-walk network, the model
        interprets `delta_s` as the desired vertical spacing between each node
        and the actual step size along the fracture pathway will be random.
    lc : float, default=0.1
        Correlation length scale (m) of the rock strength.  Values in 
        Santillian et al. (2017) are between 0.05 m and 0.4 m.
    Cv : float, default=0.2
        Coefficient of variation of the rock strength data.  Values in 
        Santillian et al. (2017) are between 0.1 and 0.3
    random_walk : float, default=False
        A flag indicating whether or not to create a fracture path that has a
        random walk trajectory. `True` will create the random-walk network.
        `False` will create a straight-path network that matches the UT
        Fracture Model geometry.
    full_echo : bool, default=True
        Flag indicating whether to print the full progress to the screen
        or to minimize the printed output during the simulation.
    
    """
    def __init__(self, profile, x0, H, Hs, Ls, Lx, delta_s, lc=0.1, Cv=0.2, 
        random_walk=False, full_echo=True):
    
        super(SlotFracture, self).__init__()
        
        # Record the input parameters
        self.profile = profile
        self.x0 = x0
        self.H = H
        self.Hs = Hs
        self.Ls = Ls
        self.Lx = Lx
        self.delta_s = delta_s
        self.lc = lc
        self.Cv = Cv
        self.random_walk = random_walk
        self.full_echo = full_echo
        
        # Specify the model equations that can simulate this fracture
        self.derivs = lfm.slot_derivs
        
        # Generate the associated fracture network
        self._gen_fracture_path()
        
    def _gen_fracture_path(self):
        """
        Generate a fracture path 
        
        Generates the three-dimensional coordinates of a fracture pathway 
        in the subsurface.  Creates interpolation functions xs and ws, which
        return the (x, y, z) coordinate of the centerline of the fracture and
        the aperature slot-width given any distance s along a fracture 
        pathway.  Results of this function are stored in new `SlotFracture`
        object attributes.
        
        Attributes
        ----------
        Du : float
            Pseudo-diffusivity of the random walk model, equal to D / u and
            taken from a fit to the data in Santillian et al. (2017)
        xp : ndarray
            Coordinates of the nodes of the centerline of each point in the
            random-walk model of the slot path
        sp : ndarray
            Path length (m) along the trajectory xp
        ap : ndarray
            Aperture size (m) at each point along the trajectory xp
        s_max : float
            Total length of the random-walk path
        xs : `interp1d`
            Interpolation function that returns the x, y, z coordinate of a 
            point given its distance s along the random-walk pathway
        ws : `interp1d`
            Interpolation function that returns the slot-width (aperture, m)
            of a point given its distance s along the random-walk pathway
        sim_stored : bool
            Flag indicating that a simulation has not yet been run
        
        """
        # Echo the progress to the screen
        if self.full_echo:
            print('\n    -- Generating Fracture Pathway for a Slot Fracture --')
            print('\n    Generating slot path from %g (m) to %g (m)' % 
                ((self.Hs + self.H, self.H)))
                
        # Compute the psuedo-diffusivity D/u
        self.Du = 340 * self.lc * self.Cv**2 + 0.65
    
        # Create a network of line segments along the centerline of the 
        # fracture
        if self.random_walk:
            self.sp, self.xp = random_walk_network(self.x0, self.H, self.Hs,
                self.Du, self.delta_s, self.full_echo)
        else:
            self.sp, self.xp = deterministic_network(self.x0, self.H, self.Hs, 
                self.Ls, self.delta_s, self.profile, self.full_echo) 
            
        # Get aperture size along the fracture pathway
        ap = np.zeros((len(self.sp), 2))

        if self.full_echo:
            print('\n    Filling in properties of the fracture pathway:')
        psteps = 10
        for i in range(len(self.sp)):
            
            # Look up the aperture size at this point along the path
            ap[i,:] = self.profile.get_values(self.sp[i], 
                ['aperture_filled_by_gas', 'aperture_filled_by_oil'])
                        
            # Echo progress to the screen
            if i % psteps == 0. and self.full_echo:
                print('        Depth : %g (m), Node:  %d of %d, a: %g (mm)' 
                    % (self.xp[i,2], i, len(self.sp) - 1, 
                    1000 * np.sum(ap[i,:])))
        
        # Store the results in the object attributes
        self.ap = ap
        self.s_max = self.sp[-1]
        
        # Create an interpolator for the x-coorindate of any s-value
        from scipy.interpolate import interp1d
        fill_value = (self.xp[0,:], self.xp[-1,:])
        self.xs = interp1d(self.sp, self.xp, axis=0, fill_value=fill_value,
            bounds_error=False)

        # Create an interpolator for the area of any segment
        fill_value = (self.ap[0,:], self.ap[-1,:])
        self.ws = interp1d(self.sp, self.ap, axis=0, fill_value=fill_value,
            bounds_error=False)
        
        # Set a flag indicating that no simulation has yet been conducted 
        # on this fracture pathway
        self.sim_stored = False
    
    def get_x(self, s):
        """
        Find the x, y, z coordinates of a position along the fracture.
        
        Parameters
        ----------
        s : float
            Position along the fracture path (m)
        
        Returns
        -------
        xs : ndarray
            An array of positions (x, y, z) along the fracture path:  `x` and
            `y` are horizontal coordinate of the fracture centerline and `z`
            is the depth below the seabed (m).
        
        """
        return self.xs(s)

    def get_xsec_area(self, s):
        """
        Find the flow cross-sectional area for each phase
        
        Parameters
        ----------
        s : float
            Position along the fracture path (m)
        
        Returns
        -------
        Ax : ndarray
            An array of cross-sectional areas, the first value for gas and
            the second value for oil (m^2).
        
        """
        return self.ws(s) * self.Lx
    
    def get_width(self, s):
        """
        Find the fracture width for each phase
        
        Parameters
        ----------
        s : float
            Position along the fracture path (m)
        
        Returns
        -------
        ws : ndarray
            The fracture width corresponding to each phase of the mixture,
            the first value for gas and the second value for oil (m).
        
        """
        return self.ws(s)

    def get_surface_area(self, s, Vg, Vo):
        """
        Find the mass-transfer surface area
        
        This method applies to a Lagrangian element with a total volume of
        `Vg` plus `Vo`.  The mass transfer occurs across the horizontal walls
        of this element.  
        
        Parameters
        ----------
        s : float
            Position along the fracture path (m)
        Vg : float
            The volume of gas in this parcel (m^3)
        Vo : float
            The volume of oil in this parcel (m^3)
        
        Returns
        -------
        As : ndarray
            The surface area across which mass transfer is occurring for 
            each phase, the first value for gas and the second value for
            oil (m^2)
        
        """
        # Get the aperture filled by gas and oil
        w = self.ws(s)
        
        # Get the total height of this element
        L = (Vg + Vo) / (np.sum(w) * self.Lx)
        
        # Compute the exposed area of each phase assuming they are side-by-
        # side in the slot and exposed on one side to a length L...recall
        # that `w` is a vector.
        return (2. * w + self.Lx) * L
        
    def return_all(self, s, Vg, Vo):
        """
        Return all geometric properties of the current location 
        
        Returns all geometric properties (position, surface area, width,
        and cross-sectional area) while minimizing calls to the interpolation
        functions.
        
        Parameters
        ----------
        s : float
            Position (m) along the fracture pathway in path-coordinates
        Vg : float
            The volume of gas in this parcel (m^3)
        Vo : float
            The volume of oil in this parcel (m^3)
        
        Returns
        -------
        xs : ndarray
            Vector of position (x, y, z in meters) of the present path point
            in Cartesian space
        ws : ndarray
            Width (m) of the fracture aperture for gas and oil at the present
            location
        Ax : ndarray
            Cross-sectional area (m^2) of the fracture for gas and oil 
            at the present location 
        As : ndarray
            Surface area of exposed surface (m^2) between the fracture and the
            exposed rock for gas and oil for the given element volumes
        
        """
        # Interpolate the position
        xs = self.get_x(s)
        
        # Interpolate the slot width
        ws = self.get_width(s)
        
        # Compute the cross-sectional area
        Ax = self.get_xsec_area(s)
        
        # Compute the surface area exposed to rock
        As = self.get_surface_area(s, Vg, Vo)
        
        return (xs, ws, Ax, As)
        
    def regenerate_network(self):
        """
        Create a new fracture network with the same network properties
        
        Because the random-walk network pathways are generated using 
        random number generators, there are an infinite number of networks
        with the same properties.  This method generates a new network 
        pathway with the present properties for the fracture network
        
        """
        # Generate a new fracture path
        self._gen_fracture_path()
            
    def show_network(self, fig=1, clearFig=True):
        """
        Plot the fracture network
        
        Parameters
        ----------
        fig : int, default=1
            Figure number to create
        clearFig : bool, default=True
            Boolean parameter stating whether or not to clear the figure
            data before plotting the network
        
        """
        show_network(self.xp, fig, clearFig)
        
    
# -----------------------------------------------------------------------------
# ---------- Functions used by subsurface fracture model classes --------------
# -----------------------------------------------------------------------------
    

# -----------------------------------------------------------------------------
# Functions to create a wandering fracture pathway
# -----------------------------------------------------------------------------

def random_walk_network(x0, H, Hs, Du, delta_z, random_walk, full_echo):
    """
    Generate a fracture pathway
    
    Generate a fracture pathway that either matches data from a hydraulic
    model run or that is generated from a random-walk process.
    
    Parameters
    ----------
    x0 : np.array
        Planar (x, y) coordinate (m) for the origin of the fracture path
    H : float
        Depth (m) at the seafloor
    Hs : float
        Thickness (m) of the rock matrix between the petroleum reservoir
        supplying the fracture and the seafloor.
    Du : float
        Pseudo-diffusivity of the random walk model, equal to D / u and
        taken from a fit to the data in Santillian et al. (2017)
    delta_z : float
        Vertical step size to use along the fracture pathway (m)
    full_echo : bool, default=True
        Flag indicating whether to print the full progress to the screen
        or to minimize the printed output during the simulation.
    
    """
    # Create an empty list to hold the x, y, z coordinate of the centerline
    # of the fracture path
    x = []
    
    # Add the origin
    x.append(np.array([x0[0], x0[1], H + Hs]))
    
    # Import the random number generator
    from scipy.stats import norm
    mu = 0.
    sigma = 1.
    
    # Tell the user the type of network that will be created
    if full_echo:
        print('    Creating a random-walk network...')
   
    # Find points along the fracture network until we reach the seabed
    psteps = 10
    k = 0
    while x[-1][2] > H:
        
        # Generate the next point along the trajectory...First, the random step
        x_new = np.zeros(3)
        r = norm.rvs(mu, scale=sigma, size=3)
        x_new[:2] = x[-1][:2] + r[:2] * np.sqrt(Du * delta_s)
    
        # Then, the deterministic, pseudo-advection step
        x_new[2] = x[-1][2] - delta_z
        
        # Append this point to the network
        x.append(x_new)
        k += 1
        
        # Print the progress to screen
        if k % psteps == 0 and full_echo:
            print('        -> Adding step %d at depth %g (m)' % (k, x[-1][2]))
    
    # Convert to a numpy array
    x = np.array(x)
    
    # Ensure the final point is exactly at the mudline
    dl = (H - x[-2,2]) / (x[-1,2] - x[-2,2])
    if dl != 0:
        x[-1,:] = dl * (x[-1,:] - x[-2,:]) + x[-2,:]
    
    # Compute the path length along this network
    s = np.zeros(x.shape[0])
    for i in range(1,len(x)):
        s[i] = s[i-1] + np.sqrt(np.sum((x[i,:] - x[i-1,:])**2))
    
    # Echo progress to screen
    if full_echo:
        print('        Created network with %d nodes' % k)
    
    return (s, x)
    
def deterministic_network(x0, H, Hs, Ls, delta_s, profile, full_echo):
    """
    Create a fracture network with known properties
    
    Create a fracture network from a known pathway
    
    Parameters
    ----------
    x0 : np.array
        Planar (x, y) coordinate (m) for the origin of the fracture path
    H : float
        Depth (m) at the seafloor
    Hs : float
        Thickness (m) of the rock matrix between the petroleum reservoir
        supplying the fracture and the seafloor.
    Ls : float
        Length (m) of the fracture pathway through the rock layer
    delta_s : float
        Vertical step size to use along the fracture pathway (m)
    profile : `ambient.Profile`
        An `ambient.Profile` object that contains ambient property data for the
        boundary conditions controlling the simulation. This database must at
        least contain entries for temperature (K), pressure (Pa), and salinity
        (psu). It may also include data for fracture aperture (m), gas
        saturation (--), and the concentrations of dissolved compounds in the
        pore waters.
    full_echo : bool, default=True
        Flag indicating whether to print the full progress to the screen
        or to minimize the printed output during the simulation.
    
    """    
    # Create the s-coordinate system
    s = np.arange(0, Ls, delta_s)
    
    # Ensure the final point is exactly at a length Ls fromm the origin
    if s[-1] != Ls:
        s = np.hstack((s, np.array([Ls])))
    
    # Create an array to hold the x, y, z data of the fracture path
    x = np.zeros((len(s), 3))
    
    # Tell the user the type of network that will be created
    if full_echo:
        print('    Creating a deterministic network for input data...')
   
    # Figure out if this is a meandering pathway
    if Hs == Ls:
        # This is a vertical fracture
        x[:,0] = x0[0]
        x[:,1] = x0[1]
        x[:,2] = H + Hs - np.copy(s)
    
    else:
        # This is a meandering fracture.
        for i in range(len(s)):
            x[i,:] = profile.get_values(s[i], ['x', 'y', 'z'])
    
    # Echo progress to screen
    if full_echo:
        print('        Created network with %d nodes' % len(s))
    
    return (s, x)
    
    
# -----------------------------------------------------------------------------
# Functions plot data in the module classes
# -----------------------------------------------------------------------------

def show_network(xp, fig, clearFig):
    """
    Plot the coordinates of the fracture network defined by xp
    
    """
    # Create the figure
    plt.figure(fig, figsize=(11,6))
    if clearFig:
        plt.clf()
    
    # Set up some formatting to show the start and end of each path
    marker_fmt = {'markerfacecolor':'w', 'label':'_no_legend_'}
    
    # Create two subplots...first the x-z and y-z plane
    ax = plt.subplot(121)
    ax.plot(xp[:,0], xp[:,2], 'b-', label='Easterly path')
    ax.plot(xp[:,1], xp[:,2], 'g-', label='Northerly path')
    ax.legend()
    # Plot the start and end points
    ax.plot(xp[0,0], xp[0,2], 'ko', **marker_fmt)
    ax.plot(xp[-1,0], xp[-1,2], 'ko', **marker_fmt)
    ax.plot(xp[0,1], xp[0,2], 'ko', **marker_fmt)
    ax.plot(xp[-1,1], xp[-1,2], 'ko', **marker_fmt)
    # Format and label the axes
    ax.invert_yaxis()
    ax.set_xlabel('Distance, (m)')
    ax.set_ylabel('Depth, (m)')
    
    # and also the x-y plane
    ax = plt.subplot(122)
    ax.plot(xp[:,0], xp[:,1], 'm-')
    # Plot the start and end points
    ax.plot(xp[0,0], xp[0,1], 'ko', **marker_fmt)
    ax.plot(xp[-1,0], xp[-1,1], 'ko', **marker_fmt)
    # Format and label the axes
    ax.set_xlabel('Easterly distance, (m)')
    ax.set_ylabel('Northerly distance, (m)')
    
    plt.show()

def plot_state_space(t, y, y_local, fracture, p, fig, clf):
    """
    docstring for plot_state_space
    
    """
    # Extract the state-space variables
    s = y[:,0]
    m = y[:,1:-1]
    h = y[:,-1]
    
    # Convert heat to temperature
    T = np.zeros(h.shape)
    for i in range(len(T)):
        T[i] = h[i] / (p.cp * np.sum(m[i,:]))
    
    # Plot the variables
    plt.figure(fig, figsize=(11,9))
    if clf:
        plt.clf()
    
    # Plot position
    ax = plt.subplot(131)
    ax.plot(t / 3600., s)
    ax.set_xlabel('Time, (hrs)')
    ax.set_ylabel('Distance, (m)')
    
    # Plot the masses
    ax = plt.subplot(132)
    ax.semilogx(m, s)
    ax.set_xlabel('Mass, (kg)')
    ax.legend(y_local.composition)
    
    # Plot the temperature
    ax = plt.subplot(133)
    ax.plot(T - 273.15, s)
    ax.set_xlabel('Temperature, (deg C)')
    
    plt.show()

def plot_component_map(t, y, derived_vars, parcel, fracture, p, comps, 
    norm_comp, fig, clf):
    """
    docstring for plot_component_map
    
    """
    # Import tool for shading lines by data values
    from matplotlib.collections import LineCollection
    
    # Extract the state-space variables
    s = y[:,0]
    h = y[:,-1]
    
    # Get the x,y,z coordinates...set the horizontal point to zero at the
    # base
    x = np.zeros((len(t), 3))
    for i in range(len(t)):
        x[i,:] = fracture.get_x(s[i])
        
    # Set the initial horizontal coordinates to (0,0)
    x[:,0] = x[:,0] - x[0,0]
    x[:,1] = x[:,1] - x[0,1]
    
    # Get the indices to the components
    im = [parcel.composition.index(comp) for comp in comps if comp in 
        parcel.composition]
    
    # Get the component masses for the selected components
    m = np.zeros((len(t), len(comps)))
    for i in range(len(t)):
        m[i,:] = y[i,1:-1][im]
    
    # Compute the fraction remaining for each component
    mf = np.zeros((len(t), len(comps)))
    for i in range(len(t)):
        mf[i,:] = 1. - (m[0,:] - m[i,:]) / m[0,:]
    
    # Get the fraction of gas
    alpha = derived_vars[:]
    
    # Figure out the figure size and number of subplots
    if len(comps) + 1 >= 5:
        cols = 5
    else:
        cols = len(comps) + 1
    if cols == 5:
        rows = int((len(comps) + 1) / cols)
        if (len(comps) + 1) % cols > 0:
            rows += 1
    else:
        rows = 1
    figsize = (2.5 * cols, 4 * rows)
    
    # Plot each component one at a time
    figure = plt.figure(fig, figsize=figsize)
    if clf:
        plt.clf()
    
    # Component masses
    add_bar = True
    for i in range(len(comps)):
        ax = plt.subplot(rows, cols, i+1)
        for j in range(2):
            points = np.array([x[:,j], x[:,2]]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            norm= plt.Normalize(0, np.max(m))
            if j == 0:
                lc = LineCollection(segments, cmap='viridis', norm=norm, 
                    label=comps[i])
            else:
                lc = LineCollection(segments, cmap='viridis', norm=norm)
            lc.set_array(m[:,i])
            line = ax.add_collection(lc)
            ax.set(xlim=(np.min(x[:,j]), np.max(x[:,j])), 
                ylim=(np.min(x[:,2]), np.max(x[:,2])))
            if add_bar:
                if cols / (i+1) == 1:
                    figure.colorbar(line, ax=ax, label='Mass, (kg)')
                    add_bar = False
            ax.set_xlabel('Distance, (m)')
            if i % cols == 0:
                ax.set_ylabel('Depth, (m)')
            ax.invert_yaxis()
            ax.legend()

    plt.tight_layout()
    plt.show()
    
    # Plot each component one at a time
    figure = plt.figure(fig+1, figsize=figsize)
    if clf:
        plt.clf()
    
    # Fraction remaining
    add_bar = True
    for i in range(len(comps)):
        ax = plt.subplot(rows, cols, i+1)
        for j in range(2):
            points = np.array([x[:,j], x[:,2]]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            norm= plt.Normalize(0, 1)
            if j == 0:
                lc = LineCollection(segments, cmap='viridis', norm=norm, 
                    label=comps[i])
            else:
                lc = LineCollection(segments, cmap='viridis', norm=norm)
            lc.set_array(mf[:,i])
            line = ax.add_collection(lc)
            ax.set(xlim=(np.min(x[:,j]), np.max(x[:,j])), 
                ylim=(np.min(x[:,2]), np.max(x[:,2])))
            if add_bar:
                if cols / (i+1) == 1:
                    figure.colorbar(line, ax=ax, 
                        label='Fraction remaining, (--)')
                    add_bar = False
            ax.set_xlabel('Distance, (m)')
            if i % cols == 0:
                ax.set_ylabel('Depth, (m)')
            ax.invert_yaxis()
            ax.legend()
    
    # And plot the fraction of gas
    ax = plt.subplot(rows, cols, i+2)
    add_bar = True
    for j in range(2):
        points = np.array([x[:,j], x[:,2]]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        if j == 0:
            norm = plt.Normalize(0, np.max(alpha))
            lc = LineCollection(segments, cmap='viridis', norm=norm, 
                label='Fraction gas, (--)')
        else:
            lc = LineCollection(segments, cmap='viridis', norm=norm)
        lc.set_array(alpha)
        line = ax.add_collection(lc)
        ax.set(xlim=(np.min(x[:,j]), np.max(x[:,j])), 
            ylim=(np.min(x[:,2]), np.max(x[:,2])))
        if add_bar:
            figure.colorbar(line, ax=ax, label='(--)')
            add_bar = False
        ax.set_xlabel('Distance, (m)')
        if (i+1) % cols == 0:
            ax.set_ylabel('Depth, (m)')
        ax.invert_yaxis()
        ax.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Normalized fraction remaining
    if not isinstance(norm_comp, type(None)):
        
        # Plot the normalized losses one at a time
        figure = plt.figure(fig+2, figsize=figsize)
        if clf:
            plt.clf()
        
        # Get the index to the component to use for normalization
        ic = comps.index(norm_comp)
        
        # Compute the fraction lost of each component
        fl = np.zeros((len(t), len(comps)))
        for i in range(len(t)):
            fl[i,:] = 1. - mf[i,:]
        
        # Normalize by the selected component and plot
        for i in range(len(comps)):
            fl[:,i] = fl[:,i] / fl[:,ic]
            
            ax = plt.subplot(rows, cols, i+1)
            ax.plot(fl[:,i] * 100., x[:,2], label=comps[i])
            ax.set_xlabel('Normalized loss, (%)')
            ax.set_ylabel('Depth, (m)')
            ax.invert_yaxis()
            ax.legend()
        
        plt.tight_layout()
        plt.show()
        
def plot_fate_diagrams(t, y, derived_vars, parcel, fracture, p, comps, 
    norm_comp, fig, clf):
    
    def logpolar(ax, theta, r_, min10, max10, bullseye=0.3, **kwargs):
        r = np.log10(r_) - min10 + bullseye
        ax.plot(theta, r, '.-', **kwargs)
        l = np.arange(np.floor(min10), max10)
        ax.set_rticks(l - min10 + bullseye) 
        ax.set_yticklabels(["1e%d" % x for x in l])
        ax.set_rlim(0, max10 - min10 + bullseye)
        return ax
        
    # Extract the state-space variables
    s = y[:,0]
    h = y[:,-1]
        
    # Get the indices to the components
    im = [parcel.composition.index(comp) for comp in comps if comp in 
        parcel.composition]
    
    # Get a corresponding angle for each component in a polar coordinate
    # system
    theta = np.arange(0, 360, 360/len(comps)) * np.pi/180.
    
    # Create corresponding tick marks
    grids = np.arange(0, 360, 360/len(comps))
    
    # Get the component masses and mole fractions for the selected components
    m = np.zeros((len(t), len(comps)))
    xi = np.zeros((len(t), len(comps)))
    for i in range(len(t)):
        m[i,:] = y[i,1:-1][im]
        xi[i,:] = parcel.fluid.mol_frac(y[i,1:-1])[im]
    
    # Compute the fraction removed
    mf = np.zeros((len(t), len(comps)))
    for i in range(len(t)):
        mf[i,:] = (m[0,:] - m[i,:]) / m[0,:]
    
    # Get the fraction of gas
    alpha = derived_vars[:]
        
    # Plot the composition at the reservoir and seafloor
    figure = plt.figure(fig)
    if clf:
        plt.clf()
    
    ax = plt.subplot(polar=True)
    lines, labels = plt.thetagrids(grids, comps)
    
    # Plot the data
    logpolar(ax, theta, xi[0,:], -5, 0, label='Reservoir')
    logpolar(ax, theta, xi[-1,:], -5, 0, label='Seafloor')
    
    # Add the legend and title
    plt.legend()
    plt.title('Mole fraction of each compound')
    
    plt.show()

    # Plot the fraction lost from the reservoir to the seafloor
    figure = plt.figure(fig+1)
    if clf:
        plt.clf()
    
    ax = plt.subplot(polar=True)
    lines, labels = plt.thetagrids(grids, comps)
    
    # Create appropriate labels
    lines, labels = plt.thetagrids(grids, comps)
    
    # Plot the data
    logpolar(ax, theta, mf[-1,:], -5, 0)
    
    # Add the title
    plt.title('Mass fraction lost through fracture')
    
    plt.show()

def plot_isotopic_ratio(y, fracture, composition, comp, fig, clf):
    """
    Plot the isotopic ratio of component `comp`
    
    """
    # Open the figure for plotting
    plt.figure(fig)
    if clf:
        plt.clf()
        
    # Compute the isotopic ratio at each position
    s = y[:,0]
    m = y[:,1:-1]
    m_ch4 = m[:,composition.index(comp)]
    m_ch4_13c = m[:,composition.index(comp+'_13c')]
    from pyfrac import eos_tools
    del_13c = eos_tools.del_13c(m_ch4, m_ch4_13c)
    
    # Get the depth coordinate
    m,n = y.shape
    x = np.zeros((m, 3))
    for i in range(m):
        x[i,:] = fracture.get_x(s[i])
        
    # Create the plot
    plt.plot(del_13c, x[:,2])
    plt.xlabel('Delta 13C Methane, (per mill)')
    plt.ylabel('Depth, (m)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
    
