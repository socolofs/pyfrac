"""
model_coupling.py
-----------------

This module is the main interface to `pyfrac` and provides classes to set up and run hydraulic model simulations, fate model simulations, and coupled 
simulations of the hydraulic and fate models together.  This module supports
both the Siahaan Steady State Model (`siahaan_model` module) and the unsteady
UT Fracture Model (`ut_model` module).  The user can run the hydraulic models
with constant petroleum fluid composition (i.e., not coupled to the fate 
model) or by coupling the model to the fate calculation.  The fate model is 
run offline between iterations or time steps of the hydraulic model.  The 
hydraulic model is automatically updated with the evolving composition 
predicted by the fate module through the coupling step.  

"""
# S. Socolofsky, Texas A&M University, April 2025, <socolofs@tamu.edu>

from pyfrac import fate_model, fate_tools, eos_tools, siahaan_tools
from pyfrac import siahaan_model, ut_model

import numpy as np


class CoupledModel(object):
    """
    Base class for controlling model simulations
    
    This base class provides functionality needed by coupling to either
    hydraulic model.  It is not expected that a user would use this class 
    to create objects.  Instead, using the `CoupledSHModel` or the 
    `CoupledUTModel` classes to create model objects for either the Siahaan
    steady-state model or the UT Unsteady Fracture Model, respectively.
    
    Parameters
    ----------
    geo_sequence : list
        A list of `siahaan_model.FractureRock` objects that contain the rock
        properties.
    oil : `dbm.FluidMixture`
        A `FluidMixture` object from the `dbm` module of `tamoc` that contains
        the thermodynamic properties of the petroleum fluid and the equations
        of state
    res_mass_frac : ndarray
        Mass fractions of each component of the oil mixture at reservoir
        conditions
    fp_type : int
        A flag indicating which phase of the petroleum fluid to track (0: gas, 
        1: liquid, 2: mixed-phase).  Presently, the Siahaan steady-state model
        can only handle types 0 and 1; the unsteady UT Fracture Model allows
        mixed phase petroleum (three phases of gas, oil, and water).
    qw : float
        The volume flux (m^3/m^2/s) of water exiting the seabed from the 
        fracture at steady state
    qg : float
        The volume flux (m^3/m^2/s) of gaseous petroleum entering the fracture 
        at steady state
    qo : float
        The volume flux (m^3/m^2/s) of liquid petroleum entering the fracture
        at steady state
    qt : float
        The geothermal heat flux entering the fracture at steady state
        (W/m^2).  Currently, this is only used by the unsteady UT Fracture
        Model.  If only using the Siahaan hydraulic model, this parameter
        can be set to `None`.
    t_diss : float
        The dissolution time scale (days) to use in the mass transfer 
        calculations of the fate model.  If `None`, then the default value
        in the fate model `ModelParams` class will be used.
    tau : float
        The tortuosity (m/m) to use in the fate model.  If `None`, then the
        default value in the fate model `ModelParams` class will be used. 
    full_echo : Bool, default=False
        A flag indicating whether to echo all messages to the screen or
        to only echo critical messages.
            
    """
    def __init__(self, geo_sequence, oil, res_mass_frac, fp_type, qw, qg, qo, 
        qt, t_diss, tau, full_echo):
        
        super(CoupledModel, self).__init__()
    
        # Store the input variables
        self.geo_sequence = geo_sequence
        self.oil = oil
        self.res_mass_frac = res_mass_frac
        self.fp_type = fp_type
        self.qw = qw
        self.qg = qg
        self.qo = qo
        self.qt = qt
        self.t_diss = t_diss
        self.tau = tau
        self.full_echo = full_echo
                
        # Set up the model parameters for the fate model
        self.p_fate = fate_model.ModelParams(t_diss=self.t_diss, 
            tortuosity=self.tau)
        self.composition = self.oil.composition
        
        # Create a fate model object that can handle running the rate model
        # from within the hydraulic model
        self.fate_model = FateModel(self.oil, self.res_mass_frac, 
            self.fp_type, self.p_fate, self.full_echo)
        
        # Set the sim-stored flags to false
        self.hydr_sim_stored = False
        self.fate_sim_stored = False
        
     
    def plot_hydr_model(self, fig=1, clf=True):
        """
        Plot the hydraulic model output
        
        Plot the standard state-space variables plot from the hydraulic model
        starting at figure number `fig`.  The flag `clf` determines whether the
        figure should be cleared before plotting.
        
        Parameters
        ----------
        fig : int, default=1
            Figure number to start plots
        clf : bool, default=True
            Flag indicating whether to clear the figures before plotting
        
        """
        if isinstance(self, CoupledSHModel):
            # Plot the Siahaan model state space
            self.hydr_model.plot_state_variables(fig, clf)
        
        else:
            # Plot the UT model default plots
            self.hydr_model.plot_profiles(fig, clf)
            indx = len(self.hydr_model.t) - 1
            self.hydr_model.plot_profile(fig+1, indx, True, clf)
            
            # And the complementary plots to the SH model
            self.hydr_model.plot_state_variables(fig + 4, clf)
        
    
    def plot_fate_model(self, fig=10, clf=True, comps=None, norm_comp=None,    
        ch4_13c_name='C1_13c'):
        """
        Plot the fate model output
        
        Plot the standard state-space variables plot from the fate model
        starting at figure number `fig`.  The flag `clf` determines whether the
        figure should be cleared before plotting.
        
        Parameters
        ----------
        fig : int, default=10
            Figure number to start plots
        clf : bool, default=True
            Flag indicating whether to clear the figures before plotting
        comps : list, default=None
            A list of string names of the modeled chemical components and
            pseudo-components that should be included in each component plot.  
            If `None`, then all modeled components will be plotted.
        norm_comp : str
            A component that should be used to normalize the mass losses.  If
            `None`, then a normalized plot will not be produced.
        ch4_13c_name : str, default='C1_13c'
            String name of the oil component for the 13C isotope of methane.
    
        """
        # Check if the fate model has been run yet
        if self.fate_model.sim_stored:
            # Plot the state space
            self.fate_model.model.plot_state_space(fig, clf)
        
            # Also plot the components map
            self.fate_model.model.plot_component_map(comps, norm_comp, 
                fig+1, clf)
        
            # Also plot the fate diagram
            self.fate_model.model.plot_fate_diagrams(comps, norm_comp, 
                fig+4, clf)
                
            # Finally, plot the isotopic ratio if computed
            if ch4_13c_name in self.composition:
                self.fate_model.model.plot_isotopic_ratio(
                    fig=fig+5, clf=clf, comp=ch4_13c_name[:-4]
                )
        
        else:
            # Tell the user to run the model
            print('\nERROR:  No fate model results available to plot.')
            print('        Run the fate model simulation first.\n')
        
        return
        
    def plot_rock_profiles(self, fig=20, clf=True):
        """
        Plot profiles of rock properties
        
        Use the `geo_sequence` object common to both coupled models to plot
        profiles of rock properties, including horizontal offset along the
        fracture path, ambient profiles of temperature, salinity, and 
        hydrostatic pressure, minimum principle rock stress, modulus of
        elasticity, compressibility factor, and the fracture width at 
        hydrostatic pressure.
        
        Parameters
        ----------
        fig : int, default=20
            Figure number of plot
        clf : bool, default=True
            Flag indicating whether to clear the figures before plotting
        
        """
        # Plot the profiles
        self.geo_sequence[0].plot_profiles(fig, clf)
        
    def write_results(self, base_fname):
        """
        Write the simulation results to files
        
        Write the simulation results to two files:  one file contains the 
        hydraulic model data (`_hydr.txt`) and the other file contains the
        fate model data ('fate.txt).  Both files will be written on the 
        same numerical grid at the hydraulic model.
        
        Parameters 
        ----------
        base_name : str
            Base file name (with optional relative or absolute path) to use
            for constructing the final file names.
        
        """
        # Get the numerical grid for the hydraulic model
        s_hyd = self.hydr_model.s
        
        # Write the hydraulic model output
        self.hydr_model.write_results(base_fname + '_hydr.txt')
        
        # Write the fate model output
        self.fate_model.model.write_results(base_fname + '_fate.txt', s_hyd)
        

class CoupledSHModel(CoupledModel):
    """
    Main class for handling couples simulations with the steady-state model
    
    This is the main class for handling simulations between the Siahaan 
    steady state hydraulic model and the fate model.
    
    Parameters
    ----------
    geo_sequence : list 
        A list of `siahaan_model.Fracture_Rock` objects that contain the 
        properties of the fractured rock sequences
    oil : `dbm.FluidMixture`
        A `FluidMixture` object from the `dbm` module of `tamoc` that contains
        the thermodynamic properties of the petroleum fluid and the equations
        of state
    res_mass_frac : ndarray
        Mass fractions of each component of the oil mixture at reservoir
        conditions
    fp_type : int
        A flag indicating which phase of the petroleum fluid to track (0: gas, 
        1: liquid, 2: mixed-phase).  Presently, the Siahaan steady-state model
        can only handle types 0 and 1; the unsteady UT Fracture Model allows
        mixed phase petroleum (three phases of gas, oil, and water).
    qw : float
        The volume flux (m^3/m^2/s) of water exiting the seabed from the 
        fracture at steady state
    qp : float
        The volume flux (m^3/m^2/s) of petroleum fluid exiting the seabed from 
        the fracture at steady state
    delta_s : float
        The nominal step size along the fracture path to use in creating the 
        hydraulic model numerical grid (m)
    dx : float, default=1.
        Length of the model domain normal to the fracture, m
    dy : float, default=1.
        Length of the model domain along the fracture, m
    t_diss : float, default=None
        The dissolution time scale (days) to use in the mass transfer 
        calculations of the fate model.  If `None`, then the default value
        in the fate model `ModelParams` class will be used.
    tau : float, default=None
        The tortuosity (m/m) to use in the fate model.  If `None`, then the
        default value in the fate model `ModelParams` class will be used.
    full_echo : Bool, default=False
        A flag indicating whether to echo all messages to the screen or
        to only echo critical messages.

    """
    def __init__(self, geo_sequence, oil, res_mass_frac, fp_type, qw, qp,
        delta_s, dx=1., dy=1., t_diss=None, tau=None, full_echo=False):
        
        # Set the petroleum flux to the corresponding phase
        if fp_type == 0:
            # This is a single-phase gas model
            qg = qp
            qo = 0.
        elif fp_type == 1:
            # This is a single-phase liquid oil model
            qg = 0.
            qo = qp
        else:
            # The mixed-phase model is not implemented for Siahaan yet
            print('ERROR:  The Siahaan model does not yet support mixed-')
            print('        phase petroleum.  Specify fp_type = 0 or 1.')
            return 
        
        # The Siahaan Model does not track heat
        qt = None
        
        # Pass input arguments to the base class CoupledModel
        super(CoupledSHModel, self).__init__(geo_sequence, oil, res_mass_frac, 
            fp_type, qw, qg, qo, qt, t_diss, tau, full_echo)
            
        # Store the remaining input arguments
        self.geo_sequence = geo_sequence
        self.qp = qp
        self.delta_s = delta_s
        self.dx = dx
        self.dy = dy
        
        # Create the hydraulic model object
        self.hydr_model = siahaan_model.TwoPhaseModel(self.geo_sequence)
        
        # Record whether the hydraulic and fate models have been run
        self.hydr_sim_stored = False
        self.coupled_sim_stored = False

    def simulate(self, max_iter_bc=10, toler_bc=1.e-3, max_iter_coupled=15,
        toler_coupled=1.e-3):
        """
        Simulate the coupled models to match the given boundary conditions
        
        Run the Siahaan hydraulic model coupled to the fate model for
        steady-state petroleum flux through a subsurface fracture.  This 
        method uses two types of iteration.  
        
        First, we must iterate the full model solution until the appropriate
        boundary conditions are matched. Both the hydraulic and fate models are
        solved using an initial-value problem approach, but initialized from
        opposite ends of the fracture: the hydraulic model is initialized at
        the seafloor and the fate model at the reservoir. This class method
        uses the shooting method to estimate the amount of extra petroleum mass
        to inject at the reservoir into the fate model in order to produce the
        initial condition used by the hydraulic model at the seafloor.
        
        Second, the hydraulic model predicts a steady state for a given
        hydraulic model solution, but the hydraulic model mass transfer depends
        on the hydraulic properties of the fracture which sets the advection
        speed. Hence, we must iterate between the models until the hydraulic
        model solution given by one run of the fate model produces the same
        fate model output as that used to drive the hydraulic model.  
        
        The two parameters `max_iter_bc` and `toler_bc` control the first 
        type of iteration required to match the boundary conditions.  The
        two parameters `max_iter_coupled` and `toler_coupled` control the
        iteration to get converged solutions of the hydraulic and fate models
        that match.
        
        Parameters
        ----------
        max_iter_bc : int, default=10
            Maximum number of iterations of the shooting method in the search
            to match the given boundary condition at the seabed
        toler_bc : float, default=1.e-3
            An acceptable value for the absolute relative error between the 
            model prediction and the provided boundary condition for the 
            seabed mass flux
        max_iter_coupled : int, default=100
            Maximum number of iterations for running through the hydraulic
            and fate models in search of a converged solution of the coupled
            models.  
        toler_coupled : float, default=1.e-3
            An acceptable value for the absolute relative error between the
            computed mass flux of any component of the oil mixture at any 
            position in the hydraulic model grid. 
        
        Returns
        -------
        err : float
            Error in the last iteration of the boundary condition loop.  This 
            metric reports the fractional difference in the mass flux added
            at the base of the fate model between the last two simulations.
        iteration : int
            Number of iterations for the shooting method iteration to converge
            the model boundary conditions.
        
        """
        # Store the user settings
        self.max_iter_bc = max_iter_bc
        self.toler_bc = toler_bc
        self.max_iter_coupled = max_iter_coupled
        self.toler_coupled = toler_coupled
        
        # Create lists to store the added mass flux at the reservoir and the
        # error in the seabed volume flux
        dm = []
        dq = []
        
        # Print progress to the screen
        print('\nSearch for petroleum flux at base:  initial state')

        # Run the coupled simulations with a mass offset of zero in order to
        # get an initial guess for the needed mass offset
        dm.append(0.)
        dm_needed, d_qp0 = self._get_converged_models(dm[-1])
        
        # Add the present estimated mass flux needed and new volume flux error
        # to the lists
        dm.append(dm_needed)
        dq.append(d_qp0)
        
        # Search for the required mass offset and a converged, coupled solution
        iteration = 0
        err = self.toler_bc * 10.
        while err > self.toler_bc and iteration < self.max_iter_bc:
            
            # Print progress to the screen
            print('\nSearch for petroleum flux at base, iteration %d'
                % (iteration))
            
            # Run the coupled simulation using the recommended mass offset
            dm_needed, d_qp0 = self._get_converged_models(dm[-1])
            
            # Save the present model offset
            dq.append(d_qp0)
            
            # Compute the present error in the mass offset
            if not (dm[-1] == 0.):
                err = abs((dm[-1] - dm[-2]) / dm[-1])
            elif not (dm[-2] == 0.):
                err = abs((dm[-1] - dm[-2]) / dm[-2])
            else:
                err = 0.
            
            # Try to get a better estimate for the fate model offset if 
            # needed
            if err > toler_bc:
                
                # Use the secant method
                if not (dq[-1] - dq[-2]) == 0.:
                    dm.append(
                        dm[-1] - dq[-1] * (dm[-1] - dm[-2]) / \
                            (dq[-1] - dq[-2])
                    )
                else:
                    err = 0.
            
            # Update the iteration counter
            iteration += 1
        
        # Decide if a converged solution was found
        if err <= toler_bc:
            self.converged_soln = True

        # Record the convergence statistics
        self.dm = dm
        self.dq = dq
        self.err_bc = err
        self.iter_bc = iteration
        
        # Record that the coupled simulation is complete
        self.coupled_sim_stored = True
        
        return (err, iteration)
        
    def run_hydr_model(self, hydr_init=True):
        """
        Run a single pass of the hydraulic model
        
        Compute a single pass of the Siahaan steady-state hydraulic model.
        If the `hydr_init` flag is set to `True`, the model will be run 
        assuming a constant petroleum composition equal to the reservoir
        composition.  If `False`, then the petroleum composition from the
        last iteration of the fate model will be used.  Note that `hydr_init`
        can only be set to `True` if a fate model has been run at least once.
        
        Parameters
        ----------
        hydr_init : bool, default=True
            A flag indicating whether to simulate the model assuming a constant
            petroleum composition equal to the reservoir composition.  This
            flag should be true when the hydraulic model is run for the first
            time before the fate model has been run.  Once fate model solutions
            with variable petroleum composition are stored in memory, this
            method can be run with `hydr_init` set to `False`, and the current
            fate model solution will be used to find the petroleum composition
            along the fracture.
        
        Returns
        -------
        comp_m_fate : ndarray
            Array of the mass fluxes of each component of the petroleum 
            mixture with a row of values computed for each depth (kg/s)
        dm_needed : float
            Value of the mass-flux offset needed to adjust the present 
            model solution to match the given `qp_0` petroleum mass flux
            at the seabed (kg/s)
        d_qp0 : float
            The difference between the present volume flux of petroleum at the
            seabed and the desired petroleum flux (m^3/m^2/s)
        
        Notes
        -----
        This method does not return a value.  Instead, the `hydr_model` object
        of this class will be updated with the stored simulation data.
        
        """
        # Initialize the hydraulic model
        if hydr_init:
            # Initialize the hydraulic model with user-defined input data
            self.hydr_model.initialize_for_constant_masses(
                self.delta_s,
                self.qw,
                self.qp,
                self.res_mass_frac,
                self.oil,
                self.fp_type,
                dx = self.dx,
                dy = self.dy
            )
            
            # Hydraulic model has not been run...set return values to None
            comp_m_fate = None
            dm_needed = None
            d_qp0 = None
        
        else:
            # Get the present fate model solution
            mp_fate, comp_m_fate, dm_needed, d_qp0 = \
                self.fate_model.model.project_on_siahaan_model(
                    self.hydr_model.z,
                    self.qp
                )
            
            # Initialize the hydraulic model with these data
            self.hydr_model.initialize_with_fate_model_data(
                self.hydr_model.s, 
                self.hydr_model.md_w, 
                mp_fate, 
                comp_m_fate, 
                self.oil, 
                self.fp_type, 
                self.hydr_model.dx, 
                self.hydr_model.dy)            

        # Run the hydraulic model simulation
        self.hydr_model.simulate(full_echo=self.full_echo)
        
        # Set the sim-stored flag to True
        self.hydr_sim_stored = True
        
        # Return the error metrics for the boundary condition
        return (comp_m_fate, dm_needed, d_qp0)
    
    def run_fate_model(self, dm_fate=0.):
        """
        Run a single pass of the fate model
        
        Compute a single pass of the fate model.  This model requires output
        from the hydraulic model; hence, this method cannot be run before
        a simulation of the Siahaan steady-state hydraulic model is run.  This
        method will use the results of the most recent hydraulic model run
        to set the hydraulic properties for the simulation.
         
        Parameters
        ----------
        dm_fate : float, default=0.
            A mass flux (m^3/m^2/s) to add to the seafloor mass flux at the
            reservoir in order to attempt to get the fate model to match the
            seafloor mass flux after dissolution mass transfer.
         
        Notes
        -----
        This method does not return a value.  Instead, the `fate_model` object
        of this class will be updated with the stored simulation data.   
             
        """
        # Format the hydraulic model results for use in the fate model 
        hydr_header, hydr_data = self.hydr_model.prepare_model_output()
        
        # Run the fate model
        self.fate_model.simulate(hydr_header, hydr_data, dm_fate)
    
    def single_coupled_pass(self, hydr_init=True, dm_fate=0.):
        """
        Compute one pass through the hydraulic and fate model
        
        Compute the steady-state Siahaan hydraulic model with the given initial
        conditions and use that input for one iteration of the fate model.
        Because the hydraulic model is initially run assuming a constant mass
        flux at every point, and the fate model computes mass loss, the two
        models will not be converged after running this single simulation.
        
        Parameters
        ----------
        hydr_init : bool, default=True
            A flag indicating whether to initialize the hydraulic model to the
            original user-defined initial conditions (`True) or to run the
            model with conditions from the last iteration of the fate model
            (`False`)
        dm_fate : float, default=0.
            A mass flux (m^3/m^2/s) to add to the seafloor mass flux at the
            reservoir in order to attempt to get the fate model to match the
            seafloor mass flux after dissolution mass transfer.
        
        Returns
        -------
        comp_m_fate : ndarray
            Array of the mass fluxes of each component of the petroleum 
            mixture with a row of values computed for each depth (kg/s)
        dm_needed : float
            Value of the mass-flux offset needed to adjust the present 
            model solution to match the given `qp_0` petroleum mass flux
            at the seabed (kg/s)
        d_qp0 : float
            The difference between the present volume flux of petroleum at the
            seabed and the desired petroleum flux (m^3/m^2/s)
        
        """
        # Run the hydraulic model
        comp_m_fate, dm_needed, d_qp0 = self.run_hydr_model(hydr_init)
        
        # Run the fate model
        self.run_fate_model(dm_fate)
        
        # Return the component mass fluxes used by the hydraulic model
        return comp_m_fate, dm_needed, d_qp0
    
    def _get_converged_models(self, dm_fate):
        """
        Iterate the hydraulic and fate models to convergence
        
        Iterate the Siahaan steady-state hydraulic and fate models until their
        solutions converge under the assumption of a given amount of additional
        mass flux at the reservoir.
        
        The initial conditions to the models are specified by mass flux at 
        the seabed.  Because the fate model computes dissolution mass transfer
        from the reservoir to the seabed, the actual mass flux at the base of
        the fracture must be higher than that at the seabed.  This function
        runs both models until their solutions converge given one guess for 
        the correct amount of extra mass flux at the reservoir.  While the two
        models will yield a converged solution at the end of this method, the
        solution may not yet match the provided initial condition at the 
        seabed.  To get a finally converged solution that matches both (i.e.,
        converged models and seabed mass flux matching the given boundary
        conditions), use the `simulate` method.
        
        Parameters
        ----------
        dm_fate : float
            A mass flux (m^3/m^2/s) to add to the seafloor mass flux at the
            reservoir in order to attempt to get the fate model to match the
            seafloor mass flux after dissolution mass transfer.

        Returns
        -------
        dm_needed : float
            Value of the mass-flux offset needed to adjust the present 
            model solution to match the given `qp_0` petroleum mass flux
            at the seabed (kg/s)
        d_qp0 : float
            The difference between the present volume flux of petroleum at the
            seabed and the desired petroleum flux (m^3/m^2/s)
        
        """
        # Set up the iteration search
        iteration = 0
        err = 10. * self.toler_coupled
        
        # Iterate to convergence
        while err > self.toler_coupled and iteration < self.max_iter_coupled:
            
            # Print progress to the screen
            print('\n    -> Converging fracture models, iteration %d' %
                iteration)
            
            # Initialize the models to the original initial conditions
            if iteration == 0.:
                # Run the models with the user-defined initial conditions and
                # the present guess for the addition mass flux at the 
                # reservoir                
                comp_m_fate, dm_needed, d_qp0 = self.single_coupled_pass(
                    hydr_init=True,
                    dm_fate=dm_fate
                )
                
            else:
                # Run the model within re-initializing to the base state
                comp_m_fate, dm_needed, d_qp0 = self.single_coupled_pass(
                    hydr_init=False,
                    dm_fate=0.
                )
            
            # Compute the error after one full iteration
            if iteration == 0.:
                # Project these first set of fate model values on the 
                # hydraulic model
                mp_fate, comp_m_fate, dm_needed, d_qp0 = \
                    self.fate_model.model.project_on_siahaan_model(
                        self.hydr_model.z,
                        self.qp
                    )
                
                # Store these values for use at the next iteration
                mc_old = np.copy(comp_m_fate)
                m, n = mc_old.shape
            
            else:
                
                # Store the new solution
                mc_new = np.copy(comp_m_fate)
                
                # Create variables to hold the error properties
                err_i = 0.    # Present estimate for maximum error
                err_z = 0.    # Position index to maximum error
                err_comp = self.oil.composition[0]
                
                # Loop through all positions and components
                for i in range(n):
                    for j in range(m):
                        
                        # Compute the error at this grid point for this
                        # component
                        if mc_new[j,i] > 0:
                            err_local = abs((mc_new[j,i] - mc_old[j,i]) / \
                                mc_new[j,i])
                        elif mc_old[j,i] > 0:
                            err_local = abs((mc_new[j,i] - mc_old[j,i]) / \
                                mc_old[j,i])
                        else:
                            err_local = 0.
                        
                        # Keep the largest error found so far
                        if err_local > err_i:
                            # Save the error value
                            err_i = err_local
                            
                            # Get the depth where this error occurs
                            err_z = self.hydr_model.z[j]
                            
                            # Get the component having this error
                            err_comp = self.oil.composition[i]
                            
                # Keep the largest error found
                err = err_i
                
                # Store the present mass for use during the next iteration
                mc_old = np.copy(mc_new)
                
            iteration += 1

        # Record the convergence statistics
        self.err_coupled = err
        self.err_z = err_z
        self.err_comp = err_comp
        self.iter_coupled = iteration
                                
        # Return parameters describing the model convergence
        return (dm_needed, d_qp0)
    
    def create_coupled_ut_model(self, ngrids, qt=40.1e-3, Pcr=1.e6, 
        use_soln=True, include_fate=False, files_basename=None,
        oil_data_file=None, sol_data_file=None):
        """
        Create a `CoupledUTModel` of the present set-up
        
        This method sets up a `CoupledUTModel` of the present simulation
        scenario.  This method makes sure the hydraulic model has been run,
        creates the `ut_model.ModelGrid` and initializes the `CoupledUTModel`
        with the current flow rates and fate parameters, if desired.  The new 
        coupled UT model could either be run from an initial condition of 
        unfractured rock, or, from the present model solution using a 
        hotstart file. 
        
        Parameters
        ----------
        ngrids : int
            Number of grid cells to include in the `CoupledUTModel` 
            `ModelGrid`
        qt : float
            The geothermal heat flux, W/m^2.  The steady-state Siahaan model
            does not track heat transport from the reservoir; hence, this 
            parameter is not used in the `CoupledSHodel`.  The unsteady UT
            model requires this parameter.  The value supplied here will be 
            used to set up the unsteady UT model.
        Pcr : float, default=1.e6
            The critical stress necessary to fracture the rock matrix, Pa.
            This parameter is not used if the present steady-state simulation
            is passed to the UT model because the fracture will already 
            exist.  If the present solution is not to be used, and the UT 
            model will be run from unfractured initial conditions, then this
            parameter will set the fracture strength.
        use_soln : bool, default=True
            A Boolean flag indicating whether or not to include the fate 
            model solution on the `ut_model.ModelGrid` object.  If a 
            steady-state UT Model simulation is desired, set this flag to 
            `True`.  If instead a new simulation from unfractured initial
            conditions is desired, set this flag to `False`.
        include_fate : bool, default=False
            A Boolean flag indicating whether the create the hot-start file 
            from a single pass of the Siahaan hydraulic model (`False`) or 
            after converging a simulation that includes the fate model
            (`True`).
        files_basename : str, default=None
            A base file name with optional relative or absolute file path
            where the UT model grid and hot-start files should be written.
            The grid file will have '_grid.yml' appended to this base name,
            and the hot-start file will have '_start.dat' appended to this
            base name.  If set to `None`, the grid and hot-start files will
            not be written.
        oil_data_file : str
            A file name and optional relative or absolute file path to the
            oil property data used to create the present `oil` object.  If 
            a file base name is given (e.g., `files_basename` is not `None`),
            then this parameter is required to create the correct grid
            file.
        sol_data_file : str
            A file name and optional relative or absolute file path to the
            oil solubility data used to create the present `oil` object.  If 
            a file base name is given (e.g., `files_basename` is not `None`),
            then this parameter is requied to create the correct grid
            file.
        
        Returns
        -------
        coupled_ut_model : `CoupledUTModel`
            The new `CoupledUTModel` object ready to be used either with the
            `simulate_from_IC` or `simulate_from_file` methods of the 
            `CoupledUTModel` object.  To use the `simulate_from_file` method,
            be sure to include a `hotstart_fname` to write the hot-start 
            file.
        
        """
        # If the user wants to use the steady-state solution, make sure 
        # the right solution exists
        if use_soln:
            # If the user does not want to include fate, be sure to run the 
            # Siahaan model once
            if include_fate:
                # Check if the fate model was run.  If not, run the model
                if not self.fate_sim_stored:
                    print('\nNOTE:  Running the coupled steady-state')
                    print('       simulation with default model settings.')
                    print('       If a different simulation scenario is')
                    print('       desired, re-run the simulate() method')
                    print('       before calling this function.\n')
                    self.simulate()
                
            else:
                # Check whether the current stored simulation is a coupled 
                # model simulation and re-run the hydraulic model alone as
                # needed
                if self.fate_sim_stored:
                    print('\nNOTE:  Re-running the hydraulic model without') 
                    print('       fate coupling before creating UT coupled') 
                    print('       model.\n')
                    self.run_hydr_model(hydr_init=True)
                elif not self.hydr_sim_stored:
                    print('\nNOTE:  Running the hydraulic model to') 
                    print('       steady-state without fate coupling before') 
                    print('       creating coupled UT model object.\n')
                    self.run_hydr_model(hydr_init=True)
            
        # Create the UT model ModelGrid as directed
        grid_only = True
        if not isinstance(files_basename, type(None)):
            # Make sure the oil data and solubility data files were provided
            if isinstance(oil_data_file, type(None)) or \
                isinstance(sol_data_file, type(None)):
                # Cannot write grid files without oil data files
                print('\nWARNING:  You must provide the file name for the ')
                print('          oil properties and solubility to create the')
                print('          UT model grid file...creating the grid')
                print('          without writing grid or start files.\n')
            
            else:
                grid_only = False
                # Create the grid with the present model soluiton and write 
                # grid and hot-start files
                grid_file = files_basename + '_grid.yml'
                start_file = files_basename + '_start.dat'
                ut_grid = self.hydr_model.write_ut_start_files(grid_file, 
                    start_file, ngrids, oil_data_file, sol_data_file)
        
        if grid_only:
            # We are not writing a hot-start file.  Only use the present 
            # model solution if directed to by the user
            ut_grid = self.hydr_model.create_ut_model(ngrids, Pcr=Pcr,
                use_soln=use_soln)
        
        # Create the unsteady, CoupledUTModel object
        coupled_ut_model = CoupledUTModel(ut_grid, self.oil, 
            self.res_mass_frac, self.fp_type, self.qw, self.qg, self.qo, qt,
            t_diss=self.t_diss, tau=self.tau, full_echo=self.full_echo)
        
        # Return the coupled UT model object
        return coupled_ut_model
        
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
        return self.hydr_model.write_ut_start_files(grid_file, start_file, 
            ngrids, oil_data_file, sol_data_file)
    
    
class CoupledUTModel(CoupledModel):
    """
    docstring for CoupledUTModel
    
    Parameters
    ----------
    model_grid : `ModelGrid`
        A `ut_model` `ModelGrid` object that contains the rock properties
        and numerical grid to use in the simulation.
    oil : `dbm.FluidMixture`
        A `FluidMixture` object from the `dbm` module of `tamoc` that contains
        the thermodynamic properties of the petroleum fluid and the equations
        of state
    res_mass_frac : ndarray
        Mass fractions of each component of the oil mixture at reservoir
        conditions
    fp_type : int
        A flag indicating which phase of the petroleum fluid to track (0: gas, 
        1: liquid, 2: mixed-phase).  Presently, the Siahaan steady-state model
        can only handle types 0 and 1; the unsteady UT Fracture Model allows
        mixed phase petroleum (three phases of gas, oil, and water).
    qw : float
        The volume flux (m^3/m^2/s) of water exiting the seabed from the 
        fracture at steady state
    qg : float
        The volume flux (m^3/m^2/s) of gaseous petroleum entering the fracture 
        at steady state
    qo : float
        The volume flux (m^3/m^2/s) of liquid petroleum entering the fracture
        at steady state
    qt : float
        The geothermal heat flux entering the fracture at steady state
        (W/m^2).  Currently, this is only used by the unsteady UT Fracture
        Model.  If only using the Siahaan hydraulic model, this parameter
        can be set to `None`.
    t_diss : float, default=None
        The dissolution time scale (days) to use in the mass transfer 
        calculations of the fate model.  If `None`, then the default value
        in the fate model `ModelParams` class will be used.
    tau : float, default=None
        The tortuosity (m/m) to use in the fate model.  If `None`, then the
        default value in the fate model `ModelParams` class will be used.
    full_echo : Bool, default=False
        A flag indicating whether to echo all messages to the screen or
        to only echo critical messages.
    
    """
    def __init__(self, model_grid, oil, res_mass_frac, fp_type, qw, qg, qo, 
        qt, t_diss=None, tau=None, full_echo=False):
        
        # Create a geo_sequence with the present model grid.  This is only
        # used for plotting purposes; the UT model always uses the model_grid
        # during simulations
        geo_sequence = siahaan_tools.geo_sequence_from_grid(
            model_grid, fc=0.005, fp_type=fp_type)
        
        # Pass input arguments to the base class CoupledModel
        super(CoupledUTModel, self).__init__(geo_sequence, oil, res_mass_frac, 
            fp_type, qw, qg, qo, qt, t_diss, tau, full_echo)
        
        # Update some parameters of the model grid object to ensure they
        # match the present inputs
        model_grid.fluids.fluid = oil
        if isinstance(tau, type(None)):
            # Make sure the fate model uses the tortuosity of the ModelGrid
            self.p_fate.tortuosity = model_grid.fracture.tortuosity
        model_grid.mass_frac = res_mass_frac
        for i in range(model_grid.col):
            model_grid.mf_i[i,:] = res_mass_frac
        self.dx = model_grid.dz_0
        self.dy = model_grid.dy_0
        
        # Store the hydraulic model object
        self.hydr_model = model_grid
        
        # Compute the seafloor densities of water and petroleum
        self.dnw_0 = eos_tools.seawater_density(
            self.hydr_model.T[0,0] + 273.15, 
            self.hydr_model.cl[0,0] * 1000., 
            self.hydr_model.pw[0,0])
        if self.fp_type > 1:
            fp_type = 1
        else:
            fp_type = self.fp_type
        rho_p = eos_tools.petroleum_density(self.res_mass_frac, self.oil, 
                self.hydr_model.T[0,0] + 273.15, self.hydr_model.pw[0,0],
                fp_type)
        if fp_type == 0:
            self.dng_0 = rho_p
            self.dno_0 = 0.
        else:
            self.dng_0 = 0.
            self.dno_0 = rho_p
        
        # Convert the volume-flux boundary conditions to mass flux per 
        # year, as needed by the UT model.
        self.qw_ut = self.dnw_0 * self.qw * 86400. * 365.
        self.qg_ut = self.dng_0 * self.qg * 86400. * 365.
        self.qo_ut = self.dno_0 * self.qo * 86400. * 365.
        
        # The UT model defines the mass flux into the model domain at the 
        # bottom.  In order to have the same interpretation of this mass
        # flux in both the CoupledSHModel and CoupledUTModel, the bottom
        # fracture width in the UT model must be:
        self.wb = self.hydr_model.w[0,0] * (1. - self.hydr_model.fluids.swr) 
            
    def simulate_from_IC(self, out_dir='../output/', base_name='ut_coupled', 
        t_init=0., dt_ini=10., N_save=30, N_show=30, N_max=100000):
        """
        Run the hydraulic model from the initial conditions
        
        Run the UT Fracture Model alone starting from the initial conditions of
        a closed rock matrix. This method does not couple with the fate model
        because the initial fracture development and petroleum infilling is
        very unsteady, and additional perturbations caused by coupling to the
        fate model may make the simulation unstable. Use this method to produce
        hydraulic model input that is approaching a steady state, then use the
        `simulate_from_file` method to introduce model coupling to the fate
        module.
        
        Parameters
        ----------
        out_dir : str, default='../output/'
            Absolute or relative file path to the directory where output files
            should be written
        base_name : str, default='ut_coupled'
            A filename prefix to use for all hydraulic model output files.
        t_init : float, default=0.
            Initial calendar time in the model (s)
        dt_ini : float, default=10.
            Initial simulation time step (s)
        N_save : int, default=30
            Save the results to an output file every `N_save` timesteps
        N_show : int, default=30
            Print the results to the screen every `N_show` timesteps
        N_max : int, default=100000
            Maximum number of model time steps to iterate
        
        Returns
        -------
        hydr_model : `ut_model.ModelGrid`
            This method returns the unstead UT Fracture Model `ModelGrid`
            object that contains the solution obtained by the simulation
        
        
        """
        # Store these initial conditions
        self.out_dir = out_dir
        self.base_name = base_name
        self.t_init = t_init
        self.dt_ini = dt_ini
        self.N_save = N_save
        self.N_show = N_show
        self.N_max = N_max 
        
        # Run the hydraulic model...Note that the `ut_model` uses the boundary
        # fluxes in mass flux per year
        self.hydr_model.simulate(
            self.qw_ut, 
            self.qg_ut, 
            self.qo_ut, 
            self.qt,
            wb = self.wb, 
            out_dir = self.out_dir, 
            base_name = self.base_name, 
            curr_t = self.t_init, 
            dt_ini = self.dt_ini, 
            N_save = self.N_save, 
            N_show = self.N_show, 
            N = self.N_max)
        self.hydr_sim_stored = True

        return self.hydr_model

    def simulate_from_file(self, hydr_fname, out_dir='../output/', 
        base_name='ut_coupled', t_init=0., dt_init=10., N_save=30, N_show=30, 
        N_max=1000, N_init=0, use_variable_phi=False, include_fate=True, 
        N_pre_qsink=10, N_qsink_phase=10):
        """
        Run a coupled simulation starting from a file
        
        Run a coupled simulation of the unsteady UT Fracture Model and the
        fate model, initializing the hydraulic model from simulation output
        in the log file `hydr_fname`.  The fate model receives all of its
        inputs from the variables already stored in this class object and 
        from the hydraulic model simulation.  
        
        The hydraulic model will be initialized with the petroleum fluid
        composition in `mass_frac`, which should be the reservoir composition.
        After the first coupled time step, the hydraulic model will continue
        simulation, but using updated composition profiles coming from the
        fate model.
        
        For stability, it is recommended to start this simulation from an
        output file that is already at or near steady state with a constant-
        composition petroleum fluid.
        
        Parameters
        ----------
        hydr_fname : str
            String file name and optional absolute of relative file path
            to the hydraulic model hot-start file.
        out_dir : str
            Absolute or relative path to the directory where output files 
            should be saved
        base_name : str
            A string file name prefix to use to start each output file name
        t_init : float, default=0.
            Initial calendar time in the model (s)
        dt_init : float, default=10.
            Initial simulation time step (s)
        N_save : int, default=30
            Save the results to an output file every `N_save` timesteps
        N_show : int, default=30
            Print the results to the screen every `N_show` timesteps
        N_max : int, default=1000
            Maximum number of model time steps to iterate
        N_init : int, default=0
            Initial value to assign to the time step counter
        use_variable_phi : bool, default=False
            Flag indicating whether to set the porosity in the UT Fracture
            model to the default value (`False`) or to use a variable 
            value taken from the input file `hydr_fname` (`True`).  In the
            UT model, the porosity is equal to the fracture width.  With 
            either choice for this parameter, the simulation will continue
            using a fixed value or profile; the model is unstable if using
            a variable `phi` equal to the evolving fracture width.
        include_fate : bool, default=True
            Flag indicating whether to couple to the fate model of only
            compute with constant reservoir petroleum composition.
        N_pre_qsink : int, default=10
            Number of time steps to wait before activating the dissolution 
            mass losses.
        N_qsink_phase: int, default=10
            Number of time steps to distribute the initial activation of the
            dissolution mass losses.  The full mass losses from the fate model
            will be implemented in the hydraulic model after `N_pre_qsink` 
            plus `N_qsink_phase` time steps.
        
        Notes
        -----
        This method uses the `ut_model.re_simulate` method, which assumes 
        that the `ModelGrid` object already exists.  To create a consistent
        `ModelGrid` object, we open the log file, read the remaining inputs
        to the `ModelGrid` initializer and create the object.  The initial
        conditions created by that step are over-written by the data in the 
        log file once we call the `re_simulate` method.
        
        """
        # Store these input data
        self.hydr_fname = hydr_fname
        self.out_dir = out_dir
        self.base_name = base_name
        self.t_init = t_init
        self.dt_init = dt_init
        self.N_save = N_save
        self.N_show = N_show
        self.N_max = N_max
        self.N_init = N_init
        self.use_variable_phi = use_variable_phi
        self.include_fate = include_fate
        self.N_pre_qsink = N_pre_qsink
        self.N_qsink_phase = N_qsink_phase
                
        # Determine whether we should couple to the fate model        
        if self.include_fate:
            # Pass the fate model object to the simulator
            pass_fate_model = self.fate_model
        else:
            # Do not pass the fate model object to the simulator
            pass_fate_model = None
        
        # Run the hydraulic simulation      
        self.hydr_model.re_simulate(
            self.qw_ut, 
            self.qg_ut, 
            self.qo_ut,
            self.qt, 
            self.hydr_fname, 
            wb = self.wb,
            out_dir = self.out_dir, 
            base_name = self.base_name, 
            curr_t = self.t_init, 
            curr_timestep = self.N_init, 
            dt_ini = self.dt_init, 
            N_save = self.N_save, 
            N_show = self.N_show, 
            N = self.N_max, 
            use_variable_phi = self.use_variable_phi,
            fate_model = pass_fate_model, 
            N_pre_qsink = self.N_pre_qsink, 
            N_qsink_phase = self.N_qsink_phase)
        self.hydr_sim_stored = True
        
        # Return the hydraulic model
        return self.hydr_model
     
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
        # Use the UT model method to save the grid
        grid_data = self.hydr_model.save_grid(grid_file, oil_data_file,
            sol_data_file)
        
        return grid_data
    
    def save_hotstart(self, start_file):
        """ 
        Save hot-start file for the last time step of the present simulation
        
        Save a hot-start file that can be used to re-start the present 
        simulation from the last saved model timestep.
        
        Parameters
        ----------
        start_file : str
            String file name and optional relative or absolute file path for
            the hot-start file to write
        
        """
        # Make sure a simulation has been run
        if not self.hydr_sim_stored:
            print('\nERROR:  Cannot save hot-start file unless a simulation')
            print('        had been run.  Run either simulate_from_file() or')
            print('        simulate_from_IC() before saving a hot-start')
            print('        file.\n')
            return 0
        
        # Find the last model time-step.
        t = self.hydr_model.t[-1]
        
        # Write the hot-start file
        self.hydr_model.save_data(start_file, t=t)
                
        return 1
    
    def create_coupled_sh_model(self, ):
        """
        Create a `CoupledSHModel` from the present model setup
        
        Create a steady-state model `FractureRock` object and initialized
        a `CoupledSHModel` object that matches the present model rock
        properties, oil data, and seep fluxes.
        
        Returns
        -------
        coupled_sh_model : CoupledSHModel
            A `CoupledSHModel` object ready to run the Siahaan steady-state
            model that matches the rock properties and seepage fluxes of the
            present UT model.
        
        """
        # Create the geo_sequence list from the present UT model ModelGrid
        geo_sequence = siahaan_tools.geo_sequence_from_grid(
            self.hydr_model)
        
        # Decide which petroleum phase to send to steady-state model
        if self.fp_type == 0:
            # Gas is the dominant phase
            qp = self.qg
        else:
            # Liquid is the dominant phase
            qp = self.qo
        
        # Initialize the Siahaan coupled model with the present model settings
        coupled_sh_model = CoupledSHModel(
            geo_sequence, 
            self.oil, 
            self.res_mass_frac, 
            self.fp_type, 
            self.qw, 
            qp,
            self.hydr_model.dx_0, 
            dx = self.hydr_model.dz_0, 
            dy = self.hydr_model.dy_0, 
            t_diss = self.t_diss, 
            tau = self.tau, 
            full_echo = self.full_echo
        )
        
        # Return the initialized model
        return coupled_sh_model
    
    def get_steady_state_IC(self, files_basename, oil_data_file,
        sol_data_file, include_fate=False):
        """
        Run the Siahaan steady-state model to get initial conditions
        
        Run the steady-state model from Siahaan to get initialial conditions
        to use in the present UT model.  To start the UT model from a 
        steady-state condition, we must use a hot-start file, hence, this
        method requires file names for creating the relevant hot-start
        and grid files.  Use the results of this method to get the steady-
        state solution in the UT model from the `simulate_from_file` method.
        
        Parameters
        ----------
        files_basename : str, default=None
            A base file name with optional relative or absolute file path
            where the UT model grid and hot-start files should be written.
            The grid file will have '_grid.yml' appended to this base name,
            and the hot-start file will have '_start.dat' appended to this
            base name.  If set to `None`, the grid and hot-start files will
            not be written.
        oil_data_file : str
            A file name and optional relative or absolute file path to the
            oil property data used to create the present `oil` object.  If 
            a file base name is given (e.g., `files_basename` is not `None`),
            then this parameter is required to create the correct grid
            file.
        sol_data_file : str
            A file name and optional relative or absolute file path to the
            oil solubility data used to create the present `oil` object.  If 
            a file base name is given (e.g., `files_basename` is not `None`),
            then this parameter is requied to create the correct grid
            file.
        include_fate : bool, default=False
            A Boolean flag indicating whether the create the hot-start file 
            from a single pass of the Siahaan hydraulic model (`False`) or 
            after converging a simulation that includes the fate model
            (`True`).
        
        Returns
        -------
        coupled_sh_model : CoupledSHModel
            The `CoupledSHModel` object that contains the steady-state Siahaan
            model solution.  This will allow the user to interrogate the
            steady-state solution and plot the results.
        
        """
        # Create a coupled steady-state model
        coupled_sh_model = self.create_coupled_sh_model()

        # Run the model with or without fate coupling
        if include_fate:
            # Run the steady-state model coupled to fate
            print('\n\nRunning hydr model to convergence with fate...')
            coupled_sh_model.simulate()
        
        else:
            # Just run one pass through the steady-state hydraulic model
            print('\n\nRunning hydr model once...')
            coupled_sh_model.run_hydr_model(hydr_init=True)
        
        # Write the UT hot-start file with these steady-state results
        print('Creating hot-start and grid files...\n')
        grid_file = files_basename + '_grid.yml'
        start_file = files_basename + '_start.dat'
        coupled_ut_model = coupled_sh_model.write_ut_start_files(
            grid_file, 
            start_file, 
            self.hydr_model.col,
            oil_data_file, 
            sol_data_file
        )
        
        # Return the steady-state model object
        return coupled_sh_model
    
    def update_qp_from_dm(self, dm_needed):
        """
        Update the model flux boundary conditions given `dm_needed`
        
        Update the model flux boundary conditions given a desired addition
        in the total model mass flow rate.  The steady-state coupled model
        computes a needed incremental mass flow rate in kg/s.  The present 
        model boundary condition is volume flux at the seafloor.  This 
        updates `qo` and `qg` to add the desired mass flow.
        
        Parameters
        ----------
        dm_needed : float
            Desired addition to the total model mass flow rate, kg/s
        
        """
        if self.fp_type == 0:
            # Adjust the gas flux
            self.qg += dm_needed / (self.dng_0 * self.hydr_model.w[0,0] * \
                (1. - self.hydr_model.fluids.swr) * self.dy)
            self.qg_ut = self.dng_0 * self.qg * 86400. * 365.
            
        else:
            # Adjust the oil flux
            self.qo += dm_needed / (self.dno_0 * self.hydr_model.w[0,0] * \
                (1. - self.hydr_model.fluids.swr) * self.dy)
            self.qo_ut = self.dno_0 * self.qo * 86400. * 365.
            
    
class FateModel(object):
    """
    Class to handle fate model simulations
    
    This class facilitates running the fate model and is designed to interface
    with the hydraulic models for model coupling. It is not intended that the
    user would want to create objects to use from this class. Instead, this
    class encapsulates the fate model and provides a simulate method that can
    be invoked from within a hydraulic model or the `ModelCoupling` classes
    defined above.
    
    Parameters
    ----------
    oil : `dbm.FluidMixture`
        A `FluidMixture` object from the `dbm` module of `tamoc` that contains
        the thermodynamic properties of the petroleum fluid and the equations
        of state
    mass_frac : ndarray
        Mass fractions of each component of the oil mixture at reservoir
        conditions
    fp_type : int
        A flag indicating which phase of the petroleum fluid to track (0: gas, 
        1: liquid, 2: mixed-phase of gas and liquid).  
    p : `fate_model.ModelParams`
        Parameters of the fate model
    full_echo : Bool, default=False
        A flag indicating whether to echo all messages to the screen or
        to only echo critical messages.
        
    """
    def __init__(self, oil, mass_frac, fp_type, p, full_echo=False):
        super(FateModel, self).__init__()
        
        # Store the initial input values
        self.oil = oil
        self.mass_frac = mass_frac
        self.fp_type = fp_type
        self.full_echo = full_echo
        self.p = p
        
        # Set some model parameters that should not be edited by the user
        # when running coupled model simulations
        self.t0 = 0.        # Elapsed time since leaving the reservoir (s)
        self.s_max = None   # Compute to the end of the fracture
        self.random_walk = False   # Use the fracture coordinates provided
                                   # by the user input
        
        # Set a flag indicating whether the model has been run and contains
        # results yet.
        self.sim_stored = False
        
    def simulate(self, hydr_header, hydr_data, dm_fate=0.):
        """
        Simulate the fate model with provided hydraulic model output
        
        Run the fate model with hydraulic model data provided in `hydr_data`.
        
        Parameters
        ----------
        hydr_header : str
            A string containing the full header describing the data in 
            `hydr_data`
        hydr_data : ndarray
            Array of output data from the unsteady UT Fracture Model, created
            using the `ut_model.to_fate_model` method
        dm_fate : float, default=0.
            A mass flux (m^3/m^2/s) to add to the seafloor mass flux at the
            reservoir in order to attempt to get the fate model to match the
            seafloor mass flux after dissolution mass transfer.
        
        Returns
        -------
        fate_header : str
            A string containing the full header describing the
            data provided from the fate model back to the UT Fracture
            Model.  These data should be suitable to read using the
            method `ut_model.from_fate_model` method.
        fate_data : ndarray
            Array of data passed back to the hydraulic model
        
        """
        # Store these data
        self.hydr_header = hydr_header
        self.hydr_data = hydr_data
        self.dm_fate = dm_fate
        
        # Read the UT Fracture Model output and create a profile of 
        # hydraulic model results through the fracture
        self.profile, self.x0, self.s_grid, self.H, self.Hs, \
            self.Ls, self.Lx = fate_tools.get_hydr_fracture_data(
            self.hydr_header, self.hydr_data)
        
        # Get the grid scale of the hydraulic model
        self.s0 = self.s_grid[-1]
        self.delta_s = self.s_grid[-2] - self.s_grid[-1]
        
        # Get the temperatuyre at the reservoir
        self.T0 = self.profile.get_values(self.s0, 'temperature')[0]
        
        # Initialize a slot fracture grid with these data
        self.slot = fate_model.SlotFracture(self.profile, self.x0, self.H, 
            self.Hs, self.Ls, self.Lx, self.delta_s,
            random_walk=self.random_walk, full_echo=self.full_echo)
        
        # Create the fate model object...Note that we must create a new
        # object every time since it depends on the profile of the hydraulic
        # data, which are changing every time step of the hydraulic model
        # run
        self.model = fate_model.Model(self.profile, self.slot, self.p)
    
        # Run the fate model simulation
        self.model.simulate(
            self.t0,
            self.s0,
            self.mass_frac,
            self.dm_fate,
            self.T0,
            self.oil,
            full_echo = self.full_echo
        )
        self.sim_stored = True
                
        # Get the data to transfer back to the hydraulic model
        self.fate_header, self.fate_data = self.model.project_on_UT_model(
            (self.Hs - self.s_grid) + self.H)
        
        return (self.fate_header, self.fate_data)


