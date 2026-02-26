"""
ssf.py
------

This module contains the numerical algorithm for the hydraulic solution to a
subsurface fracture, following the algorithm in Siahaan (2002).  This module 
also contains a function to set the default initial conditions for the model.

"""
# S. Socolofsky, Texas A&M University, April 2025, <socolofs@tamu.edu>

from pyfrac import siahaan_model, eos_tools

import numpy as np

# Use SI units throughout
G = 9.81    # acceleration of gravity, m/s^2


# Simulation Solver -----------------------------------------------------------

def solve_down(s, dx, dy, md_w, md_p, comp_masses, oil, fp_type,
    geo_sequence, g_idx, pw, pp, w, Sw, Ta, Sa, full_echo):
    """
    Solve for flow from the top to the bottom of the sequence

    Solve the flow equations from the top to the bottom of the 
    specified geologic sequence.

    Parameters
    ----------
    s : ndarray
        Positions along the fracture of the model grid points, m
    dx : float
        Model grid dimension normal to the fracture axis, m
    dy : float
        Model grid dimension along the fracture axis, m
    md_w : ndarray
        Array of desired water mass fluxes, kg/s
    md_p : ndarray
        Array of desired total petroleum mass fluxes, kg/s
    comp_masses : ndarray
        Array of component mass fluxes, kg/s
    oil : dbm.FluidMixture
        A `dbm` `FluidMixture` object that contains the equation of state
        of the petroleum fluid
    fp_type : int
        Defines the fluid type (0 = gas, 1 = liquid, 2 = mixed-phase) that
        is expected to be contained in the particle. This is needed because
        the Peng-Robinson equation of state returns values for both phases
        of a mixture. This variable allows the class to automatically
        return the values for the desired phase or mixture.
    geo_sequence : list
        List containing the rock types (sequences of `FractureRock` or
        `Reservoir` objects) organized from the top of the formation to
        the bottom.
    g_idx : ndarray
        Array of indices to the `geo_sequence` list returning the right
        rock type at each depth.  For example, at `s[i]`, the 
        corresponding rock type object should be `geo_sequence[i]`.
    pw : ndarray
        Pore water pressure at each grid point, Pa.  The input array
        only contains non-zero values for the top grid point.
    pp : ndarray
        Petroleum pressure at each grid point, Pa.  The input array
        only contains non-zero values for the top grid point.
    w : ndarray
        Fracture width at each grid point, m.  The input array only 
        contains non-zero values for the top grid point.  In `Reservoir`
        rocks, `w` is taken as `np.nan`.
    Sw : ndarray
        Water saturation at each grid point, --.  The input array only 
        contains non-zero values for the top grid point.
    Ta : ndarray
        Ambient water temperature at each grid point, K.  The input array
        only contains non-zero values for the top grid point.
    Sa : ndarray
        Ambient water salinity at each grid point, psu.  The input array
        only contains non-zero values for the top grid point.
    full_echo : bool
        Flag indicating whether to print the full progress to the screen
        or to minimize the printed output during the simulation.

    Returns
    -------
    md_w : ndarray
        Array of computed water mass fluxes, kg/s
    md_p : ndarray
        Array of computed total petroleum mass fluxes, kg/s

    Note
    ----
    Many of the input parameters are arrays and lists, which are mutable; 
    hence, this function can fill data for all of these parameters along
    the model grid without returning these arrays or lists as output 
    variables.

    """
    # Create space to store the output vectors of the found values of
    # the water and petroleum mass fluxes
    mw = np.zeros(s.shape)
    mw[0] = md_w[0]
    mp = np.zeros(s.shape)
    mp[0] = md_p[0]

    # Perform bisection using a similar algorithm to that on Page 46 in 
    # Siahaan (2002) but with the petroleum flux leading the calculation,
    # assuming a single fracture, and with some extra protections to 
    # ensure a physically possible solution is obtained
    maxit = 1000
    tol = 1.e-12

    # Compute each model node from the seabed downward
    for i in range(1, len(s)):
    
        # Set up search parameters for pressure at node i
        n_iter = 0
        err = 1.
    
        # Get the rock matrix at this water depth
        rock = geo_sequence[g_idx[i]]
                
        # Select a range of pressures over which to seek solutions.
        # Start by setting the lower bound on the pressure to the
        # hydrostatic pressure gradient; otherwise, water will flow
        # backward
        pl = pw[i-1] + (geo_sequence[g_idx[i]].p_hydrostatic(s[i]) -
            geo_sequence[g_idx[i-1]].p_hydrostatic(s[i-1]))
    
        # Get the rock S_hmin
        S_hmin = rock.S_hmin(s[i])
    
        # Set the upper bound on pressure
        if S_hmin < pl:
            # Allow the pressure to be up to 200 psi above hydrostatic
            pu = pl + 200. * 6894.76
        else:
            # Allow the pressure to rise up to the local least 
            # principal stress
            pu = S_hmin

        # Set the initial guess for the pressure to the lower bound
        p = pl
    
        # Get the ambient temperature and pressure at this grid point
        Ta[i] = rock.T_ambient(s[i])
        Sa[i] = rock.S_ambient(s[i])
    
        # Get the slope of the fracture pathway below this point
        slope = geo_sequence[g_idx[i]].slope(s[i])
        beta = np.arctan(slope)
        
        # Perform a modified bisection search
        while n_iter < maxit and err > tol:
        
            # Get a new guess for pw
            pold = p
            p = (pu + pl) / 2.
        
            # Set the initial guess for the petroleum saturation to its 
            # maximum allowable value
            Sp = 1. - rock.Swirr
        
            # Get the maximum possible petroleum flow rate at this water
            # pressure
            if isinstance(rock, siahaan_model.FractureRock):
                w[i] = rock.fracture_width(s[i], p)
                kz = rock.bulk_permeability(w[i])
                Pc = rock.capillary_pressure(w[i])
                A0 = w[i] * dy
            elif isinstance(rock, siahaan_model.Reservoir):
                w[i] = np.nan
                kz = rock.bulk_permeability()
                Pc = rock.capillary_pressure(Sp)
                # TODO:  Should this have Sp^2 in Darcy equation???
                A0 = dx * dy
            pp[i] = p + Pc
            mu_p = eos_tools.petroleum_viscosity(comp_masses[i,:], oil, Ta[i], 
                pp[i], fp_type)
            rho_p = eos_tools.petroleum_density(comp_masses[i,:], oil, Ta[i], 
                pp[i], fp_type)
            qp0 = kz * ((pp[i] - pp[i-1]) / (s[i] - s[i-1]) - rho_p * 
                G * np.sin(beta)) / mu_p
            md_pmax = qp0 * (A0 * Sp) * rho_p
        
            # Compute the implied relative permeability
            krp = md_p[i] / md_pmax
        
            # At this krp, the model-predicted petroleum flux is
            md_pm = md_pmax * krp
        
            # Compute the maximum and minimum possible relative
            # permeabilities
            krw_max, krp_min = rock.relative_permeability(
                1. - rock.Spirr)
            krw_min, krp_max = rock.relative_permeability(
                rock.Swirr)
        
            # Check if this relative permeability is possible
            md_wm = None
            if md_pm < 0.:
                # The petroleum is flowing down and not up...increase p
                pl = p
        
            elif krp > krp_max:
                # A bigger pressure gradient is required...
                pl = p
        
            elif krp < krp_min:
                # A smaller pressure gradient is required...
                pu = p
        
            else:
                # This pressure gradient might work...check md_w
                # Get the water properties
                mu_w = eos_tools.seawater_viscosity(Ta[i], Sa[i], p)
                rho_w = eos_tools.seawater_density(Ta[i], Sa[i], p)
            
                # Get the associated oil saturation from the
                # permeability model
                Sp = Sp_from_krp(krp, rock.Swirr, rock.Spirr)
            
                # Get the corresponding water saturation
                Sw[i] = 1. - Sp
            
                # Compute the relative permeabilities
                krw, krp = rock.relative_permeability(Sw[i])
            
                # Compute the model-predicted water volume flux
                qw_m = kz * krw * ((p - pw[i-1]) / (s[i] - 
                    s[i-1]) - rho_w * G * np.sin(beta)) / mu_w
            
                # Convert this volume flux to a mass flow rate
                md_wm = qw_m * (A0 * Sw[i]) * rho_w
            
                # Decide which pressure to keep based on this mass flux
                if md_wm < md_w[i]:
                    # A bigger pressure gradient is needed
                    pl = p
            
                else:
                    # A smaller pressure gradient is needed
                    pu = p

            # Compute the current error
            if isinstance(md_wm, type(None)):
                err = 1.
            else:
                err = abs((p - pold) / p)
        
            # Update the iterations counter
            n_iter += 1
    
        # Store the found value of the pore water pressure and the mass
        # flux of petroleum
        pw[i] = p
        if isinstance(md_wm, type(None)):
            # Did not find a solution
            print('    Error:  Could not find viable pressure gradient:')
            if md_pm < 0:
                print('        - Petroleum flux is negative')
            elif krp > krp_max:
                print('        - Larger pressure gradient needed')
            elif krp < krp_min:
                print('        - Smaller pressure gradient needed')
            mw[i] = -1
            found_root = False
        else:
            # Found a solution
            mw[i] = md_wm
            found_root = True
        mp[i] = md_pm
    
        # Echo progress to the screen
        if full_echo:
            if found_root:
                print('        Node %d: n_iter = %d, mp = %g kg/s, mw = %g kg/s'
                    % (i, n_iter, md_pm, md_wm))
            else:
                print('        Node %d:  WARNING:  Did not find realistic root.' 
                    % (i))
                print('            iter = %d' % (n_iter))
                print('            krp = %g (--)' % krp)
                print('            md_pmax = %g (kg/s)' % md_pmax)

    return (mw, mp)


# Initial Conditions Functions ------------------------------------------------

def initial_conditions(s, geo_sequence, dy):
    """
    Set the model initial conditions and output space
    
    Set up arrays to contain the model output variables and insert values
    for the initial conditions at the first model grid point.
    
    Parameters
    ----------
    s : ndarray
        Array of model positions for the model grid, m
    geo_sequence : list
        A list containing one or more `FractureRock` or `Reservoir` 
        objects
    dy : float
        Lateral length of the fracture, m
         
    Returns
    -------
    g_idx : ndarray
        Index values giving the corresponding rock object in the
        geologic sequence.  The selection is inclusive of the bottom
        of a rock matrix.  For example, if z = z_bot for one of the 
        sequence list entries, that index will be returned.
    pw : ndarray
        Pore water pressure at each model grid point, Pa
    pp : ndarray
        Petroleum total pressure at each model grid point, Pa
    w : ndarray
        Fracture width at each model grid point, m
    Sw : ndarray
        Water saturation at each model grid point, --
    Ta : ndarray
        Ambient water temperature at each grid point, K.  
    Sa : ndarray
        Ambient water salinity at each grid point, psu.  
    
    """
    # Get the top and bottom of the sequence in the s-coordinate system
    s_min = np.min(s)
    s_max = np.max(s)
    
    # Determine the geologic sequence that corresponds to each depth
    limits = []
    for substrate in geo_sequence:
        limits.append(substrate.s_max)
    limits = np.array(limits)
    g_idx = []
    for i in range(len(s)):
        g_idx.append(int(np.min(np.where(s[i] <= limits))))

    # Set the initial water pressure to the hydrostatic pressure
    pw0 = geo_sequence[0].p_hydrostatic(s_min)
    
    # Set the initial petroleum pressure
    if isinstance(geo_sequence[0], siahaan_model.FractureRock):
        w0  = geo_sequence[0].fracture_width(s_min, pw0)
        pp0 = pw0 + geo_sequence[0].capillary_pressure(w0)
    elif isinstance(geo_sequence[0], siahaan_model.Reservoir):
        Sp = 1. - geo_sequence[0].Swirr
        pp0 = pw0 + geo_sequence[0].capillary_pressure(Sp)
    
    # Assume minimum water at the top of the sequence
    Sw0 = geo_sequence[0].Swirr
    
    # Create arrays for the model output variables
    pw = np.zeros(s.shape)
    pw[0] = pw0
    pp = np.zeros(s.shape)
    pp[0] = pp0
    w = np.zeros(s.shape)
    w[0] = w0
    Sw = np.zeros(s.shape)
    Sw[0] = Sw0
    Ta = np.zeros(s.shape)
    Ta[0] = geo_sequence[0].T_ambient(s[0])
    Sa = np.zeros(s.shape)
    Sa[0] = geo_sequence[0].S_ambient(s[0])

    return (g_idx, pw, pp, w, Sw, Ta, Sa)

# Hydraulic Fracture Properties Functions -------------------------------------

def twophase_relative_permeability(Sw, Swirr, Spirr, model=0):
    """
    Define the two-phase relative permeability model
    
    Compute the relative permeability for water and petroleum using two 
    different models:  0 - Cory's (1954) model or 1 - the simplified UT
    Fracture Model.
    
    Model 1: The Siahaan (2002) model uses Cory's (1954) equation to set
    the two-phase relative permabilities, with the rock and reservoir having
    different irreducible saturations. This function contains the general form
    of Cory's equation and is called by the `Rock` and `Reservoir` class
    objects with their respective irreducible saturations. These are equations
    (5.12) and (5.13) on Page 51 of Siahaan (2002).
    
    Model 2: The simplified UT Fracture Model computes the relative 
    permeabilities as kri = (Si - Si_irr)^p where `i` is an index for water
    or petroleum and the power `p` is 4 for water and 2 for petroleum.

    Parameters
    ----------
    Sw : float
        Water saturation, --
    Swirr : float
        Irreducible water saturation, --
    Spirr : float
        Irreducible petroleum saturation, --
    model : int, default=0
        A flag indicating which model should be used.  0: Cory's (1954) model,
        or 1: the simplified model used in the UT Fracture Model.
    
    Returns
    -------
    krw : float
        Relative permeability of water phase, --
    krp : float
        Relative permeability of petroleum phase, --
    
    """
    if model == 0:
        # Compute Corey's (1954) equation
        krw = ((Sw - Swirr) / (1. - Swirr - Spirr))**4
        krp = (1. - ((Sw - Swirr) / (1. - Swirr - Spirr))**2) * \
            (1. - (Sw - Swirr) / (1. - Swirr - Spirr))**2

    else:
        # Compute the simplified UT Fracture Model equations
        wn = 4
        gn = 2
        Sp = 1. - Sw
        krw = (Sw - Swirr)**wn
        krp = (Sp - Spirr)**gn
    
    return krw, krp

def Sp_from_krp(krp, Swirr, Spirr):
    """
    Solve for petroleum saturation given petroleum relative permeability
    
    Solve the relative permeability equations for the UT Fracture model
    backward for petroleum saturation.  
    
    Parameters
    ----------
    krp : float
        Relative permeability of petroleum, --
    Swirr : float
        Irreducible water saturation, --
    Spirr : float
        Irreducible petroleum saturation
    
    Returns
    -------
    Sp : float
        The petroleum saturation within physically meaningful bounds that 
        produces the given `krp`.
    
    Note
    ----
    The solution used here assumes the equation is::
    
        krp = (Sp - Sp_irr)^2
    
    and uses the quadratic formula to find a solution.  If the power on the
    right-hand-side expression is not `2`, this function needs to be 
    re-written.
    
    """
    # Solve the quadratic equation for the positive root above Spirr
    Spp = Spirr + np.sqrt(krp)
    
    # Return a physically possible solution
    if Spp > (1. - Swirr):
        # The solution to the equation is higher than Sp is allow to be
        Sp = 1. - Swirr
    else:
        # The solution to the equation is within physically possible bounds
        Sp = Spp
    
    return Sp


