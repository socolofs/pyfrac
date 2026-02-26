"""
utf.py
------

This module contains functions that implement the numerical aspects of the
University of Texas fracture model.  These functions could eventually be
transferred to Fortran, as appropriate, to speed up the simulations.

Notes
-----

Not all cases of different phases are tested in the Jacobian functions (e.g.,
calc_Rw(), calc_Rg(), etc.) for the given set of input data.  Hence, it is not
guaranteed that other simulation set up will work properly.  Errors should be
compared to the original UT Matlab codes to resolve other cases.

"""
# Translated from codes developed by Kehua You, University of Texas at
# Austin, <khyouml@gmail.com>, May 2023, by S. Socolofsky.


import numpy as np
from scipy.interpolate import interp1d

# Define some global variables
G = 9.81  # Acceleration of gravity (m/s^2)
MH2O = 5.75 * 0.018 / (0.016 + 5.75 * 0.018)  # Molecular weight fraction of
# water in hydrate (--)
MCH4 = 0.016 / (0.016 + 5.75 * 0.018)  # Molecular weight fraction of
# methane in hydrate (--)
MSALT = 0.05844  # molecular weight of salt (kg/mol)


def main_loop(grid, fate_model=None, out_dir='../output/', 
              base_name='ut_model', N=100000, N_save=36, N_show=36, 
              print_rows=5):
    """
    Control the time-stepping in the main loop of the UT fracture model

    Parameters
    ----------
    grid : utf.ModelGrid
        A UT Fracture Model `utf.ModelGrid` object that contains all of the
        fracture and grid properties
    out_dir : str
        Relative directory path to the output data repository
    base_name : str
        Base file name to use with the output files.  The function will
        append 'iter_' and the iteration number and save as a '.dat' file
        in ascii format.
    N : int, default=100000
        Total number of time steps to run
    N_save : int, default=36
        Interval of time steps to use in the output data
    N_show : int, default=36
        Interval of time steps to use in the screen print
    print_rows : int, default=5
        Number of grid points to print in summary tables each N_show
        time steps

    Returns
    -------
    t_out : list
        List of time steps contained in the output data
    data_out : list
        Three-dimensional list of output data.  The first index to the list
        is the time-step.  The second and third indices contain the matrix of
        data described by the header
    header : str
        A documentation string describing the output data.

    """
    # Iterative search settings
    max_iter = 4  # 6  # Maximum iterations per root-finding step
    toler = 1.e-6  # 1.e-8  # Convergence criteria for relative error
    conv_toler = 0.001  # Fractional change to state variables that
    # indicates converged to steady state.
    t_max = 6054.  # Maximum number of hours to compute

    # Set the time step counter to zero and initialize a list to store the
    # present time
    #timestep = 0
    #t = [0]
    timestep = grid.curr_timestep
    t = [grid.curr_t]
    t_idx = 0

    dt = grid.dt_ini  # Base model time step

    # Initialize some lists to store the solution
    t_out = []
    data_out = []

    # Save the initial conditions
    header, data = grid.extract_solution()
    t_out.append(t[-1])
    data_out.append(data)
    
    # Check if we have a fate model
    with_fate = False
    if not isinstance(fate_model, type(None)):
        with_fate = True

    # Enter the time iteration loop
    while timestep < N:

        # Save the simulation time for the present time step
        if len(t) - 1 == t_idx + 1:
            # We are repeating this time step with a smaller dt
            t[t_idx + 1] = t[-1] + dt
        else:
            # We are starting a new time step
            t.append(t[-1] + dt)

        # Print progress to the screen
        print('Start of time step = %d, t = %g (hr)' % (timestep, t[-1] / 
            3600.))

        # Initialize all looping variables
        iteration = 0  # Iteration counter for root search
        cycle = 0  # Number of phase shifts to allow per time step
        loop = True  # Flag controlling the root search

        # Copy the previous time step to the initial profile data
        grid.copy_timestep()

        # Iterate to find converged solution for the present time step
        while loop:

            # Set iteration flags for the present time step
            iteration += 1
            go_back_to_ini = False
            nan_flag = False
            phase_check = False
            cut_time_flag = False

            # Perform one step of the Newton-Raphson search
            err = newton_raphson_kinetic(dt, grid)

            # Fix any problems due to numerical issues
            grid.clean_solution()

            # =================== Check where we should go ====================
            # Case 1) -- Solution is blowing up (directly go back to initial 
            # condition with a smaller time step)
            if ((True in np.isnan(grid.pw)) or (True in np.isnan(grid.T))
                    or (grid.pw[np.where(grid.pw > 500e6)].size > 0)):
                # Computed temperature/pressure have NaN values
                nan_flag = True  # Cannot update secondary variables
                cut_time_flag = True  # Need to try a smaller time step
                phase_check = False
                print("Cut time because pressure or temperature is NaN")

            # Case 2) -- Solution converges (directly go to check phase switch)
            if np.max(np.abs(err)) <= toler:
                phase_check = True

            # Case 3) -- We exceed maximum iteration (check phase switch and 
            # cut timestep size)
            elif iteration > max_iter:
                phase_check = True

            # =================== Update secondary parameters =================
            if not nan_flag:
                grid.ppt_update()

            # ====== Conduct primary variable shift if phase_check=True =======
            if phase_check:
                go_back_to_ini = grid.phase_shift()
                if not go_back_to_ini:  # no phase change, go to next timestep
                    loop = False
                else:
                    # there is phase change, go from initial P, T to next 
                    # cycle  
                    cycle += 1
                if cycle > 5: 
                    # we fall into infinite cycles, cut time and go back to 
                    # initial condition 
                    cut_time_flag = True
                    phase_check = False
                    print("Cut time step because we fall into infinite cycles")

            # ====== Cut time step if solution blows up, or not converge, or 
            # there is phase change ===========================================
            if cut_time_flag:
                dt = grid.dt_cut_inner * dt  # Cut timestep size
                print('    ---> Reducing the time step to %g (hr)' % 
                    (dt / 3600.))
                print('    Model values are:', dt, grid.dt_cut_inner)
                # Reset the time for current timestep
                t[t_idx + 1] = t[t_idx] + dt  
                # Go back to initial condition and re-loop
                go_back_to_ini = True  
                cycle = 0  # Reset the counters

            # ====== Go back to initial condition if cut time step or if there 
            # is phase change  ================================================
            if go_back_to_ini:
                # Copy the data from the previous time step
                grid.reset_timestep(phase_check)  
                loop = True  # Go to next loop
                iteration = 0  # Reinitialize the iteration counter

        # =====================================================================
        # Converged at current timestep  
        # =====================================================================

        # =========== check if we need to change the timestep size ============
        # Check if our solutions are starting to diverge
        if np.max(np.abs(err)) > 100. * toler:
            # Our steps are getting too large
            dt = dt / grid.dt_expand_inner
            print('Convergence is getting worse. (Max error = %g)' % 
                (np.max(np.abs(err))))
            print('    ---> Reducing time step to %g (hr)' % (dt / 3600.))
        if np.max(np.abs(err)) < toler:
            print('Converged! (Max error = %g)' % (np.max(np.abs(err))))
            if not with_fate or timestep > grid.N_qsink_phase:
                dt = dt * grid.dt_expand_inner
                print('   ---> Increasing the time step to %g (hr)' % 
                    (dt / 3600.))
            else:
                print('   ---> Holding time step steady...')

        # =================== Update secondary parameters =====================
        # Update the phases flags with the present solution
        grid.compute_phases()

        # Update the fracture propagation
        grid.propogate_fracture()

        # Update the permeability as the fracture progagates and widens
        grid.update_permeability()
        
        # Update the capillary pressure as the fracture progagates and widens
        grid.update_capillary_pressure()
        
        # Update the advective flow operator
        grid.update_adv_operator()

        # =================== Print progress to the screen ====================
        if np.remainder(float(timestep), N_show) == 0.:
            print('Present model solution:  ')
            grid.print_data(print_rows)

        
        # =================== Connect with Fate Model =========================
        # Write data for fate model input
        grid.curr_timestep = timestep
        to_fate_header, to_fate_data = grid.to_fate_model()
        
        if with_fate:
            
            # Check whether we are ready to couple fate
            if timestep > grid.N_pre_qsink:
                # Run fate model
                fate_header, fate_data = fate_model.simulate(to_fate_header,
                    to_fate_data)
        
                # Insert the fate model data into the present model solution
                grid.from_fate_model(fate_header, fate_data)

        # ==================== Save periodic output ===========================
        if np.remainder(float(timestep), N_save) == 0.:
            # Save the hydraulic data to file
            fname = out_dir + base_name + '_iter_%6.6d.dat' % timestep
            grid.save_data(fname, t[-1])
            
            # Save the fate model coupling data to file
            fname = out_dir + base_name + '_iter_%6.6d_to_fate.dat' % \
                (timestep)
            np.savetxt(fname, to_fate_data, header=to_fate_header)
            
            if with_fate and timestep > grid.N_pre_qsink:
                # Save the data computed by the fate model
                fname = out_dir + base_name + '_iter_%6.6d_from_fate.dat' % \
                    (timestep)
                np.savetxt(fname, fate_data, header=fate_header)
            
            # ============= Store the present solution to data_out ============
            # Get the data from the model
            header, data = grid.extract_solution()  
            t_out.append(t[-1])
            data_out.append(data)

        # ======= check if we need to restart simulation from the last saved 
        # output file =========================================================
        if dt < grid.dt_minimum:
            # We had to get a smaller time step than we ought...try
            # taking smaller time steps each time
            dt = grid.dt_ini * grid.dt_cut_outter
        elif dt < grid.dt_ini:
            # We reduced the time step, but still found a solution
            dt = grid.dt_ini
            print('    Found a solution --> Resetting timestep to %g (hr)\n' %
                (dt / 3600.))

        # ==================== Increasing the timestep ========================
        timestep += 1
        t_idx += 1

    return t_out, data_out, header


def newton_raphson_kinetic(dt, grid):
    """
    Perform one step of the Newton-Raphson search

    Perform one step of the Newton-Raphson search with variable switching
    for multi-component phase changes.

    Parameters
    ----------
    dt : float
        Time step for the current iteration
    grid : utf.ModelGrid
        A UT Fracture Model `utf.ModelGrid` object that contains all of the
        fracture and grid properties

    Returns
    -------
    err : float
        Maximum percent relative deviation from previous iteration.  This is
        a non-dimensional measure of the convergence.

    """
    # TODO:  Build in the ability to test the error of the present iteration
    # (e.g., err = 0.01) and then return the error so that the iteration loop
    # can exit if the present solution converged.  The error needs to check the
    # relative percentage change in the state variables rather than the
    # difference in the residuals from zero.

    # Initialize variables used in the Jacobian and Newton-Raphson calculation
    # TODO:  The original matlab files from UT use sparse matrices for `jac`

    # Compute dimensionless variables
    pw_star = (grid.pw - grid.pw_ini) / grid.pw_scale
    T_star = (grid.T - grid.T_ini) / grid.T_scale
    cl_star = grid.cl / grid.cl_scale
    cm_star = grid.cm / grid.cm_scale

    # Use old data to determine concentration at every iteration.
    # Once we begin time step, there is no variable switching.
    for i in range(grid.col):
        for j in range(grid.row):
            if grid.indc2[i, j] > 1.:  
                # HERE NEED TO UPDATE FOR DIFFERENT APPLICATION
                grid.cm[i, j] = grid.fluids.methane_solubility(
                    grid.pw[i, j] / 1.e6, grid.T[i, j], grid.cl[i, j] / \
                        MSALT / (1. - grid.cl[i, j]))


            grid.dnw[i, j] = grid.fluids.brine_density(grid.pw[i, j], 
                grid.T[i, j], grid.cl[i, j], grid.cm[i, j])

    # Update the transmissivity with the present solution
    for i in range(grid.col):
        for j in range(grid.row):
            calc_trans(i, j, grid)

    # Compute the residual matrix and the Jacobin matrix
    B = np.zeros((1, grid.col * grid.row * 4))
    jac = np.zeros((grid.col * grid.row * 4, grid.col * grid.row * 4))

    for i in range(grid.col):
        for j in range(grid.row):
            # Define the index to the present location in the Jacobian
            l = (i * grid.row + j + 1) * 4 - 1

            # Compute the residual at the present grid point
            rsidw0 = calc_Rw(i, j, dt, grid)
            rsidg0 = calc_Rhc(i, j, dt, grid)
            rsidc0 = calc_Rc(i, j, dt, grid)
            rsidt0 = calc_Rt(i, j, dt, grid)

            # Store these derivatives in the B-vector
            B[0, l - 3] = -rsidw0
            B[0, l - 2] = -rsidg0
            B[0, l - 1] = -rsidc0
            B[0, l] = -rsidt0

            # Store these residuals in a 1 x 4 matrix to be used to calculate 
            # the derivative of residuals
            res_ini = np.zeros((1, 4))
            res_ini[0, 0] = rsidw0
            res_ini[0, 1] = rsidg0
            res_ini[0, 2] = rsidc0
            res_ini[0, 3] = rsidt0

            # -----------------------------------------------------------------
            # Code of primary variables switching
            # -----------------------------------------------------------------
            #     1: pw, cm sh cl and T
            #     2: pw, cm sh cl and T  -> pw, sw, sh, cl and T
            #     3: pw, sw, sh, cl and T
            # -----------------------------------------------------------------

            # Calculate the derivative of residuals at (i,j) to the variables 
            # at neighboring blocks
            # ---Derivative of residual at (i,j) to variables at (i-1, j) -----
            if i > 0:
                jac[(l - 3):(l + 1), (l - 4 * grid.row - 3):(l - 4 * grid.row 
                    + 1)] = calc_derivative(i, j, i - 1, j, res_ini, dt, grid,
                    pw_star, T_star, cl_star, cm_star)
            # ----Derivative of residual at (i,j) to variables at (i, j-1)-----
            if j > 0:
                jac[(l - 3):(l + 1), (l - 7):(l - 3)] = calc_derivative(i, j, 
                    i, j - 1, res_ini, dt, grid, pw_star, T_star, cl_star,
                    cm_star)
            # ---Derivative of residual at (i,j) to variables at (i, j)--------
            jac[(l - 3):(l + 1), (l - 3):(l + 1)] = calc_derivative(i, j, i, 
                j, res_ini, dt, grid, pw_star, T_star, cl_star, cm_star)
            # ---Derivative of residual at (i,j) to variables at (i, j+1)------
            if j < grid.row - 1:
                jac[(l - 3):(l + 1), (l + 1):(l + 5)] = calc_derivative(i, j, 
                    i, j + 1, res_ini, dt, grid, pw_star, T_star, cl_star, 
                    cm_star)
            # ---Derivative of residual at (i,j) to variables at (i+1, j)------
            if i < grid.col - 1:
                jac[(l - 3):(l + 1), (l + 4 * grid.row - 3):(l + 4 * grid.row 
                    + 1)] = calc_derivative(i, j, i + 1, j, res_ini, dt, grid,
                    pw_star, T_star, cl_star, cm_star)
                    
    # Update the primary variables
    delta = update_primary_variables(jac, B, grid, pw_star, T_star, cm_star, 
        cl_star)

    # Return the change of primary variables
    return delta


def update_primary_variables(jac, B, grid, pw_star, T_star, cm_star, cl_star):
    # Get the indices to the correct part of the Jacobin matrix
    jac_temp = np.intc(np.zeros(((grid.col - 1) * grid.row * 3 - 1)))
    aa = 0
    for i in range(1, grid.col):
        for j in range(grid.row):
            if i < grid.col - 1:
                jac_temp[aa:aa + 3] = np.array([
                    (i * grid.row + j) * 4 + 0,
                    (i * grid.row + j) * 4 + 1,
                    (i * grid.row + j) * 4 + 3])
                aa += 3
            else:
                jac_temp[aa:aa + 2] = np.array([
                    (i * grid.row + j) * 4 + 0,
                    (i * grid.row + j) * 4 + 1])
                aa += 2

    # Choose the linear equations solver to use...note, this matrix appears
    # banded...might be good to tell the solver...
    from scipy.linalg import solve
    delta = solve(jac[np.ix_(jac_temp, jac_temp)], B[np.ix_(np.array([0]), 
        jac_temp)].transpose())
    delta = np.real(delta[:,0])

    # Store the present residuals of the solution
    residual = np.real(B[np.ix_(np.array([0]), jac_temp)].transpose())

    # Compute the new estimates at the present iteration
    l = 0
    for i in range(1, grid.col):
        for j in range(grid.row):

            if i < grid.col - 1:
                # Internal grid cells or open cells at the top
                # Get the index to the solution for the present grid point
                l += 3

                if grid.indc2[i, j] == 1:
                    # One phase present...
                    # Extract the non-dimensional changes from the delta matrix
                    dpw = delta[l - 3]
                    dcm = delta[l - 2]
                    # dsh = delta[l - 2]
                    dT = delta[l - 1]

                    # Update the state variables
                    grid.pw[i, j] = (pw_star[i, j] + dpw) * grid.pw_scale + \
                        grid.pw_ini[i, j]
                    
                    grid.cm[i, j] = (cm_star[i, j] + dcm) * grid.cm_scale
                    # grid.sh[i, j] = grid.sh[i, j] + dsh
                    grid.T[i, j] = (T_star[i, j] + dT) * grid.T_scale + \
                        grid.T_ini[i, j]

                    # Update the derived variables
                    grid.sw[i, j] = 1.
                    grid.sg[i, j] = 0.
                    grid.so[i, j] = 0.
                    grid.sh[i, j] = 0.

                else:
                    # Multiple phases present...
                    # Extract the non-dimensional changes from the delta matrix
                    dpw = delta[l - 3]
                    dso = delta[l - 2]
                    # dsh = delta[l - 2]
                    dT = delta[l - 1]

                    # Update the state variables
                    grid.pw[i, j] = (pw_star[i, j] + dpw) * grid.pw_scale + \
                        grid.pw_ini[i, j]
                    grid.so[i, j] = grid.so[i, j] + dso
                    # grid.sh[i, j] = grid.sh[i, j] + dsh
                    grid.T[i, j] = (T_star[i, j] + dT) * grid.T_scale + \
                        grid.T_ini[i, j]

                    # Update the derived variables
                    temp_eos = grid.fluids.oil_density(
                        grid.mf_i[i,:] * (grid.sg[i,j] + grid.so[i,j]), 
                        grid.pw[i, j], 
                        grid.T[i, j], 
                        grid.cl[i, j])
                    grid.dng[i, j] = temp_eos[0]
                    grid.dno[i, j] = temp_eos[1]
                    grid.x_g_hc[i, j] = temp_eos[2]
                    if grid.dng[i, j] > 0:
                        grid.sg[i, j] = ((grid.x_g_hc[i, j] * grid.so[i, j] * 
                            grid.dno[i, j]) / (grid.dng[i, j] * (1 - 
                            grid.x_g_hc[i, j])))
                    else:
                        grid.sg[i, j] = 0
                    grid.sh[i, j] = 0.
                    grid.sw[i, j] = 1. - grid.so[i, j] - grid.sh[i, j] - \
                        grid.sg[i, j]
            else:
                # Bottom grid cell where part of the solution comes from the
                # Boundary condition...
                # Get the index to the solution for the present grid point
                l += 2

                if grid.indc2[i, j] == 1:
                    # One phase present...
                    # Extract the non-dimensional changes from the delta matrix
                    dpw = delta[l - 2]
                    dcm = delta[l - 1]
                    # dsh = delta[l - 1]

                    # Update the state variables
                    grid.pw[i, j] = (pw_star[i, j] + dpw) * grid.pw_scale + \
                        grid.pw_ini[i, j]
                    grid.cm[i, j] = (cm_star[i, j] + dcm) * grid.cm_scale
                    # grid.sh[i, j] = grid.sh[i, j] + dsh

                    # Update the derived variables
                    grid.sw[i, j] = 1.
                    grid.sg[i, j] = 0.
                    grid.so[i, j] = 0.
                    grid.sh[i, j] = 0.

                else:
                    # Multiple phases present...
                    # Extract the non-dimensional changes from the delta matrix
                    dpw = delta[l - 2]
                    dso = delta[l - 1]
                    # dsh = delta[l - 1]

                    # Update the state variables
                    grid.pw[i, j] = (pw_star[i, j] + dpw) * grid.pw_scale + \
                        grid.pw_ini[i, j]
                    grid.so[i, j] = grid.so[i, j] + dso
                    # grid.sh[i, j] = grid.sh[i, j] + dsh

                    # Update the derived variables
                    temp_eos = grid.fluids.oil_density(
                        grid.mf_i[i,:] * (grid.sg[i,j] + grid.so[i,j]), 
                        grid.pw[i, j], 
                        grid.T[i, j], 
                        grid.cl[i, j])
                    grid.dng[i, j] = temp_eos[0]
                    grid.dno[i, j] = temp_eos[1]
                    grid.x_g_hc[i, j] = temp_eos[2]
                    if grid.dng[i, j] > 0:
                        grid.sg[i, j] = ((grid.x_g_hc[i, j] * grid.so[i, j] * 
                            grid.dno[i, j]) / (grid.dng[i, j] * (1 - 
                            grid.x_g_hc[i, j])))
                    else:
                        grid.sg[i, j] = 0
                    grid.sh[i, j] = 0.
                    grid.sw[i, j] = 1. - grid.so[i, j] - grid.sh[i, j] - \
                        grid.sg[i, j]
    return residual


def calc_derivative(i_res, j_res, i, j, res_ini, dt, grid, pw_star, T_star, 
    cl_star, cm_star):
    """
    Calculate the derivative of the residuals at grid (i_res, j_res) to the
    primary variables at grid (i,j)

    Parameters
    ----------
    i_res: int, the index where the derivative will be calculated
    j_res: int, the index where the derivative will be calculated
    i: int, the derivative will be calculated to the primary variables at 
        index (i,j)
    j: int, the derivative will be calculated to the primary variables at 
        index (i,j)
    res_ini: the residuals at grid (i_res, j_res) with current state
    dt: timestep size in second
    grid: Class ModelGrid
    pw_star: dimensionless pore pressure at previous timestep
    T_star: dimensionless temperature at previous timestep
    cl_star: dimensionless salinity at previous timestep
    cm_star: dimensionless dissolved methane concentration at previous timestep

    Returns
    -------
    derivative_matrix: a matrix storing the derivatives, the size of N X M,
    where N is the number of governing equations or residuals at each grid
    block, M is the number of primary variables at each grid block, and N = M

    """
    # compute the derivative to pore water pressure
    derivative_pw = calc_derivative_to_pressure(i_res, j_res, i, j, res_ini, 
        dt, grid, pw_star)

    # compute the derivative to dissolved methane concentration or water 
    # saturation
    if grid.indc2[i, j] == 1:
        derivative_cm_so = calc_derivative_to_cm(i_res, j_res, i, j, res_ini, 
            dt, grid, cm_star)
    else:
        derivative_cm_so = calc_derivative_to_so(i_res, j_res, i, j, res_ini, 
            dt, grid)

    # compute the derivative to salinity
    derivative_cl = calc_derivative_to_cl(i_res, j_res, i, j, res_ini, dt, 
        grid, cl_star)

    # compute the derivative to temperature
    derivative_temperature = calc_derivative_to_temperature(i_res, j_res, i, 
        j, res_ini, dt, grid, T_star)

    # get the full derivative matrix at grid (i_residual, j_residual 
    # ,i_variable, j_variable)
    derivative_matrix = np.zeros((4, 4))
    derivative_matrix[0, :] = derivative_pw
    derivative_matrix[1, :] = derivative_cm_so
    derivative_matrix[2, :] = derivative_cl
    derivative_matrix[3, :] = derivative_temperature
    derivative_matrix = derivative_matrix.transpose()

    return derivative_matrix


def calc_derivative_to_pressure(i_res, j_res, i, j, res_ini, dt, grid, 
    pw_star):
    eps_pw = 1.e-8
    grid.pw[i, j] = (pw_star[i, j] + eps_pw) * grid.pw_scale + \
        grid.pw_ini[i, j]
    temp1 = grid.dng[i, j]
    temp2 = grid.cm[i, j]
    temp3 = grid.dnw[i, j]
    temp4 = grid.dno[i, j]
    temp5 = grid.x_g_hc[i, j]
    temp6 = grid.krw[i, j]
    temp7 = grid.krg[i, j]
    temp8 = grid.kro[i, j]

    # Compute secondary variables at the new pressure
    temp_eos = grid.fluids.oil_density(
        grid.mf_i[i,:] * (grid.sg[i,j] + grid.so[i,j]), 
        grid.pw[i, j], 
        grid.T[i, j], 
        grid.cl[i, j])
    grid.dng[i, j] = temp_eos[0]
    grid.dno[i, j] = temp_eos[1]
    grid.x_g_hc[i, j] = temp_eos[2]
    if grid.indc2[i, j] > 1.:
        grid.cm[i, j] = grid.fluids.methane_solubility(grid.pw[i, j] / 1.e6, 
            grid.T[i, j], grid.cl[i, j] / MSALT / (1. - grid.cl[i, j]))

    grid.dnw[i, j] = grid.fluids.brine_density(grid.pw[i, j],   
        grid.T[i, j], grid.cl[i, j], grid.cm[i, j])
    grid.krw[i, j], grid.krg[i, j], grid.kro[i, j] = \
        grid.update_relative_perm(i, j, perm_model=grid.perm_model)
    calc_trans(i_res, j_res, grid)

    # Compute the Residuals at the new pore water pressure
    res_new = np.zeros((1, 4))
    res_new[0, 0] = calc_Rw(i_res, j_res, dt, grid)
    res_new[0, 1] = calc_Rhc(i_res, j_res, dt, grid)
    res_new[0, 2] = calc_Rc(i_res, j_res, dt, grid)
    res_new[0, 3] = calc_Rt(i_res, j_res, dt, grid)

    # Calculate the derivative of residuals to the pore water pressure
    # multiply pw_scale because we use the dimensionless form of primary 
    # variables for faster convergence
    derivative = (res_new - res_ini) / eps_pw

    # Set state variables back to their original values
    grid.pw[i, j] = pw_star[i, j] * grid.pw_scale + grid.pw_ini[i, j]
    grid.dng[i, j] = temp1
    grid.cm[i, j] = temp2
    grid.dnw[i, j] = temp3
    grid.dno[i, j] = temp4
    grid.x_g_hc[i, j] = temp5
    grid.krw[i, j] = temp6
    grid.krg[i, j] = temp7
    grid.kro[i, j] = temp8
    calc_trans(i_res, j_res, grid)

    return derivative


def calc_derivative_to_cm(i_res, j_res, i, j, res_ini, dt, grid, cm_star):
    eps_cm = 1.e-8
    grid.cm[i, j] = (cm_star[i, j] + eps_cm) * grid.cm_scale

    # Store present values of other variables
    temp1 = grid.dnw[i, j]

    # Compute new values of the state variables
    grid.dnw[i, j] = grid.fluids.brine_density(grid.pw[i, j], 
        grid.T[i, j], grid.cl[i, j], grid.cm[i, j])
    calc_trans(i_res, j_res, grid)

    # Compute the Residuals at the new dissolved methane concentration
    res_new = np.zeros((1, 4))
    res_new[0, 0] = calc_Rw(i_res, j_res, dt, grid)
    res_new[0, 1] = calc_Rhc(i_res, j_res, dt, grid)
    res_new[0, 2] = calc_Rc(i_res, j_res, dt, grid)
    res_new[0, 3] = calc_Rt(i_res, j_res, dt, grid)

    # Calculate the derivative of residuals to the dissolved methane 
    # concentration multiply cm_scale because we solve for the dimensionless 
    # primary variables for faster convergence
    derivative = (res_new - res_ini) / eps_cm

    # Set state variables back to their original values
    grid.cm[i, j] = cm_star[i, j] * grid.cm_scale
    grid.dnw[i, j] = temp1
    calc_trans(i_res, j_res, grid)

    return derivative


def calc_derivative_to_so(i_res, j_res, i, j, res_ini, dt, grid):
    eps_so = 1.e-8
    grid.so[i, j] = grid.so[i, j] + eps_so

    # Store present values of the other variables
    # temp1 = grid.lambda_r[i, j]
    temp2 = grid.krw[i, j]
    temp3 = grid.krg[i, j]
    temp4 = grid.kro[i, j]
    # temp5 = grid.pcgw[i, j]
    # temp6 = grid.pcow[i, j]

    # compute new values of the state variables
    # grid.lambda_r[i, j] = grid.update_bulk_thermal_conductivity(i, j, 
    # para=True)
    grid.krw[i, j], grid.krg[i, j], grid.kro[i, j] = \
        grid.update_relative_perm(i, j, perm_model=grid.perm_model)
    # grid.pcgw[i, j] = grid.update_capillary_pressure(i, j)
    # grid.pcow[i, j] = grid.update_capillary_pressure(i, j)
    calc_trans(i_res, j_res, grid)

    # Compute the Residuals at the new water saturation
    res_new = np.zeros((1, 4))
    res_new[0, 0] = calc_Rw(i_res, j_res, dt, grid)
    res_new[0, 1] = calc_Rhc(i_res, j_res, dt, grid)
    res_new[0, 2] = calc_Rc(i_res, j_res, dt, grid)
    res_new[0, 3] = calc_Rt(i_res, j_res, dt, grid)

    # Calculate the derivative of residuals to water saturation
    derivative = (res_new - res_ini) / eps_so

    # Set state variables back to their original values
    grid.so[i, j] = grid.so[i, j] - eps_so
    # grid.lambda_r[i, j] = temp1
    grid.krw[i, j] = temp2
    grid.krg[i, j] = temp3
    grid.kro[i, j] = temp4
    # grid.pcgw[i, j] = temp5
    # grid.pcow[i, j] = temp6
    calc_trans(i_res, j_res, grid)

    return derivative


def calc_derivative_to_cl(i_res, j_res, i, j, res_ini, dt, grid, cl_star):
    eps_cl = 1.e-8
    grid.cl[i, j] = (cl_star[i, j] + eps_cl) * grid.cl_scale

    # Store present values of the other variables
    temp1 = grid.dnw[i, j]
    temp2 = grid.dng[i, j]
    temp3 = grid.dno[i, j]
    temp4 = grid.x_g_hc[i, j]
    temp5 = grid.krw[i, j]
    temp6 = grid.krg[i, j]
    temp7 = grid.kro[i, j]

    # Compute new values of the state variables
    grid.dnw[i, j] = grid.fluids.brine_density(grid.pw[i, j], 
        grid.T[i, j], grid.cl[i, j], grid.cm[i, j])
    temp_eos = grid.fluids.oil_density(
        grid.mf_i[i,:] * (grid.sg[i,j] + grid.so[i,j]), 
        grid.pw[i, j], 
        grid.T[i, j], 
        grid.cl[i, j])
    grid.dng[i, j] = temp_eos[0]
    grid.dno[i, j] = temp_eos[1]
    grid.x_g_hc[i, j] = temp_eos[2]
    grid.krw[i, j], grid.krg[i, j], grid.kro[i, j] = \
        grid.update_relative_perm(i, j, perm_model=grid.perm_model)
    calc_trans(i_res, j_res, grid)

    # Compute the Residuals at the new pore water salinity
    res_new = np.zeros((1, 4))
    res_new[0, 0] = calc_Rw(i_res, j_res, dt, grid)
    res_new[0, 1] = calc_Rhc(i_res, j_res, dt, grid)
    res_new[0, 2] = calc_Rc(i_res, j_res, dt, grid)
    res_new[0, 3] = calc_Rt(i_res, j_res, dt, grid)

    # Calculate the derivative of residuals to pore water salinity
    # multiply by cl_scale because we solve for dimensionless primary 
    # variables for faster convergence
    derivative = (res_new - res_ini) / eps_cl

    # Set state variables back to their original values
    grid.cl[i, j] = cl_star[i, j] * grid.cl_scale
    grid.dnw[i, j] = temp1
    grid.dng[i, j] = temp2
    grid.dno[i, j] = temp3
    grid.x_g_hc[i, j] = temp4
    grid.krw[i, j] = temp5
    grid.krg[i, j] = temp6
    grid.kro[i, j] = temp7
    calc_trans(i_res, j_res, grid)

    return derivative


def calc_derivative_to_temperature(i_res, j_res, i, j, res_ini, dt, grid, 
    T_star):
    eps_temperature = 1.e-8
    grid.T[i, j] = (T_star[i, j] + eps_temperature) * grid.T_scale + \
        grid.T_ini[i, j]

    # Store present values of the other variables
    temp1 = grid.cm[i, j]
    temp2 = grid.dnw[i, j]
    temp3 = grid.dng[i, j]
    temp4 = grid.dno[i, j]
    temp5 = grid.x_g_hc[i, j]
    temp6 = grid.krw[i, j]
    temp7 = grid.krg[i, j]
    temp8 = grid.kro[i, j]

    # Compute new values of the state variables
    if grid.indc2[i, j] > 1.:
        grid.cm[i, j] = grid.fluids.methane_solubility(grid.pw[i, j] / 1.e6, 
            grid.T[i, j], grid.cl[i, j] / MSALT / (1. - grid.cl[i, j]))

    grid.dnw[i, j] = grid.fluids.brine_density(grid.pw[i, j], 
        grid.T[i, j], grid.cl[i, j], grid.cm[i, j])
    temp_eos = grid.fluids.oil_density(
        grid.mf_i[i,:] * (grid.sg[i,j] + grid.so[i,j]), 
        grid.pw[i, j], 
        grid.T[i, j], 
        grid.cl[i, j])
    grid.dng[i, j] = temp_eos[0]
    grid.dno[i, j] = temp_eos[1]
    grid.x_g_hc[i, j] = temp_eos[2]
    grid.krw[i, j], grid.krg[i, j], grid.kro[i, j] = \
        grid.update_relative_perm(i, j, perm_model=grid.perm_model)
    calc_trans(i_res, j_res, grid)

    # Compute the Residuals at the new temperature
    res_new = np.zeros((1, 4))
    res_new[0, 0] = calc_Rw(i_res, j_res, dt, grid)
    res_new[0, 1] = calc_Rhc(i_res, j_res, dt, grid)
    res_new[0, 2] = calc_Rc(i_res, j_res, dt, grid)
    res_new[0, 3] = calc_Rt(i_res, j_res, dt, grid)

    # Calculate the derivative of residuals to the temperature
    # multiply by T_scale because we solve for the dimensionless primary 
    # variables for faster convergence
    derivative = (res_new - res_ini) / eps_temperature

    # Set state variables back to their original values
    grid.T[i, j] = T_star[i, j] * grid.T_scale + grid.T_ini[i, j]
    grid.cm[i, j] = temp1
    grid.dnw[i, j] = temp2
    grid.dng[i, j] = temp3
    grid.dno[i, j] = temp4
    grid.x_g_hc[i, j] = temp5
    grid.krw[i, j] = temp6
    grid.krg[i, j] = temp7
    grid.kro[i, j] = temp8
    calc_trans(i_res, j_res, grid)

    return derivative


def calc_trans(i, j, grid):
    """
    Compute the transmissivities of grid cell (i,j)

    Compute the present transmissivities of the grid cell at index (i,j)

    Parameters
    ----------
    i : int
        First index to the transmissivity matrices
    j : int
        Second index to the transmissivity matrices
    grid : utf.ModelGrid
        A UT Fracture Model `utf.ModelGrid` object that contains all of the
        fracture and grid properties

    Notes
    -----
    This method updates values in the grid object attributes that hold the
    transmissivity data:  twx, twx1, tgx, tgx1, twy, twy1, tgy, tgy1,
    ttx, and tty.  It does not produce a return value.

    """
    # Set the x-components of the transmissivity
    if grid.col > 1:
        if i < grid.col - 1:
            # Transmissivity of water
            # kr_up = 2. * grid.krw[i, j] * grid.krw[i + 1, j] / (grid.krw[i, 
            # j] + grid.krw[i + 1, j])
            den_av = (grid.dnw[i + 1, j] + grid.dnw[i, j]) / 2.
            if ((grid.pw[i + 1, j] - den_av * grid.dpth[i + 1, j] * G) >
                    (grid.pw[i, j] - den_av * grid.dpth[i, j] * G)):
                kr_up = grid.krw[i + 1, j]
            else:
                kr_up = grid.krw[i, j]
            vis_av = (grid.vsw[i + 1, j] + grid.vsw[i, j]) / 2.
            grid.twx[i, j] = grid.cnstx[i, j] * kr_up / vis_av
            grid.twx1[i, j] = grid.twx[i, j] * den_av * G

            # Transmissivity of gas
            den_av = (grid.dng[i + 1, j] + grid.dng[i, j]) / 2.
            if ((grid.pw[i + 1, j] + grid.pcgw[i + 1, j] - den_av * 
                grid.dpth[i + 1, j] * G) > (grid.pw[i, j] + grid.pcgw[i, j] - 
                den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.krg[i + 1, j]
            else:
                kr_up = grid.krg[i, j]
                
            vis_av = (grid.vsg[i + 1, j] + grid.vsg[i, j]) / 2.
            grid.tgx[i, j] = grid.cnstx[i, j] * kr_up / vis_av
            grid.tgx1[i, j] = grid.tgx[i, j] * den_av * G

            # Transmissivity of oil
            den_av = (grid.dno[i + 1, j] + grid.dno[i, j]) / 2.
            if ((grid.pw[i + 1, j] + grid.pcow[i + 1, j] - den_av * 
                grid.dpth[i + 1, j] * G) > (grid.pw[i, j] + grid.pcow[i, j] - 
                den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.kro[i + 1, j]
            else:
                kr_up = grid.kro[i, j]
                
            vis_av = (grid.vso[i + 1, j] + grid.vso[i, j]) / 2.
            grid.tox[i, j] = grid.cnstx[i, j] * kr_up / vis_av
            grid.tox1[i, j] = grid.tox[i, j] * den_av * G

            # Transmissivity of heat flow
            lambda_av = (grid.lambda_r[i + 1, j] + grid.lambda_r[i, j]) / 2.
            grid.ttx[i, j] = grid.cnstTx[i, j] * lambda_av

        if i > 0:
            # Transmissivity of water
            den_av = (grid.dnw[i - 1, j] + grid.dnw[i, j]) / 2.
            if ((grid.pw[i - 1, j] - den_av * grid.dpth[i - 1, j] * G) >
                    (grid.pw[i, j] - den_av * grid.dpth[i, j] * G)):
                kr_up = grid.krw[i - 1, j]
            else:
                kr_up = grid.krw[i, j]
            vis_av = (grid.vsw[i - 1, j] + grid.vsw[i, j]) / 2.
            grid.twx[i - 1, j] = grid.cnstx[i - 1, j] * kr_up / vis_av
            grid.twx1[i - 1, j] = grid.twx[i - 1, j] * den_av * G

            # Transmissivity of gas
            den_av = (grid.dng[i - 1, j] + grid.dng[i, j]) / 2.
            if ((grid.pw[i - 1, j] + grid.pcgw[i - 1, j] - den_av * 
                grid.dpth[i - 1, j] * G) > (grid.pw[i, j] + grid.pcgw[i, j] - 
                den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.krg[i - 1, j]
            else:
                kr_up = grid.krg[i, j]
                
            vis_av = (grid.vsg[i - 1, j] + grid.vsg[i, j]) / 2.
            grid.tgx[i - 1, j] = grid.cnstx[i - 1, j] * kr_up / vis_av
            grid.tgx1[i - 1, j] = grid.tgx[i - 1, j] * den_av * G

            # Transmissivity of oil
            den_av = (grid.dno[i - 1, j] + grid.dno[i, j]) / 2.
            if ((grid.pw[i - 1, j] + grid.pcow[i - 1, j] - den_av * 
                grid.dpth[i - 1, j] * G) > (grid.pw[i, j] + grid.pcow[i, j] - 
                den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.kro[i - 1, j]
                
            else:
                kr_up = grid.kro[i, j]
                
            vis_av = (grid.vso[i - 1, j] + grid.vso[i, j]) / 2.
            grid.tox[i - 1, j] = grid.cnstx[i - 1, j] * kr_up / vis_av
            grid.tox1[i - 1, j] = grid.tox[i - 1, j] * den_av * G

            # Transmissivity of heat flow
            lambda_av = (grid.lambda_r[i - 1, j] + grid.lambda_r[i, j]) / 2.
            grid.ttx[i - 1, j] = grid.cnstTx[i - 1, j] * lambda_av
    else:
        # This model is one-dimensional in the i-direction...there is
        # no effective transmissivity along x.
        grid.twx[i, j] = 0.
        grid.twx1[i, j] = 0.
        grid.tgx[i, j] = 0.
        grid.tgx1[i, j] = 0.
        grid.tox[i, j] = 0.
        grid.tox1[i, j] = 0.
        grid.ttx[i, j] = 0.

    # Set the y-components of the transmissivity
    if grid.row > 1:
        if j < grid.row - 1:
            # Transmissivity of water
            den_av = (grid.dnw[i, j + 1] + grid.dnw[i, j]) / 2.
            if ((grid.pw[i, j + 1] - den_av * grid.dpth[i, j + 1] * G) >
                    (grid.pw[i, j] - den_av * grid.dpth[i, j] * G)):
                kr_up = grid.krw[i, j + 1]
            else:
                kr_up = grid.krw[i, j]
            vis_av = (grid.vsw[i, j + 1] + grid.vsw[i, j]) / 2.
            grid.twy[i, j] = grid.cnsty[i, j] * kr_up / vis_av
            grid.twy1[i, j] = grid.twy[i, j] * den_av * G

            # Transmissivity of gas
            den_av = (grid.dng[i, j + 1] + grid.dng[i, j]) / 2.
            if ((grid.pw[i, j + 1] + grid.pcgw[i, j + 1] - den_av * 
                grid.dpth[i, j + 1] * G) > (grid.pw[i, j] + grid.pcgw[i, j] - 
                den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.krg[i, j + 1]
                
            else:
                kr_up = grid.krg[i, j]
                
            vis_av = (grid.vsg[i, j + 1] + grid.vsg[i, j]) / 2.
            grid.tgy[i, j] = grid.cnsty[i, j] * kr_up / vis_av
            grid.tgy1[i, j] = grid.tgy[i, j] * den_av * G

            # Transmissivity of oil
            den_av = (grid.dno[i, j + 1] + grid.dno[i, j]) / 2.
            if ((grid.pw[i, j + 1] + grid.pcow[i, j + 1] - den_av * 
                grid.dpth[i, j + 1] * G) > (grid.pw[i, j] + grid.pcow[i, j] - 
                den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.kro[i, j + 1]
                
            else:
                kr_up = grid.kro[i, j]
                
            vis_av = (grid.vso[i, j + 1] + grid.vso[i, j]) / 2.
            grid.toy[i, j] = grid.cnsty[i, j] * kr_up / vis_av
            grid.toy1[i, j] = grid.toy[i, j] * den_av * G

            # Transmissivity of heat flow
            lambda_av = (grid.lambda_r[i, j + 1] + grid.lambda_r[i, j]) / 2.
            grid.tty[i, j] = grid.cnstTy[i, j] * lambda_av

        if j > 0:
            # Transmissivity of water
            den_av = (grid.dnw[i, j - 1] + grid.dnw[i, j]) / 2.
            if ((grid.pw[i, j - 1] - den_av * grid.dpth[i, j - 1] * G) >
                (grid.pw[i, j] - den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.krw[i, j - 1]
                
            else:
                kr_up = grid.krw[i, j]
                
            vis_av = (grid.vsw[i, j - 1] + grid.vsw[i, j]) / 2.
            grid.twy[i, j - 1] = grid.cnsty[i, j - 1] * kr_up / vis_av
            grid.twy1[i, j - 1] = grid.twy[i, j - 1] * den_av * G

            # Transmissivity of gas
            den_av = (grid.dng[i, j - 1] + grid.dng[i, j]) / 2.
            if ((grid.pw[i, j - 1] + grid.pcgw[i, j - 1] - den_av * 
                grid.dpth[i, j - 1] * G) > (grid.pw[i, j] + grid.pcgw[i, j] - 
                den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.krg[i, j - 1]
                
            else:
                kr_up = grid.krg[i, j]
                
            vis_av = (grid.vsg[i, j - 1] + grid.vsg[i, j]) / 2.
            grid.tgy[i, j - 1] = grid.cnsty[i, j - 1] * kr_up / vis_av
            grid.tgy1[i, j - 1] = grid.tgy[i, j - 1] * den_av * G

            # Transmissivity of oil
            den_av = (grid.dno[i, j - 1] + grid.dno[i, j]) / 2.
            if ((grid.pw[i, j - 1] + grid.pcow[i, j - 1] - den_av * 
                grid.dpth[i, j - 1] * G) > (grid.pw[i, j] + grid.pcow[i, j] - 
                den_av * grid.dpth[i, j] * G)):
                
                kr_up = grid.kro[i, j - 1]
                
            else:
                kr_up = grid.kro[i, j]
                
            vis_av = (grid.vso[i, j - 1] + grid.vso[i, j]) / 2.
            grid.toy[i, j - 1] = grid.cnsty[i, j - 1] * kr_up / vis_av
            grid.toy1[i, j - 1] = grid.toy[i, j - 1] * den_av * G

            # Transmissivity of heat
            lambda_av = (grid.lambda_r[i, j - 1] + grid.lambda_r[i, j]) / 2.
            grid.tty[i, j - 1] = grid.cnstTy[i, j - 1] * lambda_av

    else:
        # This model is one-dimensional in the j-direction...there is
        # no effective transmissivity along y.
        grid.twy[i, j] = 0.
        grid.twy1[i, j] = 0.
        grid.tgy[i, j] = 0.
        grid.tgy1[i, j] = 0.
        grid.toy[i, j] = 0.
        grid.toy1[i, j] = 0.
        grid.tty[i, j] = 0.


def calc_flow_rate(i_curr, j_curr, i_neighbor, j_neighbor, grid):
    if i_curr == i_neighbor:  # flow in j direction (y direction)
        tw = grid.twy[i_curr, min(j_curr, j_neighbor)]
        tw1 = grid.twy1[i_curr, min(j_curr, j_neighbor)]
        tg = grid.tgy[i_curr, min(j_curr, j_neighbor)]
        tg1 = grid.tgy1[i_curr, min(j_curr, j_neighbor)]
        to = grid.toy[i_curr, min(j_curr, j_neighbor)]
        to1 = grid.toy1[i_curr, min(j_curr, j_neighbor)]
    else:  # flow in i direction (x direction)
        tw = grid.twx[min(i_curr, i_neighbor), j_curr]
        tw1 = grid.twx1[min(i_curr, i_neighbor), j_curr]
        tg = grid.tgx[min(i_curr, i_neighbor), j_curr]
        tg1 = grid.tgx1[min(i_curr, i_neighbor), j_curr]
        to = grid.tox[min(i_curr, i_neighbor), j_curr]
        to1 = grid.tox1[min(i_curr, i_neighbor), j_curr]

    flr_w = (tw * (grid.pw[i_neighbor, j_neighbor] - grid.pw[i_curr, j_curr]) -
        tw1 * (grid.dpth[i_neighbor, j_neighbor] - grid.dpth[i_curr, 
        j_curr]))

    flr_g = (tg * (grid.pw[i_neighbor, j_neighbor] + grid.pcgw[i_neighbor, 
        j_neighbor] - grid.pw[i_curr, j_curr] - grid.pcgw[i_curr, j_curr]) -
        tg1 * (grid.dpth[i_neighbor, j_neighbor] - grid.dpth[i_curr, j_curr]))

    flr_o = (to * (grid.pw[i_neighbor, j_neighbor] + grid.pcow[i_neighbor, 
        j_neighbor] - grid.pw[i_curr, j_curr] - grid.pcow[i_curr, j_curr]) -
        to1 * (grid.dpth[i_neighbor, j_neighbor] - grid.dpth[i_curr, j_curr]))

    return flr_w, flr_g, flr_o


def calc_tor(i_curr, j_curr, i_neighbor, j_neighbor, grid):
    tor_w = (2 * grid.phi[i_neighbor, j_neighbor] * grid.sw[i_neighbor, 
        j_neighbor] * grid.phi[i_curr, j_curr] * grid.sw[i_curr, j_curr] /
        (grid.phi[i_neighbor, j_neighbor] * grid.sw[i_neighbor, j_neighbor] +
        grid.phi[i_curr, j_curr] * grid.sw[i_curr, j_curr]))

    return tor_w


def calc_hydrocarbon_transport_rt(i_curr, j_curr, i_neighbor, j_neighbor, grid):
    fl_rt = calc_flow_rate(i_curr, j_curr, i_neighbor, j_neighbor, grid)
    fl_rt_w = fl_rt[0]
    fl_rt_g = fl_rt[1]
    fl_rt_o = fl_rt[2]
    tor_w = calc_tor(i_curr, j_curr, i_neighbor, j_neighbor, grid)
    dnw_avg = (grid.dnw[i_curr, j_curr] + grid.dnw[i_neighbor, j_neighbor]) / 2
    if i_curr == i_neighbor:
        dif_cf = grid.Dmethaney[i_curr, min(j_curr, j_neighbor)]
    else:
        dif_cf = grid.Dmethanex[min(i_curr, i_neighbor), j_curr]

    transport_rt = ((fl_rt_w > 0) * fl_rt_w * grid.dnw[i_neighbor, 
        j_neighbor] * (1. - grid.cl[i_neighbor, j_neighbor]) * 
        grid.cm[i_neighbor, j_neighbor] + (fl_rt_w < 0) * fl_rt_w * 
        grid.dnw[i_curr, j_curr] * (1. - grid.cl[i_curr, j_curr]) * 
        grid.cm[i_curr, j_curr] + (fl_rt_g > 0) * fl_rt_g * 
        grid.dng[i_neighbor, j_neighbor] + (fl_rt_g < 0) * fl_rt_g * 
        grid.dng[i_curr, j_curr] + (fl_rt_o > 0) * fl_rt_o * 
        grid.dno[i_neighbor, j_neighbor] + (fl_rt_o < 0) * fl_rt_o * 
        grid.dno[i_curr, j_curr] + tor_w * dif_cf * (dnw_avg * 
        grid.cm[i_neighbor, j_neighbor] - dnw_avg * grid.cm[i_curr, j_curr]))

    return transport_rt


def calc_water_transport_rt(i_curr, j_curr, i_neighbor, j_neighbor, grid):
    fl_rt = calc_flow_rate(i_curr, j_curr, i_neighbor, j_neighbor, grid)
    fl_rt_w = fl_rt[0]

    transport_rt = ((fl_rt_w > 0) * fl_rt_w * grid.dnw[i_neighbor, 
        j_neighbor] * (1. - grid.cl[i_neighbor, j_neighbor]) + (fl_rt_w < 0) *
        fl_rt_w * grid.dnw[i_curr, j_curr] * (1. - grid.cl[i_curr, j_curr]))

    return transport_rt


def calc_salt_transport_rt(i_curr, j_curr, i_neighbor, j_neighbor, grid):
    fl_rt = calc_flow_rate(i_curr, j_curr, i_neighbor, j_neighbor, grid)
    fl_rt_w = fl_rt[0]
    tor_w = calc_tor(i_curr, j_curr, i_neighbor, j_neighbor, grid)
    dnw_avg = (grid.dnw[i_curr, j_curr] + grid.dnw[i_neighbor, j_neighbor]) / 2
    if i_curr == i_neighbor:
        dif_cf = grid.Dsalty[i_curr, min(j_curr, j_neighbor)]
    else:
        dif_cf = grid.Dsaltx[min(i_curr, i_neighbor), j_curr]

    transport_rt = ((fl_rt_w > 0) * fl_rt_w * grid.dnw[i_neighbor, j_neighbor] 
        * grid.cl[i_neighbor, j_neighbor] + (fl_rt_w < 0) * fl_rt_w *
        grid.dnw[i_curr, j_curr] * grid.cl[i_curr, j_curr] + tor_w * dif_cf
        * (dnw_avg * grid.cl[i_neighbor, j_neighbor] - dnw_avg *
        grid.cl[i_curr, j_curr]))

    return transport_rt


def calc_heat_transport_rt(i_curr, j_curr, i_neighbor, j_neighbor, grid, adv_opt, adv_opt_hc):
    T0 = 0.
    fl_rt = calc_flow_rate(i_curr, j_curr, i_neighbor, j_neighbor, grid)
    fl_rt_w = fl_rt[0] * adv_opt
    fl_rt_g = fl_rt[1] * adv_opt_hc
    fl_rt_o = fl_rt[2] * adv_opt_hc
    if i_curr == i_neighbor:
        trans = grid.tty[i_curr, min(j_curr, j_neighbor)]
    else:
        trans = grid.ttx[min(i_curr, i_neighbor), j_curr]

    transport_rt = ((fl_rt_w > 0) * fl_rt_w * grid.dnw[i_neighbor, 
        j_neighbor] * grid.fluids.Cp_w * (T0 + grid.T[i_neighbor, j_neighbor])
        + (fl_rt_w < 0) * fl_rt_w * grid.dnw[i_curr, j_curr] *
        grid.fluids.Cp_w * (T0 + grid.T[i_curr, j_curr]) + (fl_rt_g > 0) *
        fl_rt_g * grid.dng[i_neighbor, j_neighbor] * grid.fluids.Cp_g * (T0 +
        grid.T[i_neighbor, j_neighbor]) + (fl_rt_g < 0) * fl_rt_g *
        grid.dng[i_curr, j_curr] * grid.fluids.Cp_g * (T0 + grid.T[i_curr,
        j_curr]) + (fl_rt_o > 0) * fl_rt_o * grid.dno[i_neighbor, j_neighbor]
        * grid.fluids.Cp_o * (T0 + grid.T[i_neighbor, j_neighbor]) + (fl_rt_o
        < 0) * fl_rt_o * grid.dno[i_curr, j_curr] * grid.fluids.Cp_o * (T0 +
        grid.T[i_curr, j_curr]) + trans * (grid.T[i_neighbor, j_neighbor] -
        grid.T[i_curr, j_curr]))

    return transport_rt


def calc_Rw(i, j, dt, grid):
    """
    Calculate the residual of water mass conservation equation

    Parameters
    ----------
    i : int
        Col index to the present model grid cell
    j : int
        Row index to the present model grid cell
    dt : float
        Present model time step
    grid : utf.ModelGrid
        A UT Fracture Model `utf.ModelGrid` object that contains all of the
        fracture and grid properties

    Returns
    -------
    Rw : float
        Residual of water mass conservation equation at the given grid 
        point (i,j)

    """
    # Set some constants for the case of hydrate formation
    N_hydration = 5.75
    Mw = 0.018

    # Initialize the present value
    Rw = 0.
    # =========================================================================
    # Compute the advective & Diffusive transport
    # =========================================================================
    if i < grid.col - 1:  # between grid (i,j) and (i+1, j)
        Rw = Rw + calc_water_transport_rt(i, j, i + 1, j, grid)

    if i > 0:  # between grid (i,j) and (i-1, j)
        Rw = Rw + calc_water_transport_rt(i, j, i - 1, j, grid)

    if j < grid.row - 1:  # between grid (i,j) and (i, j+1)
        Rw = Rw + calc_water_transport_rt(i, j, i, j + 1, grid)

    if j > 0:  # between grid (i,j) and (i, j-1)
        Rw = Rw + calc_water_transport_rt(i, j, i, j - 1, grid)

    # =========================================================================
    # Compute the boundary advection and diffusion
    # =========================================================================
    if i == grid.col - 1:
        Rw = Rw + grid.dy[i, j] * grid.dz[i, j] * grid.qw * (1. - grid.S_res) / (365. * 24. * 3600.)

    # =========================================================================
    # Compute the sink or source term
    # =========================================================================
    if (grid.indc1[i, j] == 0 and grid.sh_0[i, j] > 0) or \
        (grid.indc1[i, j] == 1 and grid.sg_0[i, j] > 0):
        # Dissociate or Form methane hydrate
        Rw = Rw - grid.vb[i, j] * Mw * N_hydration * \
            grid.fluids.reaction_rate()

    # =========================================================================
    # Compute the change in storage term
    # =========================================================================
    so_temp = 0. * (grid.indc2[i, j] == 1) + grid.so[i, j] * (grid.indc2[i, j] 
        > 1)
    if (grid.indc2[i, j] == 1) or (grid.dng[i, j] <= 0):
        sg_temp = 0.
    else:
        sg_temp = grid.x_g_hc[i, j] * so_temp * grid.dno[i, j] / \
            (grid.dng[i, j] * (1 - grid.x_g_hc[i, j]))
    sw_temp = 1. - so_temp - sg_temp

    Rw = - Rw + grid.vb[i, j] * (grid.phi[i, j] * sw_temp * grid.dnw[i, j] * \
        (1. - grid.cl[i, j]) - grid.phi_0[i, j] * grid.sw_0[i, j] * 
        grid.dnw_0[i, j] * (1. - grid.cl_0[i, j])) / dt

    return Rw


def calc_Rc(i, j, dt, grid):
    """
    Calculate the residual of water mass conservation equation

    Parameters
    ----------
    i : int
        Col index to the present model grid cell
    j : int
        Row index to the present model grid cell
    dt : float
        Present model time step
    grid : utf.ModelGrid
        A UT Fracture Model `utf.ModelGrid` object that contains all of the
        fracture and grid properties

    Returns
    -------
    Rw : float
        Residual of water mass conservation equation at the given grid point 
        (i,j)

    """
    # Initialize the present value
    Rc = 0.
    # =========================================================================
    # Compute the advective & Diffusive transport
    # =========================================================================
    if i < grid.col - 1:  # between grid (i,j) and (i+1, j)
        Rc = Rc + calc_salt_transport_rt(i, j, i + 1, j, grid)

    if i > 0:  # between grid (i,j) and (i-1, j)
        Rc = Rc + calc_water_transport_rt(i, j, i - 1, j, grid)

    if j < grid.row - 1:  # between grid (i,j) and (i, j+1)
        Rc = Rc + calc_water_transport_rt(i, j, i, j + 1, grid)

    if j > 0:  # between grid (i,j) and (i, j-1)
        Rc = Rc + calc_water_transport_rt(i, j, i, j - 1, grid)

    # =========================================================================
    # Compute the boundary advection and diffusion
    # =========================================================================
    if i == grid.col - 1:
        Rc = (Rc + grid.dy[i, j] * grid.dz[i, j] * grid.qw * grid.S_res / 
            (365. * 24. * 3600.))

    # =========================================================================
    # Compute the sink or source term
    # =========================================================================

    # =========================================================================
    # Compute the change in storage term
    # =========================================================================
    so_temp = 0. * (grid.indc2[i, j] == 1) + grid.so[i, j] * (grid.indc2[i, j] 
        > 1)
    if (grid.indc2[i, j] == 1) or (grid.dng[i, j] <= 0):
        sg_temp = 0.
    else:
        sg_temp = grid.x_g_hc[i, j] * so_temp * grid.dno[i, j] / (grid.dng[i, 
            j] * (1 - grid.x_g_hc[i, j]))
    sw_temp = 1. - so_temp - sg_temp

    Rc = - Rc + grid.vb[i, j] * (grid.phi[i, j] * sw_temp * grid.dnw[i, j] * 
        grid.cl[i, j] - grid.phi_0[i, j] * grid.sw_0[i, j] * grid.dnw_0[i, j] 
        * grid.cl_0[i, j]) / dt

    return Rc


def calc_Rhc(i, j, dt, grid):
    """
    Calculate the residual of hydrocarbon mass conservation equation

    Parameters
    ----------
    i : int
        Col index to the present model grid cell
    j : int
        Row index to the present model grid cell
    dt : float
        Present model time step
    grid : utf.ModelGrid
        A UT Fracture Model `utf.ModelGrid` object that contains all of the
        fracture and grid properties

    Returns
    -------
    Rhc : float
        Residual of water mass conservation equation at the given grid point 
        (i,j)

    """
    # Set some constants for the case of hydrate formation
    Mm = 0.016

    # Initialize the present value
    Rhc = 0.
    # =========================================================================
    # Compute the advective & Diffusive transport
    # =========================================================================
    if i < grid.col - 1:  # between grid (i,j) and (i+1, j)
        Rhc = Rhc + calc_hydrocarbon_transport_rt(i, j, i + 1, j, grid)

    if i > 0:  # between grid (i,j) and (i-1, j)
        Rhc = Rhc + calc_hydrocarbon_transport_rt(i, j, i - 1, j, grid)

    if j < grid.row - 1:  # between grid (i,j) and (i, j+1)
        Rhc = Rhc + calc_hydrocarbon_transport_rt(i, j, i, j + 1, grid)

    if j > 0:  # between grid (i,j) and (i, j-1)
        Rhc = Rhc + calc_hydrocarbon_transport_rt(i, j, i, j - 1, grid)

    # =========================================================================
    # Compute the boundary advection and diffusion
    # =========================================================================
    if i == grid.col - 1:
        # Rhc = Rhc + grid.dy[i, j] * grid.dz[i, j] * grid.qo / (365. * 24. * 3600.)
        Rhc = Rhc + grid.qo * (grid.wb * grid.dy[-1,0]) / (365. * 
            24. * 3600.)

    # =========================================================================
    # Compute the sink or source term
    # =========================================================================
    if (grid.indc1[i, j] == 0 and grid.sh_0[i, j] > 0) or (grid.indc1[i, j] == 
        1 and grid.sg_0[i, j] > 0):
        
        # Dissociate or Form methane hydrate
        Rhc = Rhc - grid.vb[i, j] * Mm * grid.fluids.reaction_rate()
    
    Rhc = Rhc - grid.vb[i,j] * grid.q_sink[i,j]
    # =========================================================================
    # Compute the change in storage term
    # =========================================================================
    so_temp = 0. * (grid.indc2[i, j] == 1) + grid.so[i, j] * (grid.indc2[i, j] 
        > 1)
    if (grid.indc2[i, j] == 1) or (grid.dng[i, j] <= 0):
        sg_temp = 0.
    else:
        sg_temp = grid.x_g_hc[i, j] * so_temp * grid.dno[i, j] / \
            (grid.dng[i, j] * (1 - grid.x_g_hc[i, j]))
    sw_temp = 1. - so_temp - sg_temp

    Rhc = (- Rhc + grid.vb[i, j] * (grid.phi[i, j] * sw_temp * grid.dnw[i, j] 
        * (1. - grid.cl[i, j]) * grid.cm[i, j] - grid.phi_0[i, j] *
        grid.sw_0[i, j] * grid.dnw_0[i, j] * (1. - grid.cl_0[i, j]) *
        grid.cm_0[i, j]) / dt + grid.vb[i, j] * (grid.phi[i, j] * so_temp *
        grid.dno[i, j] - grid.phi_0[i, j] * grid.so_0[i, j] * grid.dno_0[i,
        j]) / dt + grid.vb[i, j] * (grid.phi[i, j] * sg_temp * grid.dng[i,
        j] - grid.phi_0[i, j] * grid.sg_0[i, j] * grid.dng_0[i, j]) / dt)

    return Rhc


def calc_Rt(i, j, dt, grid, adv_opt=1, adv_opt_g=1, T_opt=1):
    """
    Calculate the residual of hydrocarbon mass conservation equation

    Parameters
    ----------
    i : int
        Col index to the present model grid cell
    j : int
        Row index to the present model grid cell
    dt : float
        Present model time step
    grid : utf.ModelGrid
        A UT Fracture Model `utf.ModelGrid` object that contains all of the
        fracture and grid properties

    Returns
    -------
    Rhc : float
        Residual of water mass conservation equation at the given grid point 
        (i,j)

    """
    # Set some constants related to the thermodynamics
    T0 = 0.
    L = 50000. * (1. / (0.016 + 5.75 + 0.018))
    Mh = 0.1195

    # Initialize the present value
    Rt = 0.
    # =========================================================================
    # Compute the advective & Diffusive transport
    # =========================================================================
    if i < grid.col - 1:  # between grid (i,j) and (i+1, j)
        Rt = Rt + calc_heat_transport_rt(i, j, i + 1, j, grid, 1, 1)

    if i > 0:  # between grid (i,j) and (i-1, j)
        Rt = Rt + calc_heat_transport_rt(i, j, i - 1, j, grid, 1, 1)

    if j < grid.row - 1:  # between grid (i,j) and (i, j+1)
        Rt = Rt + calc_heat_transport_rt(i, j, i, j + 1, grid, 1, 1)

    if j > 0:  # between grid (i,j) and (i, j-1)
        Rt = Rt + calc_heat_transport_rt(i, j, i, j - 1, grid, 1, 1)

    # =========================================================================
    # Compute the boundary advection and diffusion
    # =========================================================================
    # Geothermal heat flux
    if i == grid.col - 1:
        Rt = Rt + grid.dy[i, j] * grid.dz[i, j] * grid.qt

    # Lateral heat transprot: Assume no temperature change 50 m away from the fracture
    Rt = Rt - grid.lambda_r[i, j] * (grid.T[i, j] - grid.T_ini[i, j]) / 50. * \
        (2. * np.pi * 50. * grid.dx[i, j])

    # =========================================================================
    # Compute the sink or source term
    # =========================================================================
    if (grid.indc1[i, j] == 0 and grid.sh_0[i, j] > 0) or (grid.indc1[i, j] == 
        1 and grid.sg_0[i, j] > 0):
        
        # Dissociate or Form methane hydrate
        Rt = Rt + grid.vb[i, j] * Mh * grid.fluids.reaction_rate() * L

    # =========================================================================
    # Compute the change in storage term
    # =========================================================================
    # Heat storage term for flow in fractures
    Rt = -Rt + grid.vb[i, j] * grid.Heat_Capacity_ini[i, j] * (grid.T[i, j] - 
        grid.T_0[i, j]) / dt

    
    return Rt

def check_rsid(r1, r2, r3, r4):
    """
    docstring for check_rsid

    """
    if np.isnan(r1):
        print('Item 1')
    elif np.isnan(r2):
        print('Item 2')
    elif np.isnan(r3):
        print('Item 3')
    elif np.isnan(r4):
        print('Item 4')
