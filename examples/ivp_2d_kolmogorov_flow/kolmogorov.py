'''
Kolmogorov flow d3
'''
import numpy as np
import dedalus.public as d3
import logging
logger = logging.getLogger(__name__)


def run(Nx, Ny, timestep, iterations, dtype, array_namespace, outputs=False, stats=False):

    # Fixed parameters
    Lx = Ly = 2 * np.pi
    nu = 0.025
    dealias = 3/2
    timestepper = d3.RK222

    # Bases
    coords = d3.CartesianCoordinates('x', 'y')
    dist   = d3.Distributor(coords, dtype=dtype, array_namespace=array_namespace)
    xbasis = d3.RealFourier(coords['x'], size=Nx, bounds=(0, Lx), dealias=dealias)
    ybasis = d3.RealFourier(coords['y'], size=Ny, bounds=(0, Ly), dealias=dealias)

    # Fields
    psi = dist.Field(name='psi', bases=(xbasis, ybasis))
    omega = dist.Field(name='omega', bases=(xbasis, ybasis))
    f = dist.Field(name='f', bases=ybasis)
    f_u = dist.Field(name='f_u', bases=ybasis)
    tau_psi = dist.Field(name='tau_psi')

    # Substitutions
    dx = lambda A: d3.Differentiate(A, coords['x'])
    dy = lambda A: d3.Differentiate(A, coords['y'])
    J  = lambda A, B: dx(A)*dy(B) - dy(A)*dx(B)
    u = -dy(psi)
    v =  dx(psi)
    u_vec = d3.skew(d3.grad(psi))

    # Forcing
    x = dist.local_grid(xbasis)
    y = dist.local_grid(ybasis)
    f['g'] = - 4*np.cos(4*y)
    f_u['g'] = np.sin(4*y)

    # Initial condition
    psi.fill_random(seed=6)
    psi.low_pass_filter(scales=0.25)
    psi['g'] *= 1e-8

    # Problem
    problem = d3.IVP([psi, omega], namespace=locals())
    problem.add_equation("dt(omega) - nu*lap(omega) + integ(psi) = -J(psi, omega) + f")
    problem.add_equation("omega - lap(psi) = 0")

    # Solver
    solver = problem.build_solver(timestepper)
    solver.stop_iteration = iterations

    # Outputs
    if outputs:
        snapshots = solver.evaluator.add_file_handler("snapshots", iter=100)
        snapshots.add_tasks(solver.state)

    # Flow properties
    if stats:
        flow = d3.GlobalFlowProperty(solver, cadence=10)
        flow.add_property(0.5*(u**2 + v**2)/(2*np.pi)**2, name='KE')
        flow.add_property((u*f_u)/(2*np.pi)**2, name='I')
        flow.add_property(nu*(dx(u)**2 + dy(u)**2 + dx(v)**2 + dy(v)**2)/(2*np.pi)**2, name='D')

    # Main loop
    try:
        logger.info('Starting main loop')
        while solver.proceed:
            solver.step(timestep)
            if (solver.iteration-1) % 10 == 0:
                if stats:
                    KE = flow.volume_integral('KE')
                    I  = flow.volume_integral('I')
                    D  = flow.volume_integral('D')
                    logger.info('Iteration=%i, Time=%e, dt=%e, KE=%f, I=%f, D=%f' % (solver.iteration, solver.sim_time, timestep, KE, I, D))
                else:
                    logger.info('Iteration=%i, Time=%e, dt=%e' % (solver.iteration, solver.sim_time, timestep))

    except:
        logger.error('Exception raised, triggering end of main loop.')
        raise
    finally:
        stats = solver.log_stats()
    return stats


if __name__ == "__main__":

    try:
        import cupy as cp
        array_namespace = cp
    except ImportError:
        array_namespace = np

    # Parameters
    Nx = 1024
    Ny = 1024
    timestep = 1e-3
    iterations = 500
    dtype = np.float64
    outputs = True
    stats = True

    run(Nx, Ny, timestep, iterations, dtype, array_namespace, outputs=outputs, stats=stats)
