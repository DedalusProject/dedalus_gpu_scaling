"""Scaling script for 2D Rayleigh-Benard."""

import numpy as np
import cupy as cp
from mpi4py import MPI
from collections import defaultdict
import kolmogorov as sim
import logging
logger = logging.getLogger(__name__)


# Scaling run parameters
Nx = [128, 192, 256, 512, 768, 1024, 1536, 2048]
resolutions = [(n, n) for n in Nx]
dtype = np.float64
array_namespace = cp

# Gather statistics
data = defaultdict(list)
data['resolutions'] = resolutions
data['dtype'] = dtype
data['array_namespace'] = array_namespace.__name__
if array_namespace.__name__ == 'cupy':
    data['title'] = "2D Kolmogorov on GPU"
else:
    data['title'] = f"2D Kolmogorov on CPU ({MPI.COMM_WORLD.Get_size()} cores)"
for Nx, Ny in resolutions:
    # Run
    logger.info(f"Running simulation with Nx={Nx}, Ny={Ny}")
    timestep = 0.5 / Ny
    iterations = 100
    stats = sim.run(Nx, Ny, timestep, iterations, dtype, array_namespace, outputs=False, stats=False)
    # Save stats
    if MPI.COMM_WORLD.rank == 0:
        for key, value in stats.items():
            data[key].append(value)
        np.savez("scaling_data.npz", **data)
