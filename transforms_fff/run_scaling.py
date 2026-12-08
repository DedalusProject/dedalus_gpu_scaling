"""Scaling script for 2D Rayleigh-Benard."""

import time
import numpy as np
import cupy as cp
from mpi4py import MPI
from collections import defaultdict
import dedalus.public as d3
import logging
logger = logging.getLogger(__name__)
from cupyx.profiler import benchmark



def run(Nx, Ny, Nz, dealias, dtype, array_namespace):

    # Bases
    coords = d3.CartesianCoordinates('x', 'y', 'z')
    dist = d3.Distributor(coords, dtype=dtype, array_namespace=array_namespace)
    xbasis = d3.RealFourier(coords['x'], size=Nx, bounds=(0, 1), dealias=dealias, library='matrix')
    ybasis = d3.RealFourier(coords['y'], size=Ny, bounds=(0, 1), dealias=dealias, library='matrix')
    zbasis = d3.RealFourier(coords['z'], size=Nz, bounds=(0, 1), dealias=dealias, library='matrix')

    # Fields
    u = dist.Field(name='u', bases=(xbasis, ybasis, zbasis))
    u.preset_scales(u.domain.dealias)

    # Test
    def roundtrip():
        u['g']
        u['c']
    cp.cuda.runtime.deviceSynchronize()
    result = benchmark(roundtrip, n_warmup=3, max_duration=5)
    times = np.max(result.gpu_times, axis=0) # max over devices
    logger.info(f"Roundtrip time: {times.mean():.2e} +- {times.std():.2e} s ({len(times)} runs)")

    # Return stats
    stats = {}
    stats['run_time'] = run_time = np.sum(times)
    stats['cpus'] = cpus = dist.comm.size
    stats['modes'] = modes = np.prod(u.domain.global_shape(dist.coeff_layout, scales=[1,1,1]))
    stats['stages'] = stages = len(times)
    stats['cpu_hours'] = cpus * run_time / 3600
    stats['speed'] = modes * stages / cpus / run_time
    stats['bandwidth'] =  4 * (dealias + dealias**2 + dealias**3) * np.dtype(dtype).itemsize * modes * stages / run_time
    return stats


# Scaling run parameters
Nx = [32, 48, 64, 96, 128, 192, 256, 384, 512]
resolutions = [(n, n, n) for n in Nx]
dealias = 3/2
dtype = np.float64
array_namespace = cp

# Gather statistics
data = defaultdict(list)
data['dealias'] = dealias
data['dtype'] = dtype
data['array_namespace'] = array_namespace.__name__
if array_namespace.__name__ == 'cupy':
    data['title'] = f"FFF roundtrip on GPU ({MPI.COMM_WORLD.Get_size()} ranks)"
else:
    data['title'] = f"FFF roundtrip on CPU ({MPI.COMM_WORLD.Get_size()} ranks)"

for i, (Nx, Ny, Nz) in enumerate(resolutions):
    logger.info(f"Timing with Nx={Nx}, Ny={Ny}, Nz={Nz}")
    stats = run(Nx, Ny, Nz, dealias, dtype, array_namespace)
    # Save stats
    if MPI.COMM_WORLD.rank == 0:
        data['resolutions'] = resolutions[:i+1]
        for key, value in stats.items():
            data[key].append(value)
        np.savez("scaling_data.npz", **data)
