
import numpy as np
import matplotlib.pyplot as plt

# Read data
data = np.load("scaling_data.npz", allow_pickle=True)
n_finished = len(data['speed'])
total_resolution = np.prod(data['resolutions'][:n_finished], axis=1)
speed = data['speed']
bandwidth = data['bandwidth']

fig, ax = plt.subplots(2, 2, figsize=(8, 8))
ax[0,0].loglog(total_resolution, speed, 'o-')
ax[0,0].set_xlabel('N = Nx*Ny*Nz')
ax[0,0].set_ylabel('Speed (mode-stages/cpu-sec)')
ax[0,0].grid()
ax[0,1].semilogx(total_resolution, speed, 'o-')
ax[0,1].set_xlabel('N = Nx*Ny*Nz')
ax[0,1].set_ylabel('Speed (mode-stages/cpu-sec)')
ax[0,1].set_ylim(0, None)
ax[0,1].grid()
ax[1,0].loglog(total_resolution, bandwidth/1e12, 'o-')
ax[1,0].set_xlabel('N = Nx*Ny*Nz')
ax[1,0].set_ylabel('Bandwidth (TB/s)')
ax[1,0].grid()
ax[1,1].semilogx(total_resolution, bandwidth/1e12, 'o-')
ax[1,1].set_xlabel('N = Nx*Ny*Nz')
ax[1,1].set_ylabel('Bandwidth (TB/s)')
ax[1,1].set_ylim(0, None)
ax[1,1].grid()

fig.suptitle(data['title'])
fig.tight_layout()
fig.savefig("speed_scaling.pdf")
