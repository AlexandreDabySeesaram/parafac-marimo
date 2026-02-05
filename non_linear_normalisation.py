import numpy as np
import matplotlib.pyplot as plt
import tensorly as tl
from tensorly.decomposition import parafac
from tensorly.cp_tensor import cp_normalize

nx, ny, nz = 60, 60, 40
x = np.linspace(-2, 2, nx)
y = np.linspace(-2, 2, ny)
z = np.linspace(1, 2, nz)


X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

# f(x,y,z) = exp(-(x^2 + y^2)) * cos(z) + (x*y) * sin(z)
# data = np.exp(-(X**2 + Y**2)) * np.cos(Z) + (X * Y) * np.sin(Z)
#data = (X**2 + Y**2) * np.cos(Z)
data = (X**2 + Y**2) * Z**2



print(f"shape of data is {data.shape}")

rank = 2
weights, modes  = parafac(data, rank=rank, init='svd')

cp_tensor = cp_normalize((weights, modes))
weights, modes = cp_tensor


mode_x, mode_y, mode_z = modes
print(f"modes shape is {len(modes)}")
#normalised_z = np.ones_like(mode_z)
#breakpoint()
normalised_z = np.sign(mode_z) # to keep the sign
cleansed_tensor = tl.cp_to_tensor((weights, [mode_x, mode_y, normalised_z]))
data_recon_debug = tl.cp_to_tensor((weights, [mode_x, mode_y, mode_z]))



# Take a slice to visualize (it will be uniform across Z now)
cleansed_xy = cleansed_tensor[:, :, nz//2]

fig, ax = plt.subplots(2, 2, figsize=(12, 5))

# Original slice at a specific Z
#ax[0].contourf(x, y, data[:, :, nz//2])
ax[0,0].contourf(x, y, data_recon_debug[:,:,nz//2])
ax[0,0].set_title("Original Slice (at mid-Z)")
ax[0,0].set_xlabel("X")
ax[0,0].set_ylabel("Y")

# Cleansed version (Z-dependence removed)
ax[1,0].contourf(x, y, cleansed_xy)
ax[1,0].set_title("Cleansed X-Y Dependence (Z effects removed)")
ax[1,0].set_xlabel("X")
ax[1,0].set_ylabel("Y")


# Original slice at a specific Z
#ax20].contourf(x, y, data[:, :, nz//2])
ax[0,1].contourf(x, y, data_recon_debug[:,:,nz//3])
ax[0,1].set_title("Original Slice (at third-Z)")
ax[0,1].set_xlabel("X")
ax[0,1].set_ylabel("Y")

cleansed_xy_2 = cleansed_tensor[:, :, nz//3]
# Cleansed version (Z-dependence removed)
ax[1,1].contourf(x, y, cleansed_xy_2)
ax[1,1].set_title("Cleansed X-Y Dependence (Z effects removed)")
ax[1,1].set_xlabel("X")
ax[1,1].set_ylabel("Y")



plt.show()


# 3. Inspect the Modes
fig, axes = plt.subplots(1, 3, figsize=(10, 4))

# Plot X-modes (modes[0])
axes[0].plot(x, modes[0][:, 0], label='Comp 1 ')
axes[0].plot(x, modes[0][:, 1], label='Comp 2 ')
axes[0].set_title("X-Axis Modes")
axes[0].legend()

# Plot Y-modes (modes[1])
axes[1].plot(y, modes[1][:, 0], label='Comp 1 ')
axes[1].plot(y, modes[1][:, 1], label='Comp 2 ')
axes[1].set_title("Y-Axis Modes")
axes[1].legend()

# Plo2 Z-modes (modes[2])
axes[2].plot(z, modes[2][:, 0], label='Comp 1 ')
axes[2].plot(z, modes[2][:, 1], label='Comp 2 ')
axes[2].set_title("Z-Axis Modes")
axes[2].legend()
plt.show()
