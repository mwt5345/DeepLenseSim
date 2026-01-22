import matplotlib.pyplot as plt
import numpy as np
import random
import os
from deeplense.lens import DeepLens

# Number of sims
num_sim = int(5e3)
axion_masses = 10**np.random.uniform(-24,-22,num_sim)
base_path = os.path.join(os.getcwd(), 'data', 'Model_I_test', 'axion')
os.makedirs(base_path, exist_ok=True)

for i in range(num_sim):
    lens = DeepLens(axion_mass=axion_masses[i])
    lens.make_single_halo(1e12)
    lens.make_vortex(3e10)
    lens.make_source_light()
    lens.simple_sim()

    filename = f"axion_sim_{random.getrandbits(128)}.npz"
    path = os.path.join(base_path, filename)

    np.savez(path,
             image=lens.image_real,
             axion_mass=axion_masses[i])

if False:
    plt.figure(figsize=(10,5))
    plt.subplot(2,2,1)
    plt.imshow(lens.image_real)
    plt.colorbar()
    plt.subplot(2,2,2)
    plt.imshow(np.sqrt(lens.image_real))
    plt.colorbar()
    plt.subplot(2,2,3)
    plt.imshow(lens.poisson)
    plt.colorbar()
    plt.subplot(2,2,4)
    plt.imshow(lens.bkg)
    plt.colorbar()
    plt.show()
