import matplotlib.pyplot as plt
import numpy as np
import random
import os

from deeplense.lens import DeepLens

base_dir = os.path.dirname(os.path.abspath(__file__))
save_dir = os.path.join(base_dir, '../data/Model_II/no_sub/')
os.makedirs(save_dir, exist_ok=True)

num_sim = int(5e3)

for i in range(num_sim):
    lens = DeepLens()
    lens.make_single_halo(1e12)
    lens.make_no_sub()
    lens.set_instrument('Euclid')
    lens.make_source_light_mag()
    lens.simple_sim_2()
    File = lens.image_real
    np.save(save_dir + 'no_sub_sim_' + str(random.getrandbits(128)), File)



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
