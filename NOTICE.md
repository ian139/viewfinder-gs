# Third-Party Notices and Attribution

`viewfinder-gs` is licensed under the MIT License (see [LICENSE](LICENSE)).
It integrates with the following third-party software and research datasets, which remain governed by their own licenses and terms of use:

## 1. `electronicarts/perf-gs`

- **Repository:** <https://github.com/electronicarts/perf-gs>
- **License:** BSD 3-Clause License (Copyright Electronic Arts Inc.)
- **Usage:** `viewfinder-gs` wraps `perf-gs` as an external GPU 3D Gaussian Splatting training and rendering backend (via `third_party/perf-gs`, which is excluded from this repository and cloned by `scripts/setup.sh`). No `perf-gs` source code is redistributed inside `viewfinder-gs`.

## 2. Research Datasets

Starter scenes referenced in documentation, benchmarks, and setup scripts are downloaded directly from their original authors via `perf-gs` helper scripts and are excluded from this repository:

- **Tanks and Temples (`truck`, `train`):**
  Arno Knapitsch, Jaesik Park, Qian-Yi Zhou, and Vladlen Koltun, *"Tanks and Temples: Benchmarking Large-Scale Scene Reconstruction"*, ACM Transactions on Graphics (SIGGRAPH 2017). <https://www.tanksandtemples.org/>
- **Deep Blending (`playroom`, `drjohnson`):**
  Peter Hedman, Julien Philip, True Price, Jan-Michael Frahm, George Drettakis, and Gabriel Brostow, *"Deep Blending for Free-Viewpoint Image-Based Rendering"*, ACM Transactions on Graphics (SIGGRAPH Asia 2018). <https://repo-sam.inria.fr/fungraph/deep-blending/>

## 3. Core Python Dependencies

- **Gymnasium** (MIT License)
- **NumPy / SciPy / Pillow** (BSD / HPND Licenses)
- **PyTorch / Stable-Baselines3 / sb3-contrib** (BSD / MIT Licenses, optional `[rl]` extras)
