# Fanghe Zhao

## Summary

I'm a postdoctoral researcher at the University of Wyoming. I received my Ph.D. in Atmospheric Chemistry & Meteorology from Georgia Tech, where I also earned an M.S. in Computational Science & Engineering. My research combines numerical modeling, observations, and machine learning to study air quality and regional climate, from ozone and aerosol chemistry over China to machine-learning emulation of dynamically downscaled snowpack over the western United States. I build high-performance scientific software in Python, JAX, C++, and Fortran, including GPU ports of weather and chemical transport models, and I maintain open-source tools for statistics, regridding, and scientific data analysis.

## Publications

### Journal articles

1. **F. Zhao**, Y. Wang, S. Xi (2026). Localized pollutant emission increases in China due to COVID-19 lockdowns. *Environmental Science: Atmospheres, 6(2), 213-223*. https://doi.org/10.1039/d5ea00095e
2. **F. Zhao**, Y. Wang, S. Xi (2025). Meteorological Control on Ozone Response to NOx Emission Reduction Events: Evidence From the Spring Festival Periods. *Geophysical Research Letters, 52(23), e2025GL118737*. https://doi.org/10.1029/2025gl118737
3. S. Xi, Y. Wang, X. Yuan, Z. Feng, **F. Zhao**, Y. Zhang, X. Wang (2025). The Speciated Isoprene Emission Model with the MEGAN Algorithm for China (SieMAC). *Geoscientific Model Development, 18(22), 8627-8649*. https://doi.org/10.5194/gmd-18-8627-2025
4. **F. Zhao**, Y. Wang, S. Xi (2025). Chemically Induced Decline in Wintertime SO₂ Emission Control Efficacy. *Environmental Science & Technology Letters, 12(9), 1190-1196*. https://doi.org/10.1021/acs.estlett.5c00731
5. Y. Wang, S. Xi, **F. Zhao**, L. G. Huey, T. Zhu (2023). Decreasing Production and Potential Urban Explosion of Nighttime Nitrate Radicals amid Emission Reduction Efforts. *Environmental Science & Technology, 57(50), 21306-21312*. https://doi.org/10.1021/acs.est.3c09259

### Preprints

1. **F. Zhao**, S. Rahimi, M. Bukovsky, C. Thackeray, K. Singh, J. Norris, A. Marshall, A. Hall, W. Liu, L. Huang (2026). SWEDE v2: Emulating western US Dynamically Downscaled Snow Water Equivalent from Native CESM2 Large Ensemble. *EGUsphere [preprint]*. https://doi.org/10.5194/egusphere-2026-7362
2. **F. Zhao**, S. Rahimi, M. Bukovsky, K. Singh, C. Thackeray, J. Norris, A. Hall, W. Liu (2026). SWEDE v1.0: emulating dynamically downscaled snow water equivalent across the western United States depends on training data composition. *EGUsphere [preprint]*. https://doi.org/10.5194/egusphere-2026-5377
3. W. Liu, S. Rahimi, M. Frediani, B. Hatchett, C. Thackeray, E. Taciroglu, **F. Zhao**, A. Hall, K. Singh, T. Juliano (2026). Weakened downslope winds and slower simulated nighttime spread of the Camp Fire under warming. *Research Square [preprint]*. https://doi.org/10.21203/rs.3.rs-11020281/v1
4. H. Wang, **F. Zhao**, Y. Wang, H.-J. Wang, G. Wu, S. Xi, W. Liu (2026). A Changing North Atlantic Background Amplifies Western European Heatwaves. *EarthArXiv [preprint]*. https://doi.org/10.31223/x55z2c

### Working papers in economics and finance

1. **F. Zhao** (2026). Borrow Short, Lend Long: Maturity Mismatch, the Credit Boom, and the Early Warning of Financial Crises. *SSRN*. https://doi.org/10.2139/ssrn.6978898
2. **F. Zhao** (2026). A Cap-and-Damp Framework for Credit-Cycle Stability Through Tradeable Maturity Mismatch Permits. *SSRN*. https://doi.org/10.2139/ssrn.6704979
3. **F. Zhao** (2026). ESG Ratings as a Sector Classifier with a Within-sector Volatility Signal. *SSRN*. https://doi.org/10.2139/ssrn.6845681
4. **F. Zhao** (2026). Slow and unowned commitments damp political polarization in a model electorate. *SSRN*. https://doi.org/10.2139/ssrn.7443023

## Ongoing Research

1. Anthropogenic Emissions Drive Elevated Springtime Surface Ozone Levels in China

2. Machine Learning Acceleration of Atmospheric Chemistry Mechanism Calculations

## Software

### Atmospheric and climate models

- [WRF-GPU](https://github.com/fzhao70/WRF-GPU): OpenACC GPU fork of the WRF-ARW modeling system (WRF v4.8.1).
- JaxREAM (private): Modular JAX port of the REAM regional chemical transport model that runs on GPU or CPU, coupling the standalone chemistry, transport, deposition, photolysis, and emission libraries below.
- SMVGEAR (private): Differentiable, GPU-capable JAX chemistry solver for large, stiff atmospheric mechanisms, with a port of the SMVGEAR II Gear solver and Rosenbrock methods.
- MINT (private): Mass-conserving tracer transport in JAX: Walcek monotone advection and implicit vertical diffusion, ported from REAM.
- DepConv (private): JAX port of REAM's dry deposition, wet deposition, KF-eta convective transport and scavenging, and in-cloud HNO₃ scavenging.
- FastJ (private): JAX implementation of Fast-J for online atmospheric photolysis calculations.
- EMIS_GEOS (private): JAX port of REAM's emissions: anthropogenic, MEGAN biogenic, soil NOx, aircraft NOx, and lightning NOx.
- REWIND (private): Backward transport on the model grid with MINT: influence maps, emission footprints, back trajectories, and vertical profiles for any observation.
- [Chem_Grid](https://github.com/fzhao70/Chem_Grid): Shared grid geometry package for the JAX chemistry libraries, including WRF Lambert conformal projection and bilinear and conservative regridding.
- [Chem_Solver](https://github.com/fzhao70/Chem_Solver): SMVGEAR-like chemical kinetics solver in Python for stiff atmospheric chemistry.
- [ATTM](https://github.com/fzhao70/ATTM): 2D atmospheric tracer transport model with advection, diffusion, and deposition.
- [Rookie-2_D-model](https://github.com/fzhao70/Rookie-2_D-model): Shallow water equation model for teaching undergraduate atmospheric modeling.

### Machine learning for Earth science

- [SWEDE_model](https://github.com/fzhao70/SWEDE_model): Dual-encoder Swin U-Net that downscales coarse daily atmospheric forcing to 9 km snow water equivalent over western North America.
- [Fortran-Torch](https://github.com/fzhao70/Fortran-Torch): Framework for calling PyTorch neural networks directly from Fortran scientific codes without a Python runtime.
- [AdaptChem](https://github.com/fzhao70/AdaptChem): Toolkit for adapting pre-trained neural networks to new atmospheric chemistry mechanisms and observations.
- [Mamba3_Torch](https://github.com/fzhao70/Mamba3_Torch): Pure-PyTorch, differentiable SISO and MIMO port of Mamba-3 with no custom CUDA dependencies.
- AutoGrowNetwork (private): Automated search for the growth law of neural networks that start from a linear map and add neurons until they fit.
- [Dynamically-Expandable-Network](https://github.com/fzhao70/Dynamically-Expandable-Network): PyTorch implementation of neural networks that grow in width and depth during training.

### Statistics and scientific Python tools

- [gamlss-python](https://github.com/fzhao70/gamlss-python): Pure Python port of the R packages gamlss and gamlss.dist, verified numerically against R.
- [rrng](https://github.com/fzhao70/rrng): Reproduces R's native random number generator bit-for-bit in pure Python.
- [OT-SB](https://github.com/fzhao70/OT-SB): Library for optimal transport and Schrödinger bridge problems.
- [NCL-tools](https://github.com/fzhao70/NCL-tools): NumPy implementations of NCL functions for heat stress, extreme value statistics, and meteorological calculations.
- [ESMF_regrid](https://github.com/fzhao70/ESMF_regrid): Python implementation of NCL's ESMF_regrid using ESMPy.
- [web-mapplot](https://github.com/fzhao70/web-mapplot): Python library for interactive web-based geographical visualization.
- [dview](https://github.com/fzhao70/dview): Command line viewer for quickly inspecting scientific data files.
- [TUV-batch-python](https://github.com/fzhao70/TUV-batch-python): Python interface for running the TUV radiation model in batch.
- [Ozone-Premature-mortality](https://github.com/fzhao70/Ozone-Premature-mortality): Calculator for premature mortality attributable to ozone exposure.
- [awesome-atmosphere-climate-data](https://github.com/fzhao70/awesome-atmosphere-climate-data): Curated list of atmospheric and climate datasets with sources, citations, and access methods.
- [airborne-rpi-measurement](https://github.com/fzhao70/airborne-rpi-measurement): Raspberry Pi 4 airborne measurement system that logs GPS, environmental, and system data.

### Economics and finance

- [CLAMP_Framework](https://github.com/fzhao70/CLAMP_Framework): Reduced-form dynamical model and figure scripts for the cap-and-damp maturity mismatch permit framework.
- [libwd](https://github.com/fzhao70/libwd): Python library for calculating and pricing weather derivatives.
- [OrderBook](https://github.com/fzhao70/OrderBook): Thread-safe order book for trading stocks and derivatives in Python and NumPy.

## Course Projects

1. Machine Learning on PM2.5 pattern variation

Applied unsupervised (K-means) and supervised (XGBoost, Random Forest) machine learning methods to
identify regional and seasonal PM2.5 pollution patterns across 317 Chinese cities, revealing dominant
meteorological and chemical factors influencing air quality from 2015–2023.

https://fzhao70.github.io/CS7641/

2. Building Structure’s Response to Earthquakes

Developed and validated deep learning models (LSTM, TCN, Transformer, RNN) to rapidly predict building
displacement during earthquakes, significantly outperforming traditional finite-element methods and enabling
real-time structural response assessment.

https://drive.google.com/drive/folders/18r6nHD6npJeKftElL2SvyknGMS-iuLBs?usp=sharing
