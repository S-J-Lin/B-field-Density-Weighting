# How POLARIS computes thermal dust polarization maps

**Repository inspected:** public `polaris-MCRT/POLARIS` repository, default branch `master-basic`, commit [`03280f5`](https://github.com/polaris-MCRT/POLARIS/commit/03280f5a555952bd5c6c3dcd7c881454ed637c24), committed 2025-05-13.

**Research date:** 2026-08-23.

**Scope:** thermal dust continuum ray tracing and Stokes integration only. The magnetic-field model itself is deliberately excluded.

## Executive answer

POLARIS does **not** form a dust-polarization image by simply summing density-weighted local polarization vectors. For each detector pixel and wavelength it:

1. launches a ray at the far side of the model;
2. walks that ray through the intersected grid cells;
3. calculates in every cell a thermal source vector \(\mathbf j=(j_I,j_Q,j_U,j_V)^T\) from dust number density, grain-size/material weights, absorption cross sections, the Planck function, temperature, projected magnetic-field direction, and alignment-dependent polarization cross sections;
4. builds a full \(4\times4\) extinction/conversion matrix from extinction, linear-polarization, and circular-polarization cross sections;
5. solves \(d\mathbf S/ds=\mathbf A\mathbf S+\mathbf j\) through that cell with adaptive RKF45 substeps; and
6. accumulates \(\tau=\int n_d C_{\rm ext}\,ds\), then writes the propagated Stokes maps.

The official manual gives the same general vector transfer equation and states that the implementation uses a Runge-Kutta-Fehlberg solver ([manual, Eq. 4.6 and solver description](https://www1.astrophysik.uni-kiel.de/~polaris/content/manual.pdf)). The corresponding implementation is in [`CRadiativeTransfer::rayThroughCellDust`](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/RadiativeTransfer.cpp#L2784-L2959).

In the optically thin, thermal-emission-only limit this reduces to a fast weighted vector sum. For a fitting code, the minimum useful replacement for pure density weighting is

\[
I_\nu \simeq \sum_i \rho_{d,i}\,\kappa_{I,\nu,i}\,B_\nu(T_{d,i})\,\Delta s_i,
\]

\[
Q_\nu+iU_\nu \simeq
-p_0\sum_i \rho_{d,i}\,\kappa_{I,\nu,i}\,B_\nu(T_{d,i})
f_{{\rm align},i}\sin^2\gamma_i\,e^{2i\psi_{B,i}}\,\Delta s_i.
\]

Here \(\gamma\) is the angle between the field and the line of sight, \(\psi_B\) is the projected magnetic-field angle, and the minus sign is the 90-degree rotation from projected field to thermal-emission electric-vector position angle. Equivalently, replace \(-e^{2i\psi_B}\) with \(e^{2i\chi_E}\), where \(\chi_E=\psi_B+\pi/2\). A constant \(p_0\) and a spatially constant opacity scale do not affect the angle; the cell-to-cell weights do.

## 1. Exact code path

| Stage | Class and function | Role |
|---|---|---|
| Task dispatch | `CPipeline::Run` in `Pipeline.cpp` | Routes `CMD_DUST_EMISSION` to `calcPolarizationMapsViaRayTracing` ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/Pipeline.cpp#L129-L166)). |
| Pipeline setup | `CPipeline::calcPolarizationMapsViaRayTracing` | Loads the grid and dust mixture, creates ray sources, initializes `CRadiativeTransfer`, optionally calculates stochastic heating or a radiation field, then calls `calcPolMapsViaRaytracing` ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/Pipeline.cpp#L379-L449)). |
| Detector/ray initialization | `CRadiativeTransfer::initiateDustRaytrace` | Constructs `CRaytracingCartesian`, `CRaytracingHealPix`, `CRaytracingPolar`, or `CRaytracingSlice`, configures wavelengths, and initializes RKF coefficients ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/RadiativeTransfer.cpp#L22-L128)). |
| Pixel loop | `CRadiativeTransfer::calcPolMapsViaRaytracing` | Parallel loop over detector pixels; calls `getDustPixelIntensity`; post-processes and writes dust results ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/RadiativeTransfer.cpp#L2543-L2675)). |
| Ray creation/subpixeling | `getDustPixelIntensity` | Creates a multi-wavelength `photon_package`, prepares the ray, recursively subpixels where rays cross different cell sequences, and sends results to the detector ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/RadiativeTransfer.cpp#L2677-L2722)). |
| LOS traversal | `getDustIntensity` | Initializes every wavelength with the background Stokes vector and calls `grid->next` / `rayThroughCellDust` for successive cells; afterward converts units and applies foreground extinction ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/RadiativeTransfer.cpp#L2724-L2782)). |
| Cell transfer | `rayThroughCellDust` | Gets density and path length, builds emissivity and extinction, integrates the Stokes ODE with adaptive RKF45, and accumulates optical depth and column density ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/RadiativeTransfer.cpp#L2784-L2959)). |
| Mixture extinction | `CDustMixture::calcEmissivityExt` | Sums number-density-weighted cross sections over dust mixtures and rotates the extinction matrix into the detector basis ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/DustMixture.cpp#L1380-L1435)). |
| Mixture emission | `CDustMixture::calcEmissivityEmi` | Sums emissivity over dust mixtures and, when configured, interfaces with the stored radiation field for a scattering contribution ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/DustMixture.cpp#L1437-L1480)). |
| Grain physics | `CDustComponent::calcCrossSections`, `calcPACrossSections`, `calcNONPACrossSections` | Calculates angle- and alignment-dependent \(C_{\rm ext}\), \(C_{\rm pol}\), \(C_{\rm abs}\), \(C_{\rm pabs}\), \(C_{\rm sca}\), and \(C_{\rm circ}\) for each grain size ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/DustComponent.cpp#L3769-L3990)). |
| Grain emissivity | `CDustComponent::calcEmissivityEmi` | Evaluates Planck emission, adds \(I,Q,U\) for each grain size/temperature, integrates over size, and multiplies by dust number density ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/DustComponent.cpp#L4912-L5079)). |
| Grain-averaged extinction | `CDustComponent::calcExtCrossSections` | Integrates \(C_{\rm ext},C_{\rm pol},C_{\rm circ}\) over the local grain-size distribution ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/DustComponent.cpp#L5082-L5142)). |
| Viewing angles | `CGridBasic::getThetaMag`, `getPhiMag` | Computes field-to-ray inclination and projected angle in the detector basis; `getPhiMag` subtracts \(\pi/2\) ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GridBasic.cpp#L4729-L4738)). |
| Planck function | `CMathFunctions::planck` | Implements \(B_\lambda=2hc^2/[\lambda^5(\exp(hc/\lambda kT)-1)]\) ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/MathFunctions.cpp#L869-L878)). |

`CRaytracingBasic::preparePhoton` places a planar ray at \(-L\mathbf e_z\) and sets its propagation basis to \((\mathbf e_x,\mathbf e_y,\mathbf e_z)\), so the initialized background is propagated from the far side toward the observer ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/RaytracingBasic.cpp#L76-L83)).

## 2. Per-cell physics and equations

Let the Stokes vector in the detector basis be

\[
\mathbf S_\lambda=(I_\lambda,Q_\lambda,U_\lambda,V_\lambda)^T.
\]

For one locally homogeneous cell, the code evaluates

\[
\frac{d\mathbf S_\lambda}{ds}=\mathbf A_\lambda\mathbf S_\lambda+\mathbf j_\lambda.
\]

This is the code-sign equivalent of the manual's \(d\mathbf S/ds=-\mathbf K\mathbf S+\mathbf j\). For one dust component with number density \(n_d\), define \(c=\cos2\phi\), \(s=\sin2\phi\). The matrix produced by `calcEmissivityExt` is

\[
\mathbf A=-n_d
\begin{pmatrix}
C_{\rm ext}&C_{\rm pol}c&C_{\rm pol}s&0\\
C_{\rm pol}c&C_{\rm ext}&0&C_{\rm circ}s\\
C_{\rm pol}s&0&C_{\rm ext}&-C_{\rm circ}c\\
0&-C_{\rm circ}s&C_{\rm circ}c&C_{\rm ext}
\end{pmatrix},
\]

with sums over components in a mixture. Thus extinction attenuates all Stokes components; dichroic extinction couples \(I\leftrightarrow Q,U\); and the circular term couples linear and circular polarization. The manual gives the same general extinction/conversion topology ([manual, Eq. 4.6](https://www1.astrophysik.uni-kiel.de/~polaris/content/manual.pdf)).

### Thermal source vector

For dust material/mixture \(m\) and normalized local grain-size weight \(f_m(a)\), the equilibrium-temperature contribution is

\[
j_{I,\lambda}=\sum_m n_{d,m}\int f_m(a)\,C_{{\rm abs},m}(a,\lambda,\gamma,R)\,
B_\lambda[T_{d,m}(a)]\,da,
\]

\[
j_{Q,\lambda}=\sum_m n_{d,m}\int f_m(a)\,C_{{\rm pabs},m}(a,\lambda,\gamma,R)\,
B_\lambda[T_{d,m}(a)]\cos2\phi\,da,
\]

\[
j_{U,\lambda}=\sum_m n_{d,m}\int f_m(a)\,C_{{\rm pabs},m}(a,\lambda,\gamma,R)\,
B_\lambda[T_{d,m}(a)]\sin2\phi\,da,
\qquad j_{V,\lambda}=0.
\]

The implementation is explicit at `DustComponent.cpp` lines 4956-5024 and multiplies the size-integrated result by the component's dust number density at lines 5068-5077. If a full grain-temperature field exists, \(T_d(a)\) is used separately for each size. Otherwise one effective cell/component temperature supplies one Planck value. For stochastically heated small grains, POLARIS replaces the single Planck factor by a probability-weighted sum over calorimetric temperatures. The manual documents these two temperature paths ([manual, dust temperatures and stochastic heating](https://www1.astrophysik.uni-kiel.de/~polaris/content/manual.pdf)).

Internally this stage is in wavelength units because POLARIS evaluates \(B_\lambda\). After ray propagation, `getDustIntensity` multiplies by \(\lambda/\nu=\lambda^2/c\), converting the spectral quantity to frequency units before the Jy scaling (`RadiativeTransfer.cpp` lines 2767-2779).

### Alignment, inclination, and cross sections

The field enters only through its orientation and through whichever alignment theory is active; this report does not inspect or assume any field-generation equation.

POLARIS defines \(\gamma\) as the angle between ray direction and \(\mathbf B\), and \(\phi\) as the projected field angle in the detector basis shifted by \(-\pi/2\). Consequently the computed \(Q,U\) describe the thermal-emission electric-vector orientation, normally perpendicular to projected \(\mathbf B\).

For perfect alignment the code uses, for each grain size,

\[
C_{\rm abs}=\frac{C_{{\rm abs},1}+C_{{\rm abs},2}}{2}
+\frac{C_{{\rm abs},1}-C_{{\rm abs},2}}{2}\cos^2\gamma,
\]

\[
C_{\rm pabs}=\frac{C_{{\rm abs},1}-C_{{\rm abs},2}}{2}\sin^2\gamma,
\]

and analogous formulas for extinction/scattering. The efficiency factors are converted to physical cross sections with \(\pi a^2\). For non-perfect alignment, the polarized terms are reduced approximately as

\[
C_{\rm pabs}=\frac12 R\left(C_{{\rm abs},\parallel}-C_{{\rm abs},\perp}\right)\sin^2\gamma,
\]

where \(R\) is the effective Rayleigh reduction/alignment factor. Depending on configuration, the implementation derives \(R\) from perfect, random, fixed non-perfect, RAT, GOLD, IDG, and internal-alignment branches. The manual confirms that cross sections depend on wavelength, grain radius, viewing angle, and the selected Rayleigh reduction/alignment physics, and are then averaged over size and material ([manual, Eqs. 4.58-4.67](https://www1.astrophysik.uni-kiel.de/~polaris/content/manual.pdf)).

### Density, opacity, path length, and optical depth

The low-level calculation uses dust **number density times cross section**. If a grid supplies mass density, `CDustComponent::getNumberDensity` converts it using the average grain mass and, when starting from gas density, the dust mass fraction ([source](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/DustComponent.cpp#L6691-L6753)). The equivalent mass-opacity notation is \(n_d C=\rho_d\kappa\).

The actual distance \(\Delta s_i\) traveled inside each intersected cell is `pp->getTmpPathLength()`. It multiplies both the ODE integration and the diagnostic optical depth. For every accepted RKF substep,

\[
\Delta\tau_i=n_{d,i}\,C_{{\rm ext},i}\,\Delta s_i=-A_{00,i}\Delta s_i.
\]

Therefore unequal cell sizes or oblique crossings must not be treated as equal-weight samples.

### How one cell affects the observed map

For constant \(\mathbf A_i\) and \(\mathbf j_i\) in cell \(i\), the exact formal update is

\[
\mathbf S_{i,\rm out}=e^{\mathbf A_i\Delta s_i}\mathbf S_{i,\rm in}
+\int_0^{\Delta s_i}e^{\mathbf A_i(\Delta s_i-s')}\mathbf j_i\,ds'.
\]

POLARIS obtains this numerically with adaptive RKF45 rather than explicitly exponentiating the matrix. Along a far-to-near sequence of cells, emission from a rear cell is transformed by every foreground transfer matrix. Accordingly, a cell does not have an observer-independent additive \(I,Q,U\) contribution once optical depth is important.

## 3. Optically thin reduction

If all relevant scalar and polarized optical depths are small,

\[
\|\mathbf A_i\Delta s_i\|\ll1,
\]

then

\[
\mathbf S_{i,\rm out}\simeq\mathbf S_{i,\rm in}+
(\mathbf A_i\mathbf S_{i,\rm in}+\mathbf j_i)\Delta s_i.
\]

For negligible background and extinction, the \(\mathbf A\mathbf S\) term is second order in the internally generated radiation and can be dropped. Hence

\[
I_\nu\simeq\int \rho_d\kappa_{I,\nu}B_\nu(T_d)\,ds,
\]

\[
Q_\nu\simeq\int \rho_d\kappa_{P,\nu}B_\nu(T_d)
f_{\rm align}\sin^2\gamma\cos2\chi_E\,ds,
\]

\[
U_\nu\simeq\int \rho_d\kappa_{P,\nu}B_\nu(T_d)
f_{\rm align}\sin^2\gamma\sin2\chi_E\,ds.
\]

This is still a sum of local emissivities, but it is an **emissivity-weighted** vector sum, not merely a density-weighted one.

### Essential in this limit

- dust column element \(\rho_d\Delta s\) or \(n_d\Delta s\);
- \(B_\nu(T_d)\), unless the Rayleigh-Jeans approximation is demonstrably accurate and temperature variations are negligible;
- the polarized-to-total absorption opacity ratio or an effective \(p_0\);
- the projected electric-vector angle, with an explicit convention;
- \(\sin^2\gamma\), because a field along the line of sight produces little linear thermal polarization;
- a spatial alignment efficiency if POLARIS uses nonuniform alignment and different field orientations coexist along the LOS.

### Usually neglectable for an optically thin submillimeter fitting model

- cell-by-cell extinction and dichroic conversion, after verifying \(\tau_\nu\ll1\);
- circular polarization and birefringent \(Q/U/V\) conversion;
- scattering when its polarized emissivity is negligible at the fitted wavelength;
- stochastic heating for large equilibrium grains dominating long-wavelength thermal emission;
- the absolute common normalization of \(\kappa_\nu\), dust-to-gas ratio, and \(p_0\) if fitting only angles. Spatial variations in these quantities cannot be discarded so freely.

## 4. Comparison with a pure density-weighted model

A common simplified model is

\[
Q_\rho\propto\sum_i\rho_i\cos2\chi_i,\qquad
U_\rho\propto\sum_i\rho_i\sin2\chi_i.
\]

This agrees in angle with optically thin POLARIS only under restrictive conditions: equal or correctly included \(\Delta s_i\); uniform \(T_d\); spatially constant opacity and alignment; either constant \(\gamma\) or an already included \(\sin^2\gamma\); negligible scattering; and negligible extinction. It can still work when the field angle is nearly constant along every LOS, because any positive weighting gives the same angle. It fails most strongly where multiple differently oriented structures overlap and the omitted physics changes which structure dominates the complex sum \(Q+iU\).

Temperature, opacity, alignment, and inclination do not rotate a single cell's local polarization away from its cross-section-defined orientation. They change the final map angle indirectly by reweighting cells with different \(\chi_i\). Optical propagation and scattering can additionally create or transform polarization during transport.

## 5. Missing effects ranked by likelihood of changing angle

The ordering below assumes thermal submillimeter emission; the ordering can change with wavelength and optical depth.

1. **Wrong LOS emissivity weights: \(B_\nu(T_d)\Delta s\).** Warm material can outweigh much more cold material, particularly away from the strict Rayleigh-Jeans regime. If warm and cold structures have different projected field angles, the resulting angle changes directly.
2. **Spatially varying alignment efficiency plus \(\sin^2\gamma\).** POLARIS may suppress grains/cells that do not align and geometrically suppress fields near the LOS. This can remove one orientation from a cancellation-prone vector sum.
3. **Optical depth and dichroic extinction.** At \(\tau\gtrsim0.1\) it begins to change depth weighting; near or above unity it can hide the rear side, mix \(I\) into \(Q,U\), and in some regimes produce large rotations or 90-degree flips.
4. **Polarized dust scattering.** Usually unimportant at long wavelength for small grains, but potentially dominant for large grains, shorter wavelengths, disks, and anisotropic radiation fields; its angle need not trace \(\mathbf B\).
5. **Spatially/wavelength-varying grain composition, size distribution, and grain-size temperature.** These alter \(\kappa_P/\kappa_I\) and the LOS weights, so multi-component sightlines can rotate with wavelength.
6. **Stochastic heating.** Mainly affects small grains and shorter wavelengths; angle changes occur only when those grains weight a different field component.
7. **Circular-polarization/birefringent conversion.** Included in the full matrix but usually a small correction to thermal-dust linear-polarization angles in the intended optically thin regime.

For comparison with a convolved POLARIS or observed map, **beam convolution and consistent Stokes conventions** deserve a separate practical warning. Convolve \(I,Q,U\), then calculate the angle; never convolve an angle map directly. A sign or axis mismatch in \(Q/U\) can mimic a physical rotation.

## 6. Minimum recommended upgrade for fast MCMC

Use an optically thin complex-polarization accumulator:

\[
w_i=\rho_{d,i}\,\Delta s_i\,\kappa_{I,\nu,i}\,B_\nu(T_{d,i}),
\]

\[
I_\nu=\sum_i w_i,
\qquad
Q_\nu+iU_\nu=-p_0\sum_i w_i f_{{\rm align},i}\sin^2\gamma_i e^{2i\psi_{B,i}}.
\]

Then calculate

\[
\chi_E=\tfrac12\operatorname{atan2}(U,Q),
\qquad
\psi_{B,\rm inferred}=\chi_E+\pi/2\pmod\pi.
\]

Recommended implementation order:

1. include the true cell path length;
2. replace \(\rho\) by \(\rho B_\nu(T_d)\) in the LOS weight;
3. include \(\sin^2\gamma\) in polarized emission;
4. use one constant \(p_0\) initially;
5. if the reference POLARIS calculation used RAT or another spatially varying alignment model, add a frozen/precomputed \(f_{\rm align}(\mathbf x)\) or a one-parameter proxy rather than recalculating alignment inside every MCMC step;
6. compute a cheap \(\tau_\nu=\sum_i\rho_{d,i}\kappa_{{\rm ext},\nu,i}\Delta s_i\) diagnostic. Retain the thin model where \(\tau\) is safely small; flag or mask high-\(\tau\) rays instead of paying for full Stokes transfer during fitting.

If \(T_d\), density, opacity, and alignment masks do not vary with the magnetic-geometry parameters, precompute \(w_i f_{{\rm align},i}\). Each MCMC evaluation then only updates \(\psi_B\), \(\gamma\), and the complex LOS reduction. That retains the principal POLARIS angle-changing weights while remaining close to the cost of the present density-only calculation.

## Limitations

- This is a trace of the public `master-basic` revision named above, not a private or modified POLARIS branch.
- No claim is made about, or comparison attempted with, the user's custom magnetic-field equations.
- The optional scattering-to-ray-tracing path is separate from the aligned-grain thermal source derived here; whether it matters must be assessed at the actual wavelength and grain model.
- A numerical threshold such as \(\tau<0.1\) is a screening rule, not a universal accuracy guarantee. Cancellation in \(Q+iU\) can make even small differential effects important where polarized intensity approaches zero.

## Primary sources

- [POLARIS public GitHub repository](https://github.com/polaris-MCRT/POLARIS)
- [Pinned repository revision](https://github.com/polaris-MCRT/POLARIS/commit/03280f5a555952bd5c6c3dcd7c881454ed637c24)
- [Official POLARIS manual](https://www1.astrophysik.uni-kiel.de/~polaris/content/manual.pdf)
- [Reissl, Wolf & Brauer (2016), A&A 593, A87](https://doi.org/10.1051/0004-6361/201424930)
