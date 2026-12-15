# Mathematical Formulation of MONSOON-PINN Physics Modules

All physics residuals are nondimensionalized by configurable characteristic scales (`configs/physics.yaml`) so terms with different SI units remain numerically comparable.

## 1. Spherical Grid Geometry & Finite Differences

Given latitude $\phi$ and longitude $\lambda$ in degrees and Earth radius $R_e = 6.371 \times 10^6\,\text{m}$:

$$\Delta x = R_e \cos(\phi) \Delta \lambda, \qquad \Delta y = R_e \Delta \phi$$

Spatial derivatives $\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}$ use 2nd-order central finite differences on interior grid cells and 1st-order one-sided differences on domain boundaries (configurable via `geometry.boundary_mode`).

## 2. Physics Module A: Atmospheric Moisture Transport

Horizontal moisture fluxes:

$$F_x = \frac{1}{g} \int q u \, dp, \qquad F_y = \frac{1}{g} \int q v \, dp$$

- **Multi-level mode**: Uses trapezoidal pressure-level integration when multi-level $(q, u, v)$ and `pressure_levels_pa` are provided.
- **Single-level approximation**: When only single-level fields are available and `allow_single_level_approximation: true`, uses effective lower-tropospheric depth $\Delta p_{\text{eff}}$ and explicitly records `single_level_effective_depth` in diagnostics.

Moisture flux divergence and budget residual:

$$D_q = \frac{\partial F_x}{\partial x} + \frac{\partial F_y}{\partial y}, \qquad R_m = \frac{\partial W}{\partial t} + D_q - E + P$$

If `require_evaporation: true` or `require_column_water_vapor: true` and those fields are missing, the module marks `available=False` rather than silently claiming a complete budget.

## 3. Physics Module B: Atmospheric Mass Continuity

$$\nabla_h \cdot \mathbf{v}_h + \frac{\partial \omega}{\partial p} = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} + \frac{\partial \omega}{\partial p} = 0$$

If vertical pressure velocity $\omega$ or multi-level pressure coordinates are unavailable, `AtmosphericContinuityPhysics` reports `available=False` and **never manufactures $\omega$**.

## 4. Physics Module C: Kinematic Orographic Lifting

$$w_{\text{oro}} = u \frac{\partial h}{\partial x} + v \frac{\partial h}{\partial y}$$

- Windward cells: $w_{\text{oro}} > w_{\text{thresh}}$; Leeward cells: $w_{\text{oro}} < -w_{\text{thresh}}$.
- Upslope moisture transport: $M_{\text{oro}} = q \max(w_{\text{oro}}, 0)$.
- **Approximation & Assumption**: $w_{\text{oro}}$ is a kinematic boundary condition, not a complete dynamical cloud/precipitation model. The soft residual only lightly penalizes heavy predicted rainfall in strong downslope subsidence regions rather than equating $w_{\text{oro}}$ with rainfall.

## 5. Physics Module D: Thermodynamics

Saturation vapor pressure $e_s(T)$ (Bolton 1980, $T$ in Kelvin):

$$e_s(T) = 611.2 \exp\left(\frac{17.67 (T - 273.15)}{T - 29.65}\right)\,\text{Pa}$$

Saturation specific humidity:

$$q_s(T, P) = \frac{\varepsilon e_s(T)}{P - (1 - \varepsilon) e_s(T)}, \qquad \varepsilon = \frac{R_d}{R_v} \approx 0.622$$

Diagnostic relative humidity $RH_{\text{diag}} = q / q_s(T, P)$ is cross-checked against observed $RH$ and used as a soft dry-air guard ($RH_{\text{diag}} < 0.25$).

## 6. Physics Module E: Precipitation Constraints & Composite Objective

Rainfall predictions satisfy $P \ge 0$ via Softplus activation plus spatial/temporal smoothness diagnostics. No standalone rainfall conservation equation is imposed.

$$L_{\text{total}} = \lambda_d L_{\text{data}} + \lambda_m L_{\text{moisture}} + \lambda_c L_{\text{continuity}} + \lambda_o L_{\text{orographic}} + \lambda_t L_{\text{thermodynamic}} + \lambda_p L_{\text{precip}} + \lambda_r L_{\text{reg}}$$
