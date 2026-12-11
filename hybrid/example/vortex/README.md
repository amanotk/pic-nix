# Orszag–Tang vortex (quasi-neutral two-fluid model)  

This example is the port of the legacy Hybrid3D `fluid/vortex` problem: the Orszag–Tang vortex on the doubly periodic unit square in the $x$–$y$ plane.  
The initial state has uniform density $\rho = \gamma^2$ and pressure $p = \gamma$, shared equally by ions and electrons, and  

```math
\boldsymbol{v} = (-\sin 2 \pi y, \sin 2 \pi x, 0), \qquad
\boldsymbol{B} = (-\sin 2 \pi y, \sin 4 \pi x, 0), \qquad
\boldsymbol{E} = -\boldsymbol{v} \times \boldsymbol{B} / c .
```

The vortex steepens into interacting shocks by $t \approx 0.5$.  
With the ion inertial length $l_p = 0.05$ the Hall term modifies the small scales, unlike the ideal MHD version of the problem.  

Both ions and electrons are fluids (`Ns = 0`), so the application uses the RK3 integrator.  
The density is split between the species by mass, with ion mass 1 and electron mass `1 / mie`.  
The electrons are adiabatic, with the constant entropy $`p_e / \rho_e^{\gamma}`$ of the initial state.  

## Running  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 1.0001
```

The run takes 3200 steps to $t = 1$.  
The field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 64 steps ($\Delta t_{out} = 0.02$).  
`config_test.toml` is a coarse version used by the CTest suite.  

## Quicklook  

```sh
python quicklook.py -t 0.5 data/profile.msgpack
```

For the output nearest to the given time (default $t = 0.5$), the script writes `vortex-snapshot-<step>.png` with three maps in the $x$–$y$ plane:  

- the mass density $`\rho = \rho_i + \rho_e`$;  
- the total temperature $`T = (p_i + p_e) / n`$, with the number density $`n = \rho_i / m_i`$ and $`m_i = 1`$;  
- $`B_z`$, with the in-plane magnetic field lines (contours of the vector potential $`A_z`$, computed for the periodic domain by `picnix.field.get_vector_potential2d`) as black lines.  

`-p` changes the file name prefix.  
The data are read with `picnix.hybrid.Run`.  

## Parameters  

The `[parameter]` table takes the common Hybrid keys (`Nx`, `Ny`, `Nz`, `Cx`, `Cy`, `Cz`, `Ns`, `cc`, `gamma`, `delt`, `mie`, `lp`) and the RK3 keys described in `hybrid/example/circular/README.md` (`integrator`, `cfl_max`, `ohm_max_iterations`, `ohm_tolerance`, `ohm_log`).  
The grid must lie in the $x$–$y$ plane (`Nz = 1`), and one period of the vortex spans the domain in each direction.  
The domain is the unit length along its longest direction, so the grid spacing is `delh = 1 / max(Nx, Ny)`; it is derived, and the configuration must not set it.  
Use `Nx = Ny` for the standard unit square.  

The port's `lp` is the ion inertial length at unit density, while the legacy `lp` refers to the density $\gamma^2$ of the initial state.  
`config.toml` therefore sets `lp` to $0.05 \, \gamma$, which gives the legacy ion inertial length $0.05$.  

The time step is fixed.  
The legacy code chose it adaptively from `cfl = 0.5`, halving the output interval until the Courant condition held; `config.toml` sets the smallest step it reached, $3.125 \times 10^{-4}$, which it used from $t \approx 0.24$ on (twice and four times that value before).  
`config.toml` also sets the legacy Ohm solver settings (50 iterations, tolerance `1e-3`).  

## Comparison with the legacy code  

`scripts/integration/hybrid/fluid_compare.py` compares the output with a legacy `vortex.h5`; see `scripts/integration/hybrid/README.md` for the patch the legacy driver needs.  
The port drops the Laplacian term of the SSOR2 Ohm solver along $z$, which has no extent, while the legacy code keeps it.  
This changes the convergence rate of the solver but not its solution, so the two codes agree to the solver tolerance: about $10^{-3}$ with the settings of `config.toml`.  
With a tight Ohm tolerance in both codes (`ohm_tolerance = 1e-10`), the port reproduces the legacy run to $2 \times 10^{-9}$ relative up to $t = 1$.  
