# One-dimensional Riemann problem (quasi-neutral two-fluid model)  

This example is the port of the legacy Hybrid3D `fluid/riemann1d` problem: the Brio–Wu shock tube along $x$ on the unit interval.  
The left and right states, each in pressure balance, are separated at $x = 0.5$.  
The normal magnetic field `bn` is uniform, and the transverse field `bt` reverses across the discontinuity.  
The ion inertial length `lp` is much smaller than the grid spacing, so the solution approaches that of ideal MHD.  

Both ions and electrons are fluids (`Ns = 0`), so the application uses the RK3 integrator.  
The electrons are cold (zero entropy), and the ions carry the whole pressure.  
The density is split between the species by mass, with ion mass 1 and electron mass `1 / mie`.  

The $x$ boundaries are mirror (symmetric) boundaries: the ghost cells reflect the interior cells without sign changes, and the normal magnetic field reflects about the boundary face.  
The example sets them up by making the chunk map non-periodic along $x$ and overriding `HybridChunk::set_boundary_halo()` with `HybridChunk::set_mirror_boundary()`.  

## Running  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 0.5001
```

The run takes 3200 steps to $t = 0.5$.  
The field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 64 steps ($\Delta t_{out} = 0.01$).  
`config_test.toml` is a coarse version used by the CTest suite.  

## Quicklook  

```sh
python quicklook.py -t 0.1 data/profile.msgpack
```

For the output nearest to the given time (default $t = 0.1$, the time shown by Brio & Wu), the script writes two figures, with the initial condition as grey dashed lines:  

- `riemann1d-mhd-<step>.png`: ion density, ion pressure, ion velocities $v_x$ and $v_y$, and $B_y$;  
- `riemann1d-velocity-<step>.png`: electron and ion velocities $v_x$, $v_y$ and $v_z$.  

`-p` changes the file name prefix.  
The data are read with `picnix.hybrid.Run`.  

## Parameters  

The `[parameter]` table takes the common Hybrid keys (`Nx`, `Ny`, `Nz`, `Cx`, `Cy`, `Cz`, `Ns`, `cc`, `gamma`, `delt`, `mie`), the RK3 keys described in `hybrid/example/circular/README.md` (`integrator`, `cfl_max`, `ohm_max_iterations`, `ohm_tolerance`, `ohm_log`), and the following:  

| Key | Default | Description |
|---|---|---|
| `lp` | `1.0` | Ion inertial length. It scales the charge-to-mass ratios, $`q/m \propto c / l_p`$. |
| `bn` | | Normal magnetic field $B_x$. |
| `n_l`, `n_r` | | Number density of the left and right states. |
| `un_l`, `un_r` | | Normal velocity $u_x$. |
| `ut_l`, `ut_r` | | Transverse velocity $u_y$. |
| `p_l`, `p_r` | | Ion pressure. |
| `bt_l`, `bt_r` | | Transverse magnetic field $B_y$. |

The grid must be one-dimensional (`Ny = Nz = 1`).  
The domain is the unit length, so the grid spacing is `delh = 1 / Nx`; it is derived, and the configuration must not set it.  

The time step is fixed.  
The legacy code chose it adaptively from `cfl`, in powers of two below the output interval; with its original settings it used twice the port's value for the first steps and then the port's value.  

## Comparison with the legacy code  

`scripts/integration/hybrid/fluid_compare.py` compares the output with a legacy `riemann1d.h5`; see `scripts/integration/hybrid/README.md` for the patch the legacy driver needs and for the legacy settings that fix its time step.  
With the same time step, the port reproduces the legacy run to below $10^{-8}$ relative up to $t = 0.5$.  
