# Riemann problem

The example solves a one-dimensional Riemann problem with the quasi-neutral two-fluid model with a cold electron fluid.  
The default setup is the Brio–Wu shock tube (Brio & Wu 1988), which is a standard test of ideal MHD codes.  
Two uniform states at rest are separated at $x = 0.5$:  

| | $\rho$ | $p$ | $`B_x`$ | $`B_y`$ |
|---|---|---|---|---|
| left, $x < 0.5$ | 1 | 1 | 0.75 | 1 |
| right, $x > 0.5$ | 0.125 | 0.1 | 0.75 | −1 |

The adiabatic index is $\gamma = 2$, and the magnetic field is in rationalized units, so the magnetic pressure is $B^2 / 2$.  
The ion inertial length (`di` $= 10^{-4}$ at unit density) is much smaller than the grid spacing, so the solution approaches that of ideal MHD.  

## Running  

The example is built in `<build>/example/qntf/riemann1d`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 0.10005
```

## Quicklook  

```sh
python quicklook.py -t 0.1 data/profile.msgpack
```

The script needs the `picnix` package (`python/`) installed.  

## Parameters  

| Key | Default | Description |
|---|---|---|
| `Nx` | required | Number of cells along $x$. |
| `Cx` | required | Number of chunks along $x$; `Nx` must be a multiple of it. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index. |
| `delt` | required | Time step. |
| `mie` | required | Ion-to-electron mass ratio. |
| `di` | `1.0` | Ion inertial length at unit ion mass density. It scales the charge-to-mass ratios, $`q/m \propto c / d_i`$. |
| `bx` | required | Normal magnetic field $`B_x`$. |
| `n_l`, `n_r` | required | Mass density $\rho$ of the left and right states. |
| `ux_l`, `ux_r` | required | Normal velocity $`v_x`$. |
| `uy_l`, `uy_r` | required | Transverse velocity $`v_y`$. |
| `uz_l`, `uz_r` | `0.0` | Transverse velocity $`v_z`$. |
| `p_l`, `p_r` | required | Pressure (carried by the ions). |
| `by_l`, `by_r` | required | Transverse magnetic field $`B_y`$. |
| `bz_l`, `bz_r` | `0.0` | Transverse magnetic field $`B_z`$. |
| `width` | `0.0` | Half-width $w$ of the transition between the two states, in units of the domain length. The states are joined by $`\tanh \left[ (x - 0.5) / w \right]`$ in every variable above; zero gives a discontinuity. |

## Reference  

M. Brio and C. C. Wu, An upwind differencing scheme for the equations of ideal magnetohydrodynamics, J. Comput. Phys. 75, 400 (1988).  
