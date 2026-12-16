# Riemann problem

The example solves a one-dimensional Riemann problem with the quasi-neutral two-fluid model with a cold electron fluid.  
The default setup is the Brio–Wu shock tube (Brio & Wu 1988), which is a standard test of ideal MHD codes.  
Two uniform states at rest are separated at $x = 0.5$:  

| | $\rho$ | $p$ | $`B_x`$ | $`B_y`$ |
|---|---|---|---|---|
| left, $x < 0.5$ | 1 | 1 | 0.75 | 1 |
| right, $x > 0.5$ | 0.125 | 0.1 | 0.75 | −1 |

The adiabatic index is $\gamma = 2$, and the magnetic field is in rationalized units, so the magnetic pressure is $B^2 / 2$.  
The ion inertial length (`lp` $= 10^{-4}$ at unit density) is much smaller than the grid spacing, so the solution approaches that of ideal MHD.  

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
| `lp` | `1.0` | Ion inertial length at unit ion mass density. It scales the charge-to-mass ratios, $`q/m \propto c / l_p`$. |
| `bn` | required | Normal magnetic field $`B_x`$. |
| `n_l`, `n_r` | required | Mass density $\rho$ of the left and right states. |
| `un_l`, `un_r` | required | Normal velocity $`v_x`$. |
| `ut_l`, `ut_r` | required | Transverse velocity $`v_y`$. |
| `p_l`, `p_r` | required | Pressure (carried by the ions). |
| `bt_l`, `bt_r` | required | Transverse magnetic field $`B_y`$. |

## Reference  

M. Brio and C. C. Wu, An upwind differencing scheme for the equations of ideal magnetohydrodynamics, J. Comput. Phys. 75, 400 (1988).  
