# Orszag–Tang vortex problem

The example solves the Orszag–Tang vortex problem (Orszag & Tang 1979) with the quasi-neutral two-fluid model (Amano 2015).

The simulation box is the unit square in the $x$–$y$ plane, with periodic boundaries.  
The initial state has the uniform density $\rho = \gamma^2$ and pressure $p = \gamma$, and  

```math
\boldsymbol{v} = (-\sin 2 \pi y, \sin 2 \pi x, 0), \qquad
\boldsymbol{B} = (-\sin 2 \pi y, \sin 4 \pi x, 0),
```

with $\gamma = 5/3$ and the magnetic field in rationalized units.  

## Running  

The example is built in `<build>/example/qntf/vortex`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 0.5001
```

## Quicklook  

```sh
python quicklook.py -t 0.5 data/profile.msgpack
```

The script needs the `picnix` package (`python/`) installed.  

## Parameters  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny` | required | Number of cells along $x$ and $y$. Use `Nx = Ny` for the standard unit square domain. |
| `Cx`, `Cy` | required | Number of chunks along $x$ and $y$; `Nx` and `Ny` must be multiples of them. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index; it also sets the initial density $\gamma^2$ and pressure $\gamma$. |
| `delt` | required | Time step. |
| `mie` | required | Ion-to-electron mass ratio. |
| `di` | `1.0` | Ion inertial length at unit ion mass density. It scales the charge-to-mass ratios, $`q/m \propto c / d_i`$. |

The ion inertial length at the ion mass density $`\rho_i`$ is $`d_i / \sqrt{\rho_i}`$.  
`config.toml` sets `di` $= 0.05 \, \gamma$; with $`\rho_i = \gamma^2 / (1 + 1 / m_{ie})`$, the initial ion inertial length is $`0.05 \sqrt{1 + 1 / m_{ie}} \approx 0.05`$.  

## Reference  

S. A. Orszag and C.-M. Tang, Small-scale structure of two-dimensional magnetohydrodynamic turbulence, J. Fluid Mech. 90, 129 (1979).  
T. Amano, Divergence-free approximate Riemann solver for the quasi-neutral two-fluid plasma model, J. Comput. Phys. 299, 863 (2015).  
