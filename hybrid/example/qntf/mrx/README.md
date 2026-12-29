# Magnetic reconnection

The example follows magnetic reconnection in a current sheet with the quasi-neutral two-fluid model (Amano 2015).

The simulation box is in the $x$–$y$ plane, periodic in $x$, with conducting walls at the two $y$ boundaries.  
With the coordinates measured from the center of the box, the initial state is  

```math
B_x = B_0 \tanh(y / l_{cs}), \qquad
n / n_0 = \mathrm{sech}^2(y / l_{cs}) + n_{bg},
```

with $`B_0 = n_0 = 1`$, plus the perturbation $`A_z = d_a \cos(2 \pi x / L_x) \cos(\pi y / L_y)`$, which starts an X-line at the center of the box.  
The ions carry all of the pressure, $`p_i = n B_0^2 / 2`$, and the electrons are cold, $`p_e = 0`$.  
The ion and electron fluids drift along $z$ in opposite directions, with the ratio $`t_{ie}`$ of the speeds.  

The drift speed does not scale with $`1 / l_{cs}`$, so the initial sheet is not an exact equilibrium, and it adjusts at the beginning of the run.  
There is no resistivity by default: the electron inertia and the numerical dissipation break the field lines.  

## Running  

The example is built in `<build>/example/qntf/mrx`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 8 ./main.out -c config.toml -t 40.001
```

Reconnection becomes fast at $t \approx 20$, and the reconnected flux saturates at $t \approx 33$.  

## Quicklook  

```sh
python quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) installed.  
It writes the reconnected flux and the reconnection rate to `mrx-flux.png`, and the density, the current density and $`B_z`$ with the field lines to `mrx-snapshot.png`.  
`-i` selects the field output of the snapshot (the last one by default).  

## Parameters  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny` | required | Number of cells along $x$ and $y$. |
| `Cx`, `Cy` | required | Number of chunks along $x$ and $y$; `Nx` and `Ny` must be multiples of them. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index. |
| `delt` | required | Time step. It must also satisfy the Courant condition (`cfl_max`) of the fast outflow late in the run. |
| `mie` | required | Ion-to-electron mass ratio. |
| `tie` | required | Ratio $`t_{ie}`$ of the ion to the electron drift speed. |
| `nbg` | required | Background density $`n_{bg}`$. |
| `lcs` | required | Half thickness $`l_{cs}`$ of the current sheet. |
| `da` | required | Amplitude $`d_a`$ of the perturbation of the vector potential. |

Lengths are in units of the ion inertial length at the density $`n_0`$, times in units of the inverse ion cyclotron frequency in $`B_0`$.  

## Reference  

T. Amano, Divergence-free approximate Riemann solver for the quasi-neutral two-fluid plasma model, J. Comput. Phys. 299, 863 (2015).  
