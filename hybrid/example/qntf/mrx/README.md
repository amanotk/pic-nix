# Magnetic reconnection

The example solves magnetic reconnection in a Harris current sheet with the quasi-neutral two-fluid model (Amano 2015).  
The simulation box is in the $x$–$y$ plane, periodic in $x$, with walls at the two $y$ boundaries.  
With the coordinates measured from the center of the box, the initial state is  

```math
B_x = B_0 \tanh(y / l_{cs}), \qquad
n / n_0 = \mathrm{sech}^2(y / l_{cs}) + n_{bg}, \qquad
p_s = n T_s,
```

with $`B_0 = n_0 = 1`$ and the uniform temperatures $`T_i + T_e = B_0^2 / 2`$, $`T_i / T_e = \tau`$.  
The plasma of the sheet drifts along $z$ with the diamagnetic velocities  

```math
v_i = -\frac{\tau}{1 + \tau} \frac{d_i}{l_{cs}}, \qquad
v_e = +\frac{1}{1 + \tau} \frac{d_i}{l_{cs}},
```

in units of the Alfvén speed, and the background $`n_{bg}`$ is at rest, so that the pressure of each fluid balances its magnetic force without an electric field.  

The run starts from the perturbation $`A_z = \delta A \cos(2 \pi x / L_x) \cos(\pi y / L_y)`$, which makes an X-line at the center of the box; the electrons carry its current.  

There is no resistivity by default: the electron inertia and the numerical dissipation break the field lines.  

## Running  

The example is built in `<build>/example/qntf/mrx`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 8 ./main.out -c config.toml -t 40.001
```

## Quicklook  

```sh
python quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) installed.  

## Parameters  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny` | required | Number of cells along $x$ and $y$. |
| `Cx`, `Cy` | required | Number of chunks along $x$ and $y$; `Nx` and `Ny` must be multiples of them. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index. |
| `delt` | required | Time step. |
| `mie` | required | Ion-to-electron mass ratio. |
| `tie` | required | Ion-to-electron temperature ratio $`\tau`$. |
| `di` | `1.0` | Ion inertial length $`d_i`$ at the density $`n_0`$. |
| `nbg` | required | Background density $`n_{bg}`$. |
| `lcs` | required | Half thickness $`l_{cs}`$ of the current sheet. |
| `da` | required | Amplitude $\delta A$ of the perturbation of the vector potential. |

With the default `di`, lengths are in units of the ion inertial length at the density $`n_0`$, times in units of the inverse ion cyclotron frequency in $`B_0`$.  

## Reference  

T. Amano, Divergence-free approximate Riemann solver for the quasi-neutral two-fluid plasma model, J. Comput. Phys. 299, 863 (2015).  
