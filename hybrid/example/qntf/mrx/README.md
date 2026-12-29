# Magnetic reconnection

The example follows magnetic reconnection in a Harris current sheet (Harris 1962) with the quasi-neutral two-fluid model (Amano 2015).

The simulation box is in the $x$–$y$ plane, periodic in $x$, with walls at the two $y$ boundaries (see [Walls](#walls)).  
With the coordinates measured from the center of the box, the initial state is  

```math
B_x = B_0 \tanh(y / l_{cs}), \qquad
n / n_0 = \mathrm{sech}^2(y / l_{cs}) + n_{bg}, \qquad
p_s = n T_s,
```

with $`B_0 = n_0 = 1`$ and the uniform temperatures $`T_i + T_e = B_0^2 / 2`$, $`T_i / T_e = t_{ie}`$.  
The plasma of the sheet drifts along $z$ with the diamagnetic velocities  

```math
v_i = -\frac{t_{ie}}{1 + t_{ie}} \frac{d_i}{l_{cs}}, \qquad
v_e = +\frac{1}{1 + t_{ie}} \frac{d_i}{l_{cs}},
```

in units of the Alfvén speed, and the background $`n_{bg}`$ is at rest, so that the pressure of each fluid balances its magnetic force without an electric field.  
Without the perturbation, the sheet only spreads by the numerical diffusion, which decreases with the square of the cell size.  

The run starts from the perturbation $`A_z = d_a \cos(2 \pi x / L_x) \cos(\pi y / L_y)`$, which makes an X-line at the center of the box; the electrons carry its current.  

There is no resistivity by default: the electron inertia and the numerical dissipation break the field lines.  

## Walls  

The ghost cells behind a wall hold the state rotated by 180 degrees about the $x$ axis in the wall: the $x$ components of the velocities, $`\boldsymbol{E}`$ and $`\boldsymbol{B}`$ are mirrored, and their $y$ and $z$ components are mirrored and reversed.  
The two-fluid equations keep this symmetry, so the wall acts as a symmetry plane inside the plasma: neither the plasma, the current nor the magnetic flux crosses it.  

It is not a perfect conductor, for which $`E_x = 0`$ and $`B_z`$ is free at the wall.  
There, $`B_z`$ varying along the wall drives a current $`J_y`$ into it, which two fluids that stop at the wall cannot carry.  
With warm electrons, noise then grows next to the wall until the run stops.  
Here $`B_z = 0`$ at the wall, and $`E_x`$ is free to balance the electron pressure.  

## Running  

The example is built in `<build>/example/qntf/mrx`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 8 ./main.out -c config.toml -t 40.001
```

Reconnection becomes fast at $t \approx 22$, with a peak rate of about $`0.12 \, B_0 V_A`$ at $t \approx 25$ ($`V_A`$ of the background), and the reconnected flux saturates at $t \approx 36$.  

On a grid of 512 × 256 cells (cells of 0.05, half the time step and `ohm_solver = "cg"`), the flux rises about 3 time units earlier with nearly the same peak rate, 0.115.  
That run stops at $t \approx 30$, when the Courant number exceeds `cfl_max`: the ion pressure, the small remainder of the total energy, becomes negative in the thin plasma around the outflow.  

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
| `tie` | required | Ion-to-electron temperature ratio $`t_{ie}`$. |
| `di` | `1.0` | Ion inertial length $`d_i`$ at the density $`n_0`$. |
| `nbg` | required | Background density $`n_{bg}`$. |
| `lcs` | required | Half thickness $`l_{cs}`$ of the current sheet. |
| `da` | required | Amplitude $`d_a`$ of the perturbation of the vector potential. |

With the default `di`, lengths are in units of the ion inertial length at the density $`n_0`$, times in units of the inverse ion cyclotron frequency in $`B_0`$.  

## Reference  

E. G. Harris, On a plasma sheath separating regions of oppositely directed magnetic field, Nuovo Cimento 23, 115 (1962).  
T. Amano, Divergence-free approximate Riemann solver for the quasi-neutral two-fluid plasma model, J. Comput. Phys. 299, 863 (2015).  
