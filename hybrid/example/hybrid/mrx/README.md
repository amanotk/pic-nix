# Magnetic reconnection

The example simulates magnetic reconnection in a pair of Harris current sheets with the hybrid model.  
The simulation box is in the $x$–$y$ plane and periodic in both directions. Two sheets with opposite currents are at $`y = \pm L_y / 4`$ from the center of the box.  
With $`y_{\pm} = (y \mp L_y / 4) / l_{cs}`$, the initial state is  

```math
B_x / B_0 = \tanh(y_{-}) - \tanh(y_{+}) - 1, \qquad
n / n_0 = \mathrm{sech}^2(y_{-}) + \mathrm{sech}^2(y_{+}) + n_{bg}, \qquad
p_s = n T_s,
```

with $`B_0 = n_0 = 1`$ and the uniform temperatures $`T_i + T_e = B_0^2 / 2`$, $`T_i / T_e = \tau`$.  
The plasma of each sheet drifts along $z$ with the diamagnetic velocities  

```math
v_i = \mp \frac{\tau}{1 + \tau} \frac{d_i}{l_{cs}}, \qquad
v_e = \pm \frac{1}{1 + \tau} \frac{d_i}{l_{cs}},
```

in units of the Alfvén speed (upper sign for the lower sheet), and the background $`n_{bg}`$ is at rest.  

The run starts from the perturbation $`A_z = -\delta A \cos(2 \pi x / L_x) \sin(2 \pi y / L_y)`$, which makes an X-line at $x = 0$ on each sheet; the electrons carry its current.  
Each half of the box is the setup of the two-fluid example [`qntf/mrx`](../../qntf/mrx/README.md), so the two runs can be compared.  

There is no resistivity by default: the electron inertia breaks the field lines, together with the numerical dissipation of the scheme.  

## Running  

The example is built in `<build>/example/hybrid/mrx`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 16 ./main.out -c config.toml -t 40.001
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
| `gamma` | required | Adiabatic index of the electrons. |
| `delt` | required | Time step. |
| `delh` | required | Grid spacing. |
| `Npc` | required | Number of particles per cell at the mean density of the box. |
| `mie` | required | Ion-to-electron mass ratio. |
| `tie` | required | Ion-to-electron temperature ratio $`\tau`$. |
| `di` | `1.0` | Ion inertial length $`d_i`$ at the density $`n_0`$. |
| `nbg` | required | Background density $`n_{bg}`$. |
| `lcs` | required | Half thickness $`l_{cs}`$ of the current sheets. |
| `da` | required | Amplitude $\delta A$ of the perturbation of the vector potential. |

With the default `di`, lengths are in units of the ion inertial length at the density $`n_0`$, times in units of the inverse ion cyclotron frequency in $`B_0`$.  
