# Ion beam instability

The example simulates the electromagnetic ion beam instability with the hybrid model: a dilute, cold ion beam streams along the ambient magnetic field through the core ions, and excites right-hand polarized waves via the cyclotron resonance (Winske & Leroy 1984).  

The uniform magnetic field is along $x$, and the domain is periodic. The core and the beam have the densities $`1 - n_b`$ and $`n_b`$ and the drifts  

```math
V_c = -n_b \, V_{rel}, \qquad V_b = (1 - n_b) \, V_{rel}
```

along the ambient magnetic field, where $`V_{rel}`$ = `vbeam` is the relative streaming speed, so that the ion current vanishes.  
Each population is a drifting Maxwellian with the plasma beta `betac` (core) or `betab` (beam), $`\beta = 2 n T / B_0^2`$.  

The default setup is for a cold beam with $`n_b = 0.02`$, $`V_{rel} = 10`$, $`\beta_c = 0.98`$, $`\beta_b = 0.02`$ and $`\beta_e = 1`$ (see, e.g., Amano, 2018).

## Fluid core  

With `core = "fluid"` the core ions are the ion fluid of the model, and only the beam is kinetic: the generalized hybrid model of Amano (2018).  
The fluid core has the density, the drift and the isotropic pressure $`\beta_c / 2`$ of the kinetic core, so both runs start from the same plasma.  
To run it, add `core = "fluid"` and `scheme = "pcc2"` (the default scheme has no ion fluid) to the `[parameter]` table of a copy of `config.toml`.  

## Running  

The example is built in `<build>/example/hybrid/beam`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 16 ./main.out -c config.toml -t 100.005
```

## Quicklook  

```sh
python quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) installed, and reads `beam-linear-theory.npz` next to it.  

## Parameters  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny`, `Nz` | `Nx` required, others 1 | Number of cells along $x$, $y$ and $z$. |
| `Cx`, `Cy`, `Cz` | `Cx` required, others 1 | Number of chunks along $x$, $y$ and $z$; `Nx`, `Ny` and `Nz` must be multiples of them. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index of the electrons. |
| `delt` | required | Time step. |
| `delh` | required | Grid spacing. |
| `core` | `"kinetic"` | `"kinetic"` for kinetic core ions, `"fluid"` for a fluid core. |
| `Npc` | required | Number of particles per cell of each population. |
| `mie` | required | Ion-to-electron mass ratio. |
| `betae` | required | Electron plasma beta, $`\beta_e = 2 p_e / B_0^2`$. |
| `nb` | required | Beam density $`n_b`$ relative to the electron density; $`0 < n_b < 1`$. |
| `vbeam` | required | Relative streaming speed $`V_{rel}`$ of the beam and the core. |
| `betac` | required | Plasma beta of the core, $`\beta_c = 2 n_c T_c / B_0^2`$ with $`n_c = 1 - n_b`$. |
| `betab` | required | Plasma beta of the beam, $`\beta_b = 2 n_b T_b / B_0^2`$. |

## References  

- D. Winske and M. M. Leroy, Diffuse ions produced by electromagnetic ion beam instabilities, J. Geophys. Res. 89, 2673 (1984).  
- T. Amano, A generalized quasi-neutral fluid-particle hybrid plasma model and its application to energetic-particle-magnetohydrodynamics hybrid simulation, J. Comput. Phys. 366, 366 (2018).  
