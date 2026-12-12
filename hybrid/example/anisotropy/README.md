# Ion temperature anisotropy instability (kinetic ions)  

This example is the port of the legacy Hybrid3D `kinetic/anisotropy` problem.  
Kinetic ions with a bi-Maxwellian distribution fill a periodic domain with the uniform magnetic field $`\boldsymbol{B}_0 = B_0 \hat{\boldsymbol{x}}`$, and the electrons are an adiabatic fluid.  
The ion thermal speeds are `vpa` along and `vpe` across the magnetic field, so that  

```math
\beta_\parallel = 2 \, v_{pa}^2, \qquad
\beta_\perp = 2 \, v_{pe}^2, \qquad
\frac{T_\perp}{T_\parallel} = \frac{v_{pe}^2}{v_{pa}^2}
```

in units of the Alfvén speed.  
With $T_\perp > T_\parallel$ the ion cyclotron instability (and, at high $\beta_\perp$ in two or three dimensions, the mirror instability) grows from the particle noise and relaxes the anisotropy; with $T_\parallel > T_\perp$ the firehose instability does.  

`config.toml` runs a $64 \times 64$ domain (in units of the ion inertial length) in the $x$–$y$ plane with $\beta_\parallel = 1$ and $T_\perp / T_\parallel = 4$.  
The linear theory of parallel propagation (bi-Maxwellian ions, cold massless electrons) gives the maximum growth rate $0.28 \, \Omega_{ci}$ at $k d_i = 0.72$.  
The magnetic fluctuations grow from $`\delta B^2 / B_0^2 \approx 10^{-3}`$ and saturate at about $0.07$ by $t \Omega_{ci} \approx 25$, while the ion kinetic energy drops by 2.4%.  
The legacy run is one-dimensional, but the setup works on any grid.  

## Running  

```sh
mpiexec -n 16 ./main.out -c config.toml -t 30.001
```

The run takes 6000 steps to $t = 30$, with about one million particles; it takes about 7 minutes on 16 cores.  
The history diagnostic writes `data/history.txt` (the magnetic energy and the ion kinetic energy) every 20 steps, and the field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 200 steps.  
`config_test.toml` is a small version used by the CTest suite.  

## Parameters  

The `[parameter]` table takes the common Hybrid keys (`Nx`, `Ny`, `Nz`, `Cx`, `Cy`, `Cz`, `Ns`, `cc`, `gamma`, `delt`, `delh`, `mie`) and the following:  

| Key | Description |
|---|---|
| `Ns` | Number of kinetic species; must be `1`. |
| `Npc` | Number of ions per cell. |
| `betae` | Electron pressure $p_e$ in units of $`B_0^2`$ (electron beta $2 \, \beta_e$; the same value as the legacy `betae`). |
| `vpa` | Ion thermal speed $`\sqrt{T_\parallel / m_i}`$ along the magnetic field. |
| `vpe` | Ion thermal speed $`\sqrt{T_\perp / m_i}`$ across the magnetic field. |

Each chunk draws its particles from `random_seed` in `[application.option]` (default `42`) and its chunk ID, so the result depends on the chunk layout but not on the number of ranks.  
The legacy `chi0` (hyper-resistivity) is not used: the legacy Ohm solver computes the term but never adds it to the electric field.  

## Comparison with the legacy code  

The two codes draw their particles from different random sequences, so they agree only statistically.  
`scripts/integration/hybrid/anisotropy_compare.py` compares the growth of the transverse magnetic field with a legacy `field.h5`; see `scripts/integration/hybrid/README.md`.  
In a reduced two-dimensional problem both codes give the band growth rate $0.12$, and the fluctuation power agrees within the particle noise.  
