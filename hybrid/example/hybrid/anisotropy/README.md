# Ion temperature anisotropy instability

The example simulates the instabilities driven by the temperature anisotropy of kinetic ions with the hybrid model.  

The ambient magnetic field is along $x$, and the ions have a bi-Maxwellian distribution with different temperatures parallel and perpendicular to the magnetic field. The temperature anisotropy is specified by their plasma betas `betai_para` and `betai_perp`:  

```math
\beta_{\parallel} = \frac{2 n T_{\parallel}}{B_0^2}, \qquad
\beta_{\perp} = \frac{2 n T_{\perp}}{B_0^2} .
```

The default setup is for the firehose instability with $`\beta_{\parallel} = 5`$ and $`\beta_{\perp} = 0.5`$, and the isotropic electrons have $`\beta_e = 0.5`$ (see, e.g., Seough et al., 2015).

## Running  

The example is built in `<build>/example/hybrid/anisotropy`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 16 ./main.out -c config.toml -t 100.005
```

## Quicklook  

```sh
python quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) installed, and reads `anisotropy-linear-theory.npz` next to it.  

## Parameters  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny`, `Nz` | `Nx` required, others 1 | Number of cells along $x$, $y$ and $z$. |
| `Cx`, `Cy`, `Cz` | `Cx` required, others 1 | Number of chunks along $x$, $y$ and $z$; `Nx`, `Ny` and `Nz` must be multiples of them. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index of the electrons. |
| `delt` | required | Time step. |
| `delh` | required | Grid spacing. |
| `Npc` | required | Number of particles per cell. |
| `mie` | required | Ion-to-electron mass ratio. |
| `betae` | required | Electron plasma beta, $`\beta_e = 2 p_e / B_0^2`$. |
| `betai_para` | required | Ion plasma beta along the magnetic field, $`\beta_{\parallel}`$. |
| `betai_perp` | required | Ion plasma beta across the magnetic field, $`\beta_{\perp}`$. |

## Reference  

J. Seough, P. H. Yoon, and J. Hwang, Simulation and quasilinear theory of proton firehose instability, Phys. Plasmas 22, 012303 (2015).  
