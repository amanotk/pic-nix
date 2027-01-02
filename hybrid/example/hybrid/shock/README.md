# Collisionless shock

The example simulates a collisionless shock with the hybrid model: a plasma flow is reflected by a conducting wall, and the reflected plasma drives a shock back into the flow.  

The plasma enters at the upper $x$ boundary with the velocity $`-u_0`$ and the wall is at the lower one, so that the simulation frame is the rest frame of the downstream plasma. The domain is periodic in $y$ and $z$.  
The upstream plasma has unit density, and its magnetic field of unit strength is  

```math
\boldsymbol{B}_0 = (\cos\theta, \, \sin\theta \cos\phi, \, \sin\theta \sin\phi)
```

The initial flow velocity goes smoothly to zero at the wall over the distance `taper`.  
The shock moves at $`u_0 / (r - 1)`$ in the simulation frame, where $r$ is the compression ratio, so that its Alfven Mach number is $`r u_0 / (r - 1)`$, larger than $`u_0`$.  

The default setup is a one-dimensional perpendicular shock with $`u_0 = 5`$ and $`\beta_i = \beta_e = 1`$.  

## Boundaries  

The boundaries in $x$ are those of the PIC shock example. In a layer of two cells next to each boundary, the fields are prescribed and the moments of the ions are copied from the first cell outside of the layer.  

- **Wall:** the particles are reflected at the edge of the domain with all the velocity components reversed. The electric field changes sign across the inner side of the layer, where its tangential part vanishes, and the tangential magnetic field is mirrored.  
- **Upstream:** the particles that leave are replaced by new ones, and the mean flow brings in more. The fields are those of the upstream plasma.  

With the default scheme `ab3` the magnetic field is at the cell corners, and the inner side of the layer lies on them. The magnetic field there follows from Faraday's law with the tangential electric field of the wall or of the upstream plasma, and is not prescribed. At the upstream boundary, the tangential electric field and the stress in Ohm's law beyond it are chosen such that their mean on the boundary is that of the upstream plasma. Prescribing the upstream values in the layer itself lets ripples of the electron flow grow slowly at the boundary.  

The energies in `history.txt` include the layers. The mirrored magnetic field at the wall adds a constant amount that matters only at early times.  

Each chunk needs at least 8 cells along $x$. The `"petsc"` solver of Ohm's law cannot be used, since it needs a periodic domain.  

## Running  

The example is built in `<build>/example/hybrid/shock`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 16 ./main.out -c config.toml -t 40.001
```

## Quicklook  

```sh
python quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) installed.  

## Two and three dimensions  

For a run in two or three dimensions, add `Ny`, `Cy` and, in three dimensions, `Nz`, `Cz`. Keep `sfc_first_axis = 'x'` in `[application.option]`: load balancing then follows the moving shock much better, which saves time and memory. It makes no difference in the one-dimensional default setup. See [Framework options](../../../../docs/framework/application.md#framework-options).  

## Parameters  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny`, `Nz` | `Nx` required, others 1 | Number of cells along $x$, $y$ and $z$. |
| `Cx`, `Cy`, `Cz` | `Cx` required, others 1 | Number of chunks along $x$, $y$ and $z$; `Nx`, `Ny` and `Nz` must be multiples of them. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index of the electrons. |
| `delt` | required | Time step. |
| `delh` | required | Grid spacing. |
| `Npc` | required | Number of particles per cell in the upstream plasma. |
| `mie` | required | Ion-to-electron mass ratio. |
| `u0` | required | Flow speed $`u_0`$ of the upstream plasma in units of its Alfven speed. |
| `theta` | required | Angle $\theta$ between the upstream magnetic field and $x$ in degrees. |
| `phi` | required | Angle $\phi$ of the transverse upstream magnetic field from $y$ in degrees. |
| `betae` | required | Electron plasma beta $`\beta_e`$ of the upstream plasma. |
| `betai` | required | Ion plasma beta $`\beta_i`$ of the upstream plasma. |
| `taper` | required | Distance from the wall over which the initial flow is slowed down. |
