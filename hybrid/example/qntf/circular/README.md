# Circularly polarized wave

The example propagates a right-hand polarized (R-mode) wave of finite amplitude along the ambient magnetic field on a periodic domain with the quasi-neutral two-fluid model (Amano 2015).  
The wave is a nonlinear solution of the model and should propagate without changing its shape, so the deviation from the analytic wave measures the numerical dispersion and dissipation.  

Lengths are in units of the ion inertial length and times in units of the inverse ion cyclotron frequency.  
The ambient field $B_0 = 1$ is along the wave vector $`\boldsymbol{k}`$, and the transverse field rotates with the amplitude `bw` $= B_w / B_0$:  

```math
\boldsymbol{B} = B_0 \, \hat{\boldsymbol{e}}_1
  + B_w \left[ \cos(\boldsymbol{k} \cdot \boldsymbol{x} - \omega t) \, \hat{\boldsymbol{e}}_2
  - \sin(\boldsymbol{k} \cdot \boldsymbol{x} - \omega t) \, \hat{\boldsymbol{e}}_3 \right] ,
```

where $`\hat{\boldsymbol{e}}_1 = \boldsymbol{k} / k`$ and $`\hat{\boldsymbol{e}}_2`$, $`\hat{\boldsymbol{e}}_3`$ are transverse unit vectors.  
The ion and electron velocities are those of the linear wave, which is an exact solution for any amplitude.  
The density is uniform, and the pressure is shared equally by ions and electrons.  
The wave spans the domain once in each direction; `config.toml` has $`\boldsymbol{k} = (1, 2, 0)`$ on a $2\pi \times \pi$ domain.  

## Running  

The example is built in `<build>/example/qntf/circular`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 6.65
```

The run takes 200 steps, five wave periods.  

### Time step and run length  

The frequency $\omega$ is the positive root of the R-mode dispersion relation, with the wavenumber $k$ in units of the inverse ion inertial length, $\omega$ in units of the ion cyclotron frequency, and the mass ratio $M$ = `mie`:  

```math
(k^2 + M + 1) \, \omega^2 - k^2 (M - 1) \, \omega - k^2 M = 0 .
```

The time step should divide the wave period $T = 2 \pi / \omega$, so that the outputs fall on whole periods.  
Changing `k0` or `mie` changes the period, so `delt` and `-t` must be recomputed by hand.  
Changing `Nx` or `Ny` keeps the period but changes the grid spacing and the direction of $`\boldsymbol{k}`$, so the Courant number must be checked again.  

1. Set `delt` to $T / N$ for an integer $N$ that keeps the Courant number below `cfl_max`.  
2. Choose the output `interval` as a divisor of $N$, so that every period ends on an output.  
3. For five periods, pass `-t` strictly between $5 T$ and $5 T$ + `delt`, best midway, e.g. $5 T$ + `delt / 2`. The last output is then at step $5 N$.  

The table lists tested sets with `Nx = 64`, `Ny = 32`, `cfl_max = 0.5` and 10 outputs per period; the first row is `config.toml`.  
The error is the relative $`L_2`$ error of the transverse magnetic field against the analytic wave after five periods, as shown by the quicklook script.  

| `k0` | `mie` | $\omega$ | $T$ | $N$ | `delt` | `interval` | `-t` | Courant number | Error |
|---|---|---|---|---|---|---|---|---|---|
| 2.23606797749979 ($\sqrt{5}$) | 25 | 4.7245 | 1.3299 | 40 | 0.03324820682908495 | 4 | 6.65 | 0.28 | 3.0% |
| 2.23606797749979 ($\sqrt{5}$) | 100 | 5.5238 | 1.1375 | 80 | 0.014218553168619596 | 8 | 5.69 | 0.40 | 6.1% |
| 1.118033988749895 ($\sqrt{5} / 2$) | 25 | 1.7545 | 3.5811 | 80 | 0.04476395523758936 | 8 | 17.91 | 0.32 | 3.7% |
| 4.47213595499958 ($2 \sqrt{5}$) | 25 | 11.3892 | 0.5517 | 40 | 0.013792028848962402 | 4 | 2.76 | 0.25 | 3.0% |

With $N = 40$, the second and third sets exceed `cfl_max = 0.5` (Courant numbers 0.81 and 0.64), so they use $N = 80$.  

## Quicklook  

```sh
python quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) installed, and expects a two-dimensional run (`Nz = 1`).  

## Parameters  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny`, `Nz` | `Nx` required, others 1 | Number of cells along $x$, $y$ and $z$; their ratios set the direction of $`\boldsymbol{k}`$. |
| `Cx`, `Cy`, `Cz` | `Cx` required, others 1 | Number of chunks along $x$, $y$ and $z$; `Nx`, `Ny` and `Nz` must be multiples of them. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index. |
| `delt` | required | Time step. |
| `mie` | required | Ion-to-electron mass ratio. |
| `k0` | see the description | Magnitude of the wave vector, in units of the inverse ion inertial length. |
| `bw` | required | Wave amplitude $`B_w / B_0`$. |
| `beta` | required | Total pressure $`p_i + p_e`$ in units of $`B_0^2`$, shared equally by ions and electrons. The plasma beta, relative to the magnetic pressure $`B_0^2 / 2`$, is `2 * beta`. |  

## Reference  

T. Amano, Divergence-free approximate Riemann solver for the quasi-neutral two-fluid plasma model, J. Comput. Phys. 299, 863 (2015).  
