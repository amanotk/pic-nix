# PIC-NIX

PIC-NIX is a parallel simulation code for collisionless space plasmas. It is
built on the bundled [`nix`](https://github.com/amanotk/nix) framework, which
provides MPI and OpenMP parallelization, dynamic load balancing through chunk
redistribution, checkpoints, and parallel diagnostic output.  

On top of the framework, the fully kinetic Particle-in-Cell (PIC) module
provides relativistic electromagnetic PIC simulations with multiple particle
pushers and interpolation schemes. Example applications cover common plasma
problems and provide starting points for new simulations.  

An experimental Hybrid module solves quasi-neutral models with an electron
fluid on the same framework: kinetic ions (hybrid), or fluid ions
(quasi-neutral two-fluid). It is off by default; see the
[Hybrid Overview](hybrid/index.md).  

## Requirements

- CMake 3.23 or newer.  
- A C++17 compiler.  
- An MPI implementation and its C++ compiler wrapper.  

Ordinary C++ dependencies can be downloaded automatically during CMake
configuration. Optional integrations such as PETSc, Ascent, and ADIOS2 require
additional packages only when explicitly enabled.  

## Next steps

- [Getting Started](getting-started.md) builds and runs the two-stream example.  
- [Building](build.md) covers dependencies, CMake options, and host configurations.  
- Framework:  
    - [Application Configuration](framework/application.md) describes the configuration file and the settings common to every module.  
    - [Diagnostics and I/O](framework/io.md) describes output scheduling, file layouts, and restarts.  
    - [Command-Line Tools](cli.md) covers the simulation executable and Python utilities.  
- Fully Kinetic (Particle-in-Cell):  
    - [Configuration](configuration.md) describes the PIC options.  
    - [Diagnostics](diagnostics.md) lists the PIC diagnostics.  
    - [Equations and Units](units.md) defines the electromagnetic unit convention.  
    - [Examples](pic/examples.md) lists the example problems.  
- Hybrid (Experimental):  
    - [Overview](hybrid/index.md) introduces the two models, a quickstart, and the Python reader.  
    - [Models and Parameters](hybrid/models.md) describes the equations, units, configuration keys, and diagnostics.  
    - [Differences from PIC](hybrid/differences.md) lists what the Hybrid module does not support yet.  
    - [Examples](hybrid/examples.md) lists the example problems.  

## Documentation versions

Documentation is published for both maintained branches:  

- [Stable documentation](https://amanotk.github.io/pic-nix/) for `main`.  
- [Development documentation](https://amanotk.github.io/pic-nix/develop/) for `develop`.  
