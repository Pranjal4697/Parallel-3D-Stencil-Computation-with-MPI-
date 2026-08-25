# Parallel 3D Stencil Computation with MPI

A distributed-memory implementation of **parallel 3D stencil computation and isovalue detection using MPI**, featuring 3D domain decomposition, halo exchange, non-blocking communication, derived MPI datatypes, boundary packing, and collective aggregation.

> **Course:** Parallel and Distributed Computing  
> **Date:** March 2026 – April 2026

## Overview

This project implements a parallel 3D numerical computation over a decomposed three-dimensional grid using **MPI**.

The global domain is partitioned across processes using a 3D Cartesian process layout. Each process operates on a local sub-domain, exchanges boundary values with its six neighboring processes through halo exchange, and performs a **7-point stencil update** for multiple time steps.

In addition to stencil computation, the implementation performs **isovalue detection** by identifying zero-crossings relative to a specified isovalue and aggregates the local counts across all processes using `MPI_Reduce`.

The implementation focuses on both **parallel scalability and communication efficiency**, using non-blocking communication, derived datatypes, contiguous boundary packing, and pointer swapping.

## Problem

The global 3D computational domain is decomposed across a 3D process topology:

$$
P = P_x \times P_y \times P_z
$$

Each MPI process owns a local sub-domain of size:

$$
n_x \times n_y \times n_z
$$

At every timestep, processes exchange boundary data with their neighboring sub-domains before performing the stencil computation.

The implementation supports:

- Multiple 3D process configurations
- Multiple fields
- Multiple timesteps
- 7-point stencil computation
- Distributed isovalue detection
- Global aggregation using MPI collectives

## Domain Decomposition

The global grid is distributed across a 3D process topology.

Each process determines its coordinates in the process grid and identifies up to six neighboring ranks:

- East
- West
- North
- South
- Front
- Back

Processes on the global boundary use `MPI_PROC_NULL` for missing neighbors, allowing the same communication logic to handle interior and boundary processes.

## Halo Exchange

Before each stencil update, every process exchanges the boundary values required by neighboring sub-domains.

The implementation uses **non-blocking MPI communication** to post receives and sends before waiting for all transfers to complete.

```text
              Front
                │
                ▼
        ┌───────────────┐
        │               │
 West ──│  Local Domain │── East
        │               │
        └───────────────┘
                ▲
                │
              Back

        North / South
```
## Halo Exchange

The halo exchange is implemented differently depending on the memory layout of each boundary:

- **X-direction:** MPI derived datatype for direct plane communication
- **Y-direction:** Contiguous boundary packing into send/receive buffers
- **Z-direction:** Contiguous boundary packing into send/receive buffers

After communication completes, the received values are unpacked into the local ghost regions.

## Communication Optimization

Several optimizations were implemented to reduce communication and memory overhead.

### Non-Blocking MPI

`MPI_Isend` and `MPI_Irecv` are used to initiate multiple halo transfers before synchronization with `MPI_Waitall`.

This avoids sequential blocking communication and allows multiple communication requests to be issued concurrently.

### Derived MPI Datatype

A vector-derived MPI datatype is used to transfer the non-contiguous boundary plane in one direction.

This avoids manually packing that plane into a temporary contiguous buffer.

### Boundary Packing

For the remaining directions, boundary values are explicitly packed into contiguous buffers before communication.

This provides compact memory layouts for communication and avoids sending scattered memory regions.

### Pointer Swapping

Instead of copying the updated grid back into the current grid after every timestep, the implementation swaps the `data` and `new_data` pointers.

This eliminates unnecessary full-array memory copies between timesteps.

## 7-Point Stencil

After halo exchange, each process updates every local grid point using a **7-point stencil** consisting of:

- The current grid point
- One neighbor in each of the six spatial directions

For an interior point, all six neighboring values are available locally.

For sub-domain boundary points, the required neighboring values are obtained from the halo regions populated during communication.

At physical domain boundaries where a neighbor does not exist, only valid neighbors are included and the averaging denominator is adjusted accordingly.

The update is conceptually:

$$
u_{\text{new}}(i,j,k)
=
\frac{
u(i,j,k)
+ u(i-1,j,k)
+ u(i+1,j,k)
+ u(i,j-1,k)
+ u(i,j+1,k)
+ u(i,j,k-1)
+ u(i,j,k+1)
}{
\text{number of valid values}
}
$$

## Isovalue Detection

The implementation additionally detects crossings of a specified isovalue between neighboring grid points.

For two neighboring values $a$ and $b$, a crossing is detected when:

$$
(a-\text{iso})(b-\text{iso}) < 0
$$

To avoid redundant counting, only three positive directions are checked:

- X direction
- Y direction
- Z direction

Each process computes local isovalue counts independently before combining them globally.

## Global Aggregation

Local isovalue counts from all MPI processes are aggregated using:

```c
MPI_Reduce(...)
```
with summation as the reduction operator.

The root process receives the global count and reports the result for each field and timestep.

This provides a distributed implementation while maintaining a single globally aggregated result.

## Experimental Setup

The implementation was evaluated across different process counts and grid sizes.

| Parameter | Values |
|---|---|
| Processes | 32, 48, 64, 96 |
| Grid sizes | $120^3$, $240^3$ |
| Stencil size | 7-point |
| Timesteps | 5 |
| Fields | 2 |
| Repetitions | 5 per configuration |

Each configuration was executed five times and the execution time was recorded.

## Performance Results

Average execution times across five runs:

| Processes | $120^3$ Grid | $240^3$ Grid |
|---:|---:|---:|
| 32 | 0.668 s | 5.987 s |
| 48 | 0.653 s | 5.846 s |
| 64 | 0.655 s | **5.502 s** |
| 96 | 0.659 s | 5.811 s |

The $240^3$ configuration benefits more from additional processes because the larger computational workload provides a better computation-to-communication ratio.

The best measured average for the $240^3$ grid was approximately **5.50 seconds at 64 processes**.

## Scalability Analysis

The results show that increasing the number of processes from **32 to 64** reduces execution time for the larger $240^3$ problem.

The execution time decreases from approximately:

$$
5.987\text{s} \rightarrow 5.502\text{s}
$$

from 32 to 64 processes.

However, increasing the process count further to 96 increases execution time to approximately **5.811 seconds**.

This indicates that beyond 64 processes, the additional communication and synchronization overhead begins to offset the computational benefit of further parallelization.

For the smaller $120^3$ grid, execution time remains around $0.65$–$0.67$ seconds across the tested process counts, indicating that the computation is relatively small compared with communication and synchronization costs.

## Isovalue Results

The implementation produces consistent isovalue counts across different process configurations, providing a correctness check for the distributed computation.

For the representative $120^3$ configuration, the counts decrease over successive stencil timesteps as the repeated averaging operation smooths the field.

Example results:

| Timestep | Field 1 | Field 2 |
|---:|---:|---:|
| 1 | 311523 | 312971 |
| 2 | 68905 | 70422 |
| 3 | 15216 | 15442 |
| 4 | 3271 | 3081 |
| 5 | 542 | 602 |

The consistency of the aggregated results across process configurations confirms that the distributed halo exchange, stencil computation, and reduction operations preserve the correctness of the computation.

## End-to-End Pipeline

```text
Global 3D Grid
      │
      ▼
3D Domain Decomposition
      │
      ▼
Assign Local Sub-Domains
      │
      ▼
┌─────────────────────────────┐
│       Each Timestep         │
│                             │
│  Post Non-Blocking Receives │
│            │                │
│            ▼                │
│   Pack Boundary Data        │
│            │                │
│            ▼                │
│     Halo Exchange           │
│            │                │
│            ▼                │
│      MPI_Waitall            │
│            │                │
│            ▼                │
│    7-Point Stencil          │
│            │                │
│            ▼                │
│      Pointer Swap           │
│            │                │
│            ▼                │
│   Isovalue Detection        │
│            │                │
│            ▼                │
│      MPI_Reduce             │
└─────────────────────────────┘
      │
      ▼
Global Isovalue Counts
```
## Implementation Details

### Memory Layout

The local grid is allocated with additional ghost layers around the computational domain.

This allows received halo values to be accessed using the same indexing mechanism as local neighboring values during stencil computation.

### Boundary Handling

For each grid point, the implementation checks whether a neighboring point exists locally.

If the point lies on a sub-domain boundary and a neighboring MPI process exists, the corresponding halo value is used.

If no physical neighbor exists, that direction is excluded from the averaging operation.

### Timing

Execution timing is measured using:

```c
MPI_Wtime()
```
The timer is started after the initial synchronization and stopped after the complete iterative computation.

Each experimental configuration was executed five times to reduce the influence of run-to-run variation.

## Technologies

- **C**
- **MPI**
- **OpenMPI / MPI implementation**
- **SLURM**
- **Python / Matplotlib** for performance visualization

## Visualization

Execution-time distributions are visualized using boxplots across different process counts and grid sizes.

The plot compares:

```text
P = 32, 48, 64, 96
N = 120, 240
```
## Running the Program

The program accepts the process-grid dimensions, local grid dimensions, number of timesteps, random seed, number of fields, and isovalue as command-line arguments.

### Example

```bash
mpirun -np 32 ./src 7 32 4 4 2 120 120 120 5 1000 2 500
```
7      → stencil width / configuration
32     → number of MPI processes
4 4 2  → process-grid dimensions
120    → local grid dimension
5      → number of timesteps
1000   → random seed
2      → number of fields
500    → isovalue

## Key Results

- Implemented **MPI-based 3D domain decomposition** with halo exchange and a **7-point stencil**.
- Supported $120^3$ and $240^3$ grids across **32–96 processes**.
- Optimized communication using **non-blocking MPI**, derived datatypes, and contiguous boundary packing.
- Reduced memory-copy overhead through **pointer swapping** between timestep buffers.
- Parallelized isovalue detection using directional neighbor checks and aggregated counts with **MPI_Reduce**.
- Achieved an average execution time of approximately **5.50 s for a $240^3$ grid at 64 processes**.
- Observed diminishing returns beyond 64 processes as **communication overhead began to dominate**.
- Verified consistent isovalue results across different process configurations.
