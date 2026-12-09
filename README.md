# nornax

<p align="center">
  <img src="./nornax.png" alt="nornax Logo" width="420" />
</p>

`nornax` is a JAX-native Hermite integrator package for gravitational N-body
dynamics.

The current direction is:

- standalone and general-purpose first
- Diffrax-facing solver design
- GPU-efficient JAX kernels
- clean backend adapters so `jaccpot` can plug in later

## Current Scope

The current implementation includes:

- immutable `NBodyState` / `ForceDerivatives` PyTrees
- backend-agnostic `ForceModel` protocol
- standalone `DirectSumGravity` reference backend (O(N^2) all-pairs; the
  default path materializes N×N pair tensors, and an opt-in `block_size`
  caps peak memory at O(block_size × N) for larger N — `jaccpot` remains the
  scalable backend)
- standalone and Diffrax-backed Hermite-4, Hermite-6, and Hermite-8
- adaptive global timestep control through Diffrax
- diagnostics for total energy and angular momentum
- convergence and long-run conservation tests

## Installation

Install from source:

```bash
pip install -e .
```

Install with development tooling:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import jax
import jax.numpy as jnp

from nornax import AarsethController, solve_adaptive_to_time, total_energy
from nornax.forces import DirectSumGravity

jax.config.update("jax_enable_x64", True)

force_model = DirectSumGravity()
result = solve_adaptive_to_time(
    jnp.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    jnp.asarray([[0.0, 0.5, 0.0], [0.0, -0.5, 0.0]]),
    jnp.asarray([1.0, 1.0]),
    force_model,
    t_final=1.0,
    order=8,
    controller=AarsethController(eta=0.03, min_dt=1.0e-4, max_dt=5.0e-2),
    atol=1.0e-8,
)
print(result.final_state.time, total_energy(result.final_state))
```

Examples:

- [examples/two_body_diffrax.py](examples/two_body_diffrax.py): adaptive two-body solve
- [examples/compare_hermite_orders.py](examples/compare_hermite_orders.py): compare Hermite-4/6/8 energy and angular-momentum drift
- [examples/plummer_sphere_gpu.py](examples/plummer_sphere_gpu.py): small Plummer sphere run shaped for GPU/server use

Notebooks:

- [notebooks/hermite_orders_accuracy.ipynb](notebooks/hermite_orders_accuracy.ipynb): compare adaptive Hermite-4/6/8 drift and step counts
- [notebooks/hermite_vs_diffrax_rk.ipynb](notebooks/hermite_vs_diffrax_rk.ipynb): compare Hermite against a standard Diffrax RK solver
- [notebooks/direct_vs_jaccpot_backend.ipynb](notebooks/direct_vs_jaccpot_backend.ipynb): compare direct-sum and `jaccpot` backends for Hermite-4
- [notebooks/plummer_sphere_gpu.ipynb](notebooks/plummer_sphere_gpu.ipynb): small Plummer sphere application notebook for GPU/server runs

## Jaccpot Adapter

`nornax` includes a `jaccpot` adapter via `JaccpotForceModel`. It supports
Hermite-4, -6, and -8: acceleration and jerk come from the `jaccpot` jerk
kernel, while snap and crackle (needed for Hermite-6/8) come from the solver's
`compute_accelerations_with_time_derivatives` "accurate" mode.

```python
import jax.numpy as jnp

from jaccpot import FastMultipoleMethod
from nornax import AarsethController, JaccpotForceModel, solve_adaptive_to_time

solver = FastMultipoleMethod(preset="fast", basis="solidfmm")
force_model = JaccpotForceModel(solver)

result = solve_adaptive_to_time(
    jnp.asarray([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    jnp.asarray([[0.0, 0.2, 0.0], [0.0, -0.2, 0.0]]),
    jnp.asarray([1.0, 1.0]),
    force_model,
    t_final=0.1,
    order=8,
    controller=AarsethController(eta=0.03, min_dt=1.0e-4, max_dt=5.0e-2),
    atol=1.0e-6,
    args={"leaf_size": 8, "max_order": 4},
)
```

Notes:

- for Hermite-4 (`order=4`), the adapter uses the `jaccpot` jerk kernel and the
  `jerk_mode` option applies
- for Hermite-6/8 (`order=6|8`), it uses the higher time-derivative kernel; use
  a `jaccpot` FMM expansion `max_order` high enough for accurate snap/crackle
- `jaccpot` provides time derivatives up to crackle, so Hermite-8 is the
  highest order the adapter supports

### The fused production lane under the KDK leapfrog

`FusedProviderForce` wraps `jaccpot.FusedForceProvider` -- the per-step force of
jaccpot's single-GPU production lane (`preset="galaxy"`) -- for
`leapfrog_kdk_rollout`. Each evaluation rebuilds the tree at the new positions
and carries only the lane's capacity verdict (and, under `dehnen_error`, its
force scale) from step to step; `retry_segment` re-plans and re-runs a segment
whose fixed capacities overflowed, with the lane's own retry policy.

```python
import functools

import jax
from jaccpot import FastMultipoleMethod, FusedForceProvider
from nornax import leapfrog_kdk_rollout, retry_segment
from nornax.adapters import FusedProviderForce

solver = FastMultipoleMethod(preset="galaxy", softening=1.5e-3)
prov = FusedForceProvider.prepare(
    solver, x0, m, leaf_size=64, max_order=6, caps_only=True
)[0]  # no reference to the eager topology: it holds the eager tree
force = FusedProviderForce(prov)
state = force.initial_state(x0, v0, m, time=0.0, external_fn=halo, external_args=p)


@functools.cache  # one compiled 50-step segment per force model
def segment(f):
    return jax.jit(
        lambda s: leapfrog_kdk_rollout(
            s, dt, f, n_steps=50, external_fn=halo, external_args=p
        )
    )


def run(f, s):
    return segment(f)(s), None


for _ in range(n_segments):
    result = retry_segment(
        state,
        force,
        run,
        overflowed=force.overflowed,
        replan=functools.partial(
            FusedProviderForce.replan, external_fn=halo, external_args=p
        ),
    )
    state, force = result.state, result.force
```

`halo(positions, time, args)` is an optional external acceleration, added at
every force evaluation (in the block scheme, kicked on each particle's own
rung). The single-rung step is the kick-drift-kick leapfrog written in jaccpot's
velocity-Verlet expressions, so the rollout is `strict_run_v2(carry="particles")`
and jaccpot's production runner bit for bit (with an external field on CPU, XLA
rounds a few velocity components 1 ulp apart;
`tests/integration/test_jaccpot_provider_rollout.py`).

A multiple-shooting node on this force is `shooting_node(x, v, m, force,
k_max=0, dt_max=dt, topology=FusedProviderForce.seed(f_b))`: it carries the
evaluation's aux (verdict, count, force scale), so a rollout from it is the
rollout from `initialize_block_state` bit for bit
(`tests/integration/test_jaccpot_provider_shooting.py`).

### Schemes for jaccpot's production runner

nornax owns the integration schemes; jaccpot's `ProductionRunner` owns the force
and the run (segments, re-plans and retries, restarts, diagnostics). The runner
takes a scheme through its structural protocol `jaccpot.scheme.SplitStepScheme`:
each step of its segment scan is cut at the step's one force evaluation,

```
state_open = scheme.open_step(state, acceleration, dt)       # nornax
acceleration_new = the runner's force at state_open[:, 0]    # jaccpot
state_new = scheme.close_step(state_open, acceleration, acceleration_new, dt)
```

on the runner's packed `[N, 2, 3]` carry. `nornax.schemes.LeapfrogKDK` is the
KDK leapfrog in that shape. It calls the same `drift_positions` /
`kick_velocities` as `leapfrog_kdk_step` and `leapfrog_kdk_rollout`, which are
jaccpot's built-in expressions operand for operand, so the runner with it is the
runner without it, bit for bit (`tests/integration/test_jaccpot_provider_rollout.py`,
`tests/unit/test_schemes.py`).

```python
from jaccpot import FastMultipoleMethod, ProductionRunner
from jaccpot.production import GALAXY_SETTINGS
from nornax import LeapfrogKDK

runner = ProductionRunner(
    FastMultipoleMethod(preset="galaxy", softening=1.5e-3),
    settings=GALAXY_SETTINGS,
    scheme=LeapfrogKDK(),
)
result = runner.run(state, masses, dt=1e-3, num_steps=1000)
```

A scheme is a frozen value: its `key()` is part of the runner's compile keys,
and `rowwise=True` lets the runner hand it rows in any order (its tree-order
carry; the multi-GPU shards in a later step). The hybrid Hermite scheme for
collisional subsystems planned for globular clusters in a live galaxy fits the
same cut: its `open_step` integrates the direct-sum subsystems with Hermite
between the long-range half-kicks.

### Sharded forces: one device's rows inside `shard_map` (multi-node plan I2)

`nornax.sharded` is the protocol for a force evaluated per device on a 1-D mesh. Each
device holds `cap` rows, `live_rows` of them particles and the rest padding with zero
mass. Nothing in it imports jaccpot.

```python
from nornax.sharded import ShardedForceModel  # structural protocol
# acc, carry = force.shard_accelerations(positions, masses, ids, live_rows, carry=carry)
```

- **Force:** `ShardedForceModel` reaches other devices through collectives on its
  `axis_name`. Its per-device `carry` rides in the scan, like `RebuildingForceModel`'s
  topology. `ShardedDirectSumGravity` is the toy implementation (all-gathered sources,
  summed in id order). jaccpot's `jaccpot.distributed.sharded_force.ShardedMeshForce`
  wraps its fused multi-GPU force.
- **Diagnostics:** `mesh_sum` and `mesh_moments` all-gather the per-device values and
  fold them in mesh order, so 1 process x N devices and N processes x 1 device give the
  same bits.
- **I/O by id:** `gather_by_id`, `decompose_rows`, and `is_writer` (process 0 writes).
- **Schemes:** a `rowwise` scheme (`LeapfrogKDK`) runs per device unchanged. A scheme
  that reads other rows declares a mesh form (`open_step_shard` / `close_step_shard`,
  given `live_rows` and `axis_name`) and reduces with `mesh_sum`.
- **Drivers:** `sharded_split_step_rollout` is the reference driver. jaccpot's
  `ProductionRunner(mesh=..., scheme=LeapfrogKDK())` is the production one, bitwise to
  its built-in KDK.
- **Conformance:** `nornax.conformance.check_sharded_force_model` checks the protocol,
  that padding rows get exactly zero, layout independence by id, momentum, an optional
  oracle, the `mesh_sum` order, and the scheme's rollout on the mesh against one device.
  `tests/unit/test_sharded.py` runs it on 2 and 4 forced CPU devices;
  `tests/integration/test_jaccpot_sharded.py` runs it on jaccpot's force.

### Analytic galaxy potentials

`nornax.potentials` has external fields in that convention with traced,
differentiable parameters: `MiyamotoNagai` (`M`, `a`, `b`), `NFW` (`M` the
characteristic mass `4 pi rho_0 r_s^3`, Odisseo's convention, and `r_s`),
`Hernquist` (`M`, `a`) and their sum, `CompositePotential`, whose args is a dict
of the components' parameters. `G = 1` (code units) unless given.

`LongMuraliBar` is a rotating bar: a uniform needle of mass `M` and half-length `a`,
Plummer-softened by `c = q a` (the `b = 0` member of Long & Murali 1992,
[doi:10.1086/171764](https://doi.org/10.1086/171764)), whose major axis is at
`phi0 + omega_b t + omega_b_dot t^2 / 2` from `x`. All six parameters are traced. It
reads `time`, so a rollout with it needs a time leaf
(`initialize_block_state(..., time=0.0)`); for a steady bar (`omega_b_dot = 0`) the
Jacobi energy `E - omega_b L_z` is conserved.

```python
from nornax.potentials import LongMuraliBar, LongMuraliBarParams

barred = CompositePotential(galaxy=galaxy, bar=LongMuraliBar())
theta = {"galaxy": theta, "bar": LongMuraliBarParams(
    omega_b=0.25, omega_b_dot=0.0, M=0.2, a=1.5, q=0.3, phi0=0.4)}
```

```python
from nornax.potentials import (
    NFW, CompositePotential, MiyamotoNagai, MiyamotoNagaiParams, NFWParams,
)

galaxy = CompositePotential(disc=MiyamotoNagai(), halo=NFW())
theta = {"disc": MiyamotoNagaiParams(M=1.0, a=3.0, b=0.3),
         "halo": NFWParams(M=10.0, r_s=15.0)}
final = leapfrog_kdk_rollout(
    state, dt, force, n_steps=100, external_fn=galaxy, external_args=theta
)  # differentiable in theta; galaxy.potential(x, t, theta) for energies
```

## Planned Architecture

- `nornax.state`: particle state and cached force derivatives
- `nornax.forces`: standalone direct-sum backend plus future adapters
- `nornax.solvers`: Hermite kernels and Diffrax-facing solver classes
- `nornax.terms`: thin Diffrax integration hooks

The scientific target is the family of higher-order Hermite methods discussed
by Nitadori, Iwasawa, and Makino. The current implementation follows that paper
through Hermite-8, including direct derivatives through `crackle` and
higher-order adaptive timestep criteria.

## Validation

The test suite currently covers:

- direct-force derivatives through `crackle`
- Hermite-4/6/8 kernel behavior
- Diffrax custom solver smoke tests for 4/6/8
- convergence checks for 4/6/8
- adaptive public solve APIs
- long-run two-body energy-drift ordering across 4/6/8

Benchmarks and examples live in [bench/bench_direct_sum.py](bench/bench_direct_sum.py)
and [examples/compare_hermite_orders.py](examples/compare_hermite_orders.py).

## Development

Run quality gates locally:

```bash
black --check .
isort --check-only .
pytest
```

Or run pre-commit hooks:

```bash
pre-commit run --all-files
```

## Runtime Type Checking

Enable package-wide runtime checks (`jaxtyping` + `beartype`) at import time:

```bash
export NORNAX_RUNTIME_TYPECHECK=1
```

## License

MIT.
