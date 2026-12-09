"""Tests for the analytic galaxy potentials (``nornax.potentials``).

The Odisseo references are COPIED here (``odisseo/potentials.py``: ``MyamotoNagai``
and ``NFW``, as numpy, the formulas operand for operand) rather than imported, so
the tests run without Odisseo; Odisseo has no Hernquist, whose reference is the
textbook one (Hernquist 1990, eqs. 2-3). Everything in float64.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nornax.forces.mutual_direct import MutualDirectSumGravity
from nornax.potentials import (
    G_KPC_KMS_MSUN,
    NFW,
    CompositePotential,
    Hernquist,
    HernquistParams,
    LongMuraliBar,
    LongMuraliBarParams,
    MiyamotoNagai,
    MiyamotoNagaiParams,
    NFWParams,
    bar_angle,
    nfw_mass_from_virial,
)
from nornax.solvers.leapfrog_kdk import initialize_block_state, leapfrog_kdk_rollout

G = 1.3  # not 1, so a missing G shows

CASES = {
    "miyamoto_nagai": (MiyamotoNagai(G=G), MiyamotoNagaiParams(M=2.0, a=1.5, b=0.3)),
    "nfw": (NFW(G=G), NFWParams(M=5.0, r_s=2.0)),
    "hernquist": (Hernquist(G=G), HernquistParams(M=0.7, a=0.4)),
}


def _galaxy():
    field = CompositePotential(
        disc=CASES["miyamoto_nagai"][0],
        halo=CASES["nfw"][0],
        bulge=CASES["hernquist"][0],
    )
    args = {
        "disc": CASES["miyamoto_nagai"][1],
        "halo": CASES["nfw"][1],
        "bulge": CASES["hernquist"][1],
    }
    return field, args


ALL = dict(CASES, composite=_galaxy())


def _points(n=64, seed=0, scale=3.0):
    """Random points over several decades of radius, a few near the plane."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3)) * scale * 10.0 ** rng.uniform(-2, 1, (n, 1))
    x[:4, 2] = rng.normal(size=4) * 1e-3  # near the disc plane
    return jnp.asarray(x)


# --- Odisseo's formulas (odisseo/potentials.py, copied), and the textbook Hernquist --


def _odisseo_mn(pos, G, M, a, b):
    z2 = pos[:, 2] ** 2
    Dz = a + (z2 + b**2) ** 0.5
    D = np.linalg.norm(pos[:, :2], axis=1) ** 2 + Dz**2
    K = -G * M / D ** (3 / 2)
    acc = np.stack(
        [K * pos[:, 0], K * pos[:, 1], K * pos[:, 2] * Dz / (z2 + b**2) ** 0.5], 1
    )
    return acc, -G * M / np.sqrt(D)


def _odisseo_nfw(pos, G, M, r_s):
    r = np.linalg.norm(pos, axis=1)
    x = r / r_s
    ratio = (np.log1p(x) - x / (1.0 + x)) / (x * x)  # r > 0 here: the direct branch
    acc = (-G * M / (r_s * r_s) * ratio)[:, None] * pos / r[:, None]
    return acc, -G * M / r_s * np.log1p(x) / x


def _hernquist(pos, G, M, a):
    r = np.linalg.norm(pos, axis=1)
    return (-G * M / (r * (r + a) ** 2))[:, None] * pos, -G * M / (r + a)


REFERENCE = {
    "miyamoto_nagai": _odisseo_mn,
    "nfw": _odisseo_nfw,
    "hernquist": _hernquist,
}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_the_reference_formulas(name) -> None:
    """Odisseo's MN and NFW (copied), the textbook Hernquist: to round-off."""
    field, params = CASES[name]
    x = _points(seed=1)
    acc, phi = REFERENCE[name](np.asarray(x), G, *params)
    np.testing.assert_allclose(field(x, None, params), acc, rtol=1e-13, atol=0)
    np.testing.assert_allclose(field.potential(x, None, params), phi, rtol=1e-14)


@pytest.mark.parametrize("name", list(ALL))
def test_acceleration_is_minus_the_potentials_gradient(name) -> None:
    """``acc == -grad Phi`` by ``jax.grad``, float64, to round-off."""
    field, params = ALL[name]
    x = _points(seed=2)
    grad = jax.grad(lambda p: jnp.sum(field.potential(p, None, params)))(x)
    acc = field(x, None, params)
    scale = jnp.linalg.norm(acc, axis=-1, keepdims=True)
    assert float(jnp.max(jnp.abs(acc + grad) / scale)) < 1e-12


def test_the_enclosed_masses_fix_the_mass_conventions() -> None:
    """Radial force ``G M(<r) / r^2``: NFW ``M [ln(1 + x) - x / (1 + x)]`` (``M`` the
    characteristic mass, Odisseo's), Hernquist ``M r^2 / (r + a)^2`` (``M`` the
    total); and :func:`nfw_mass_from_virial` puts ``m_vir`` inside ``c r_s``."""
    x = _points(seed=3)
    r = jnp.linalg.norm(x, axis=-1)
    for name, enclosed in (
        ("nfw", lambda p, r: p.M * (jnp.log1p(r / p.r_s) - r / (r + p.r_s))),
        ("hernquist", lambda p, r: p.M * r**2 / (r + p.a) ** 2),
    ):
        field, p = CASES[name]
        radial = -jnp.sum(field(x, None, p) * x, axis=-1) / r
        np.testing.assert_allclose(radial, G * enclosed(p, r) / r**2, rtol=1e-12)
    m_vir, c, r_s = 3.0, 12.0, 1.7
    m = nfw_mass_from_virial(m_vir, c)
    r_vir = c * r_s
    assert float(m * (jnp.log1p(c) - r_vir / (r_vir + r_s))) == pytest.approx(m_vir)


def test_the_nfw_series_is_the_closed_form_in_extended_precision() -> None:
    """Below the switch-over the force ratio is a series: against the closed form in
    ``long double`` (x86: 64-bit mantissa; its own cancellation is ~2e-19 / x, so
    from ``1e-3``) to past the switch, and below that against the series' first
    terms (truncation ~x^3)."""
    from nornax.potentials import _nfw_force_ratio

    x = np.geomspace(1e-3, 0.2, 200)
    xl = x.astype(np.longdouble)
    want = (np.log1p(xl) - xl / (1 + xl)) / (xl * xl)
    got = np.asarray(_nfw_force_ratio(jnp.asarray(x))).astype(np.longdouble)
    assert float(np.max(np.abs(got / want - 1))) < 2e-14
    tiny = np.geomspace(1e-9, 1e-5, 20)
    np.testing.assert_allclose(
        _nfw_force_ratio(jnp.asarray(tiny)),
        0.5 - 2 * tiny / 3 + 0.75 * tiny**2,
        rtol=4e-15,  # the dropped 4 x^3 / 5: 1.6e-15 at 1e-5
    )
    assert float(_nfw_force_ratio(jnp.zeros(()))) == 0.5
    # float32 switches later (0.3) and stays near its own round-off
    x32 = np.geomspace(1e-4, 1.0, 100).astype(np.float32)
    got32 = np.asarray(_nfw_force_ratio(jnp.asarray(x32))).astype(np.longdouble)
    want32 = (
        np.log1p(x32.astype(np.longdouble)) - x32 / (1 + x32.astype(np.longdouble))
    ) / (x32.astype(np.longdouble) ** 2)
    assert float(np.max(np.abs(got32 / want32 - 1))) < 5e-6


def test_miyamoto_nagai_limits() -> None:
    """``a = 0``: a Plummer sphere of scale ``b``. ``b -> 0``: the Kuzmin disc off the
    plane, and on it no vertical force; at ``b = 0`` the plane itself is ``NaN``
    (documented: the vertical force jumps there)."""
    field = MiyamotoNagai(G=G)
    x = _points(seed=4)
    r2 = jnp.sum(x * x, axis=-1)
    M, b = 2.0, 0.3
    plummer = MiyamotoNagaiParams(M=M, a=0.0, b=b)
    np.testing.assert_allclose(
        field(x, None, plummer),
        -G * M * x / ((r2 + b * b) ** 1.5)[:, None],
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        field.potential(x, None, plummer), -G * M / jnp.sqrt(r2 + b * b), rtol=1e-14
    )

    a = 1.5
    thin = MiyamotoNagaiParams(M=M, a=a, b=1e-9)
    off = x[jnp.abs(x[:, 2]) > 1e-2]
    z = off[:, 2]
    d2 = jnp.sum(off[:, :2] ** 2, axis=-1) + (a + jnp.abs(z)) ** 2
    kuzmin_z = -G * M * jnp.sign(z) * (a + jnp.abs(z)) / d2**1.5
    np.testing.assert_allclose(field(off, None, thin)[:, 2], kuzmin_z, rtol=1e-12)
    on_plane = x.at[:, 2].set(0.0)
    assert jnp.all(field(on_plane, None, thin)[:, 2] == 0.0)
    razor = field(on_plane, None, MiyamotoNagaiParams(M=M, a=a, b=0.0))
    assert jnp.all(jnp.isnan(razor[:, 2])) and jnp.all(jnp.isfinite(razor[:, :2]))


@pytest.mark.parametrize("name", list(ALL))
def test_parameter_gradients_match_central_differences(name) -> None:
    """d/d(every parameter) of a loss over the field and the potential, float64."""
    field, params = ALL[name]
    x = _points(seed=5)
    rng = np.random.default_rng(6)
    w = jnp.asarray(rng.normal(size=x.shape))
    u = jnp.asarray(rng.normal(size=x.shape[0]))

    def loss(p):
        return jnp.sum(w * field(x, None, p)) + jnp.sum(u * field.potential(x, None, p))

    grads = jax.grad(loss)(jax.tree.map(jnp.asarray, params))
    leaves, treedef = jax.tree.flatten(params)
    for i, (value, g) in enumerate(zip(leaves, jax.tree.leaves(grads))):
        h = 1e-6 * abs(value)

        def at(v):
            return loss(jax.tree.unflatten(treedef, leaves[:i] + [v] + leaves[i + 1 :]))

        fd = (at(value + h) - at(value - h)) / (2 * h)
        assert float(g) == pytest.approx(float(fd), rel=1e-7), (name, i)


@pytest.mark.parametrize("name", ["nfw", "hernquist", "miyamoto_nagai"])
def test_finite_at_the_centre(name) -> None:
    """At ``r = 0``: zero force, the finite central potential, and finite gradients in
    the positions and every parameter (no ``NaN`` from a particle on the centre)."""
    field, params = CASES[name]
    x = jnp.zeros((2, 3)).at[1].set(jnp.asarray([0.3, -0.2, 0.1]))
    acc = field(x, None, params)
    phi = field.potential(x, None, params)
    assert jnp.array_equal(acc[0], jnp.zeros(3))
    centre = {
        "nfw": lambda p: -G * p.M / p.r_s,
        "hernquist": lambda p: -G * p.M / p.a,
        "miyamoto_nagai": lambda p: -G * p.M / (p.a + p.b),
    }[name](params)
    assert float(phi[0]) == pytest.approx(centre, rel=1e-15)

    def loss(p, prm):
        return jnp.sum(field(p, None, prm) ** 2) + jnp.sum(
            field.potential(p, None, prm)
        )

    gx, gp = jax.grad(loss, argnums=(0, 1))(x, jax.tree.map(jnp.asarray, params))
    assert jnp.all(jnp.isfinite(gx))
    assert all(bool(jnp.isfinite(g)) for g in jax.tree.leaves(gp))


def test_the_cusps_force_tends_to_its_limit() -> None:
    """Approaching the centre the force magnitude tends to ``G M / (2 r_s^2)`` (NFW)
    and ``G M / a^2`` (Hernquist) -- the series branch carries NFW there."""
    for name, limit in (
        ("nfw", lambda p: G * p.M / (2 * p.r_s**2)),
        ("hernquist", lambda p: G * p.M / p.a**2),
    ):
        field, p = CASES[name]
        x = jnp.asarray([[1e-9, 0.0, 0.0], [0.0, -1e-9, 0.0]])
        mag = jnp.linalg.norm(field(x, None, p), axis=-1)
        np.testing.assert_allclose(mag, limit(p), rtol=1e-8)


@pytest.mark.parametrize("name", list(ALL))
def test_jit_vmap_and_mapping_args(name) -> None:
    """``jit`` is eager to round-off; ``vmap`` over a batch of parameters is the loop;
    a plain mapping with the same keys is the ``NamedTuple``."""
    field, params = ALL[name]
    x = _points(seed=7)
    eager = field(x, None, params)
    np.testing.assert_allclose(
        jax.jit(field)(x, None, params), eager, rtol=1e-14, atol=0
    )
    batch = jax.tree.map(
        lambda v: jnp.asarray(v) * jnp.asarray([1.0, 1.1, 0.9]), params
    )
    batched = jax.vmap(lambda p: field(x, None, p))(batch)
    for k in range(3):
        one = jax.tree.map(lambda v: v[k], batch)
        np.testing.assert_allclose(batched[k], field(x, None, one), rtol=1e-14)
    as_dict = (
        {k: v._asdict() for k, v in params.items()}
        if isinstance(params, dict)
        else params._asdict()
    )
    assert jnp.array_equal(field(x, None, as_dict), eager)


def test_the_composite_sums_its_components_in_order() -> None:
    """Sum of the components, bit for bit in the order given; the gradient has the
    args' structure; a mapping and keywords combine; no component or a repeat raises."""
    field, args = _galaxy()
    x = _points(seed=8)
    want = (
        CASES["miyamoto_nagai"][0](x, None, args["disc"])
        + CASES["nfw"][0](x, None, args["halo"])
        + CASES["hernquist"][0](x, None, args["bulge"])
    )
    assert jnp.array_equal(field(x, None, args), want)
    grads = jax.grad(lambda a: jnp.sum(field.potential(x, None, a)))(
        jax.tree.map(jnp.asarray, args)
    )
    assert jax.tree.structure(grads) == jax.tree.structure(args)
    mixed = CompositePotential({"disc": MiyamotoNagai(G=G)}, halo=NFW(G=G))
    assert [n for n, _ in mixed.components] == ["disc", "halo"]
    nested = CompositePotential(inner=mixed, bulge=Hernquist(G=G))
    nested_args = {
        "inner": {"disc": args["disc"], "halo": args["halo"]},
        "bulge": args["bulge"],
    }
    np.testing.assert_allclose(
        field(x, None, args), nested(x, None, nested_args), rtol=1e-15
    )
    hash(field)  # static configuration: usable as a jit static argument
    with pytest.raises(ValueError, match="at least one"):
        CompositePotential()
    with pytest.raises(ValueError, match="twice"):
        CompositePotential({"disc": MiyamotoNagai()}, disc=NFW())


def test_dtype_follows_the_positions_and_time_is_ignored() -> None:
    """float32 positions give float32 fields; ``time`` does not enter."""
    field, args = _galaxy()
    x = _points(seed=9).astype(jnp.float32)
    assert field(x, None, args).dtype == jnp.float32
    assert field.potential(x, None, args).dtype == jnp.float32
    assert jnp.array_equal(field(x, 3.0, args), field(x, None, args))
    assert G_KPC_KMS_MSUN == pytest.approx(4.30091727e-6)


def test_drives_a_rollout_with_differentiable_parameters() -> None:
    """As ``leapfrog_kdk_rollout``'s external field: the gradient in every parameter
    matches central differences, and a test particle's energy in the static field is
    conserved to O(dt^2)."""
    field, args = _galaxy()
    rng = np.random.default_rng(10)
    x = jnp.asarray(rng.normal(size=(8, 3)))
    v = jnp.asarray(0.3 * rng.normal(size=(8, 3)))
    m = jnp.full((8,), 1e-3)
    force = MutualDirectSumGravity(softening=0.1)

    def final(theta, dt=0.01, n_steps=20):
        state = initialize_block_state(
            x, v, m, force, external_fn=field, external_args=theta
        )
        return leapfrog_kdk_rollout(
            state, dt, force, n_steps=n_steps, external_fn=field, external_args=theta
        )

    def loss(theta):
        out = final(theta)
        return jnp.sum(out.positions**2) + jnp.sum(out.velocities**2)

    theta = jax.tree.map(jnp.asarray, args)
    grads = jax.jit(jax.grad(loss))(theta)
    leaves, treedef = jax.tree.flatten(theta)
    for i, g in enumerate(jax.tree.leaves(grads)):
        h = 1e-6 * abs(float(leaves[i]))

        def at(d):
            moved = leaves[:i] + [leaves[i] + d] + leaves[i + 1 :]
            return loss(jax.tree.unflatten(treedef, moved))

        fd = (at(h) - at(-h)) / (2 * h)
        assert float(g) == pytest.approx(float(fd), rel=1e-6), i

    # one test particle (zero self-gravity): energy drift ~ dt^2
    def drift(dt):
        state = initialize_block_state(
            x[:1], v[:1], m[:1], force, external_fn=field, external_args=args
        )
        out = leapfrog_kdk_rollout(
            state,
            dt,
            force,
            n_steps=int(round(2.0 / dt)),
            external_fn=field,
            external_args=args,
        )

        def energy(s):
            return (
                0.5 * jnp.sum(s.velocities**2)
                + field.potential(s.positions, None, args)[0]
            )

        return abs(float(energy(out) - energy(state)))

    coarse, fine = drift(0.02), drift(0.01)
    assert fine < 1e-3 and coarse / fine > 3.0


# --- the rotating Long & Murali bar ----------------------------------------------

BAR = LongMuraliBar(G=G)
#: a drifting bar, so every parameter (``omega_b_dot`` included) enters at t != 0
BAR_PARAMS = LongMuraliBarParams(
    omega_b=0.7, omega_b_dot=0.05, M=0.4, a=1.6, q=0.35, phi0=0.3
)
T = 1.7


def _rotate_z(x, angle):
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.asarray(x) @ rot.T


def _needle_by_quadrature(pos, G, M, a, c):
    """The softened needle in its own frame, by Gauss-Legendre over the rod: ``Phi``
    and ``-grad Phi`` of ``-G (M / 2a) int_{-a}^{a} dx' / sqrt((x - x')^2 + s^2)``,
    ``s^2 = y^2 + z^2 + c^2`` -- independent of the closed form."""
    nodes, weights = np.polynomial.legendre.leggauss(400)
    xp = a * nodes
    dx = pos[:, :1] - xp[None, :]
    s2 = np.sum(pos[:, 1:] ** 2, axis=1, keepdims=True) + c * c
    d = np.sqrt(dx * dx + s2)
    lam = G * M / (2 * a) * a  # line density times the node scaling
    phi = -lam * np.sum(weights / d, axis=1)
    d3 = d**3
    acc = -lam * np.stack(
        [
            np.sum(weights * dx / d3, axis=1),
            pos[:, 1] * np.sum(weights / d3, axis=1),
            pos[:, 2] * np.sum(weights / d3, axis=1),
        ],
        axis=1,
    )
    return acc, phi


def test_bar_matches_the_needle_by_quadrature() -> None:
    """In the bar's frame (rotated by :func:`bar_angle` at ``t``) the closed form is
    the Plummer-softened uniform rod, potential and force, by quadrature."""
    p = BAR_PARAMS
    x = np.asarray(_points(seed=11))
    angle = float(bar_angle(T, p))
    assert angle == pytest.approx(p.phi0 + p.omega_b * T + 0.5 * p.omega_b_dot * T**2)
    acc_b, phi = _needle_by_quadrature(_rotate_z(x, -angle), G, p.M, p.a, p.q * p.a)
    np.testing.assert_allclose(BAR.potential(jnp.asarray(x), T, p), phi, rtol=1e-12)
    acc = np.asarray(BAR(jnp.asarray(x), T, p))
    scale = np.linalg.norm(acc, axis=1, keepdims=True)
    assert np.max(np.abs(acc - _rotate_z(acc_b, angle)) / scale) < 1e-11


def test_bar_acceleration_is_minus_the_potentials_gradient() -> None:
    """``acc == -grad Phi`` by ``jax.grad``, float64, at a time the bar has turned."""
    x = _points(seed=12)
    grad = jax.grad(lambda q: jnp.sum(BAR.potential(q, T, BAR_PARAMS)))(x)
    acc = BAR(x, T, BAR_PARAMS)
    scale = jnp.linalg.norm(acc, axis=-1, keepdims=True)
    assert float(jnp.max(jnp.abs(acc + grad) / scale)) < 1e-12


def test_the_bar_rotates_rigidly_and_needs_the_time() -> None:
    """Turning the positions with the bar turns the field with them; the far field
    is ``-G M / r``; ``time=None`` raises (a rotating bar has no static default)."""
    x = np.asarray(_points(seed=13))
    t0 = BAR_PARAMS._replace(phi0=0.0, omega_b=0.0, omega_b_dot=0.0)
    turned = float(bar_angle(T, BAR_PARAMS))
    np.testing.assert_allclose(
        BAR(jnp.asarray(_rotate_z(x, turned)), T, BAR_PARAMS),
        _rotate_z(np.asarray(BAR(jnp.asarray(x), 0.0, t0)), turned),
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        BAR.potential(jnp.asarray(_rotate_z(x, turned)), T, BAR_PARAMS),
        BAR.potential(jnp.asarray(x), 0.0, t0),
        rtol=1e-13,
    )
    assert not jnp.allclose(
        BAR(jnp.asarray(x), 0.0, BAR_PARAMS), BAR(jnp.asarray(x), T, BAR_PARAMS)
    )
    far = jnp.asarray([[1e3, 0.0, 0.0], [0.0, 1e3, 0.0], [0.0, 0.0, -1e3]])
    np.testing.assert_allclose(  # quadrupole correction ~ (a / r)^2 ~ 3e-6
        BAR.potential(far, T, BAR_PARAMS), -G * BAR_PARAMS.M / 1e3, rtol=1e-5
    )
    with pytest.raises(ValueError, match="needs the time"):
        BAR(jnp.asarray(x), None, BAR_PARAMS)
    with pytest.raises(ValueError, match="needs the time"):
        BAR.potential(jnp.asarray(x), None, BAR_PARAMS)


def test_bar_parameter_gradients_match_central_differences() -> None:
    """d/d(each of the six parameters) of a loss over field and potential, float64.

    Measured |AD - FD| / |AD| against the step: it falls as h^2 down to <= 1e-8 at
    ``h = 1e-5 max(|v|, 1)`` (worst: ``omega_b`` 3.8e-9, ``phi0`` 2.5e-9), then
    round-off grows it again (~1e-7 at 1e-7, ~1e-6 at 1e-8). Hence that h and
    ``rel=1e-7``."""
    x = _points(seed=5)
    rng = np.random.default_rng(6)
    w = jnp.asarray(rng.normal(size=x.shape))
    u = jnp.asarray(rng.normal(size=x.shape[0]))

    def loss(p):
        return jnp.sum(w * BAR(x, T, p)) + jnp.sum(u * BAR.potential(x, T, p))

    grads = jax.grad(loss)(jax.tree.map(jnp.asarray, BAR_PARAMS))
    leaves, treedef = jax.tree.flatten(BAR_PARAMS)
    for i, (value, g) in enumerate(zip(leaves, jax.tree.leaves(grads))):
        h = 1e-5 * max(abs(value), 1.0)

        def at(v):
            return loss(jax.tree.unflatten(treedef, leaves[:i] + [v] + leaves[i + 1 :]))

        fd = (at(value + h) - at(value - h)) / (2 * h)
        assert float(g) == pytest.approx(float(fd), rel=1e-7), BAR_PARAMS._fields[i]


def test_the_bar_is_finite_at_the_centre() -> None:
    """At the origin: zero force, ``Phi = -G M / (2a) ln((T + a) / (T - a))`` with
    ``T = a sqrt(1 + q^2)``, and finite gradients in positions and every parameter."""
    x = jnp.zeros((2, 3)).at[1].set(jnp.asarray([0.3, -0.2, 0.1]))
    acc = BAR(x, T, BAR_PARAMS)
    phi = BAR.potential(x, T, BAR_PARAMS)
    assert jnp.array_equal(acc[0], jnp.zeros(3))
    p = BAR_PARAMS
    t_c = p.a * np.sqrt(1 + p.q**2)
    centre = -G * p.M / (2 * p.a) * np.log((t_c + p.a) / (t_c - p.a))
    assert float(phi[0]) == pytest.approx(centre, rel=1e-14)

    def loss(q, prm):
        return jnp.sum(BAR(q, T, prm) ** 2) + jnp.sum(BAR.potential(q, T, prm))

    gx, gp = jax.grad(loss, argnums=(0, 1))(x, jax.tree.map(jnp.asarray, BAR_PARAMS))
    assert jnp.all(jnp.isfinite(gx))
    assert all(bool(jnp.isfinite(g)) for g in jax.tree.leaves(gp))


def test_the_bar_composes_jits_vmaps_and_follows_the_dtype() -> None:
    """In a :class:`CompositePotential` the bar is summed like any component and gets
    the time; jit, vmap over parameters, mapping args and float32 all work."""
    galaxy, args = _galaxy()
    barred = CompositePotential(galaxy=galaxy, bar=BAR)
    barred_args = {"galaxy": args, "bar": BAR_PARAMS}
    x = _points(seed=14)
    want = galaxy(x, T, args) + BAR(x, T, BAR_PARAMS)
    assert jnp.array_equal(barred(x, T, barred_args), want)
    np.testing.assert_allclose(
        barred.potential(x, T, barred_args),
        galaxy.potential(x, T, args) + BAR.potential(x, T, BAR_PARAMS),
        rtol=1e-15,
    )
    grads = jax.grad(lambda a: jnp.sum(barred.potential(x, T, a)))(
        jax.tree.map(jnp.asarray, barred_args)
    )
    assert jax.tree.structure(grads) == jax.tree.structure(barred_args)

    eager = BAR(x, T, BAR_PARAMS)
    np.testing.assert_allclose(jax.jit(BAR)(x, T, BAR_PARAMS), eager, rtol=1e-13)
    batch = jax.tree.map(
        lambda v: jnp.asarray(v) * jnp.asarray([1.0, 1.1, 0.9]), BAR_PARAMS
    )
    batched = jax.vmap(lambda p: BAR(x, T, p))(batch)
    for k in range(3):
        one = jax.tree.map(lambda v: v[k], batch)
        np.testing.assert_allclose(batched[k], BAR(x, T, one), rtol=1e-14)
    assert jnp.array_equal(BAR(x, T, BAR_PARAMS._asdict()), eager)
    x32 = x.astype(jnp.float32)
    assert BAR(x32, jnp.float32(T), BAR_PARAMS).dtype == jnp.float32
    assert BAR.potential(x32, T, BAR_PARAMS).dtype == jnp.float32
    hash(BAR)


def _barred_galaxy():
    """A Hernquist bulge, a Miyamoto-Nagai disc and a steady bar, in code units."""
    field = CompositePotential(
        bulge=Hernquist(), disc=MiyamotoNagai(), bar=LongMuraliBar()
    )
    args = {
        "bulge": HernquistParams(M=0.3, a=0.3),
        "disc": MiyamotoNagaiParams(M=1.0, a=2.0, b=0.3),
        "bar": LongMuraliBarParams(
            omega_b=0.25, omega_b_dot=0.0, M=0.2, a=1.5, q=0.3, phi0=0.4
        ),
    }
    return field, args


def _test_particles():
    """Three near-circular orbits in the barred galaxy, slightly inclined."""
    pos = jnp.asarray([[1.0, 0.2, 0.05], [-2.5, 0.5, -0.1], [0.3, 3.5, 0.2]])
    r = jnp.linalg.norm(pos[:, :2], axis=-1)
    v_c = jnp.sqrt(r / (r + 0.3) ** 2 * 0.3 + r**2 / (r**2 + 2.3**2) ** 1.5)
    tangential = jnp.stack([-pos[:, 1], pos[:, 0], jnp.zeros(3)], axis=-1)
    vel = 0.9 * v_c[:, None] * tangential / r[:, None] + jnp.asarray([0, 0, 0.03])
    return pos, vel


def test_the_jacobi_energy_is_conserved_in_a_steady_bar() -> None:
    """Test particles in bulge + disc + steady bar, integrated by
    ``leapfrog_kdk_rollout`` with a time leaf: ``E_J = E - Omega_b L_z`` drifts as
    dt^2 and is small, while ``E`` itself changes by far more (the bar does work).

    Measured over t = 40 (~4 bar periods): max |dE_J| 8.0e-6, 2.0e-6, 5.0e-7 at
    dt = 0.02, 0.01, 0.005 (ratio 4.0 per halving), against |dE| = 0.153."""
    field, args = _barred_galaxy()
    omega_b = args["bar"].omega_b
    pos, vel = _test_particles()
    m = jnp.full((3,), 1e-12)
    force = MutualDirectSumGravity(softening=0.1)

    def energies(s):
        phi = field.potential(s.positions, s.time, args)
        e = 0.5 * jnp.sum(s.velocities**2, axis=-1) + phi
        l_z = (
            s.positions[:, 0] * s.velocities[:, 1]
            - s.positions[:, 1] * s.velocities[:, 0]
        )
        return np.asarray(e), np.asarray(e - omega_b * l_z)

    def run(dt, t_end=40.0):
        state = initialize_block_state(
            pos, vel, m, force, external_fn=field, external_args=args, time=0.0
        )
        out = leapfrog_kdk_rollout(
            state,
            dt,
            force,
            n_steps=int(round(t_end / dt)),
            external_fn=field,
            external_args=args,
        )
        assert float(out.time) == pytest.approx(t_end)
        (e0, ej0), (e1, ej1) = energies(state), energies(out)
        return np.max(np.abs(e1 - e0)), np.max(np.abs(ej1 - ej0))

    de_coarse, dj_coarse = run(0.02)
    de_fine, dj_fine = run(0.01)
    assert dj_fine < 4e-6 and 3.5 < dj_coarse / dj_fine < 4.5
    assert de_fine > 1e3 * dj_fine  # E alone is not conserved: the bar rotates


def test_a_barred_rollout_is_differentiable_in_the_bar_parameters() -> None:
    """Through ``leapfrog_kdk_rollout`` with a time leaf and a drifting bar, the
    gradient in each of the bar's six parameters matches central differences.

    Measured |AD - FD| / |AD|: h^2 truncation down to <= 3.2e-9 (``omega_b_dot``) at
    ``h = 1e-5 max(|v|, 1)``, round-off above it from 1e-6; hence ``rel=1e-7``."""
    field, args = _barred_galaxy()
    args = dict(args, bar=args["bar"]._replace(omega_b_dot=0.01))
    pos, vel = _test_particles()
    m = jnp.full((3,), 1e-12)
    force = MutualDirectSumGravity(softening=0.1)

    def loss(bar):
        theta = dict(args, bar=bar)
        state = initialize_block_state(
            pos, vel, m, force, external_fn=field, external_args=theta, time=0.0
        )
        out = leapfrog_kdk_rollout(
            state, 0.05, force, n_steps=60, external_fn=field, external_args=theta
        )
        return jnp.sum(out.positions**2) + jnp.sum(out.velocities**2)

    bar = jax.tree.map(jnp.asarray, args["bar"])
    grads = jax.jit(jax.grad(loss))(bar)
    leaves, treedef = jax.tree.flatten(bar)
    for i, g in enumerate(jax.tree.leaves(grads)):
        h = 1e-5 * max(abs(float(leaves[i])), 1.0)

        def at(d):
            moved = leaves[:i] + [leaves[i] + d] + leaves[i + 1 :]
            return loss(jax.tree.unflatten(treedef, moved))

        fd = (at(h) - at(-h)) / (2 * h)
        assert float(g) == pytest.approx(float(fd), rel=1e-7), bar._fields[i]
