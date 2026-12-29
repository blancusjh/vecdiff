"""Maxwell reference for smooth dielectric surfaces of revolution.

By the method of fundamental solutions. The light on each side of a surface is
radiated by rings of electric dipoles placed a short distance beyond it, on
the other side, and the ring currents follow from the continuity of the
tangential E and H on the surface by least squares. No Fresnel coefficient,
ray or tangent plane enters. Each azimuthal order exp(i m phi) of the light is
solved on its own, so the light may be oblique or off the axis.

``solve_path`` takes one interface at a time. The rings of the light refracted
(or reflected) by one interface radiate in unbounded medium, so they are the
incident field of the next one: the sequence is the wave that met each surface
once, in the order given. When the surfaces are the two halves of a sphere it
is a Debye term. That is the light ``propagation.Propagator`` and
``alternatives.WavePropagator`` compute, without the internal reflections and
the rim that a closed body adds. An interface is cut at ``aperture``, a radius
beyond which the light must be negligible; ``PathSolution.edge`` reports what
reaches it.

``solve_body`` takes a whole closed lens, rim included, and gives the total
field: the light of every path, that which passes beside the lens, and what
the rim scatters.

Fields are harmonics: arrays (orders, 6, points) of the coefficients of
exp(i m phi) in (E_rho, E_phi, E_z, Z0 H_rho, Z0 H_phi, Z0 H_z), for
m = -M..M.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import brentq
from vecdiff._backend import on_cpu
from vecdiff.media.medium import Z0
from vecdiff.sampling import PointGrid
from vecdiff.system import Reflection

_DIGITS = 25.0  # exp(-25) = 1e-11, truncation of the azimuthal sums
_BYTES = 2**30  # ring fields held at once
# Signs of (E_rho, E_phi, E_z, H_rho, H_phi, H_z) and of the dipole directions
# (rho, phi, z) under the mirror y -> -y, which takes order m to -m.
_MIRROR = np.array([1, -1, 1, -1, 1, -1])
_MIRROR_DIPOLE = np.array([1, -1, 1])


def ring_fields(rho, z, ring_rho, ring_z, index, wavelength0=1.0, orders=(1,)):
    """Fields at (rho, z) of unit dipole rings, (orders, 6, 3, points, rings).

    Axis 2 is the dipole direction (rho, phi, z) of the ring, whose moment
    varies as exp(i m phi) for the consecutive orders m >= 0. The azimuthal
    integrals are trapezoidal sums, which converge geometrically off the ring
    (native/rings.f90).
    """
    from vecdiff_validation import _reference_core

    out = _reference_core.ring_fields(
        len(orders),
        orders[0],
        *(np.asarray(v, float).ravel() for v in (rho, z, ring_rho, ring_z)),
        2 * np.pi / wavelength0,
        index,
        _DIGITS,
    )
    return np.moveaxis(out, -1, 0)


def _batches(top, points, rings):
    """Consecutive orders 0..top in groups whose ring fields fit in memory."""
    size = max(1, int(_BYTES / (18 * 16 * points * rings)))
    return [range(m, min(m + size, top + 1)) for m in range(0, top + 1, size)]


@dataclass(frozen=True)
class Rings:
    """Dipole rings radiating in unbounded medium: the light of one region."""

    rho: np.ndarray
    z: np.ndarray
    moments: np.ndarray  # (orders, 3, rings)
    index: float
    wavelength0: float

    @property
    def top(self):
        return len(self.moments) // 2

    def harmonics(self, rho, z):
        rho, z = np.asarray(rho, float).ravel(), np.asarray(z, float).ravel()
        out = np.zeros((2 * self.top + 1, 6, len(rho)), complex)
        rows = max(1, int(_BYTES / (18 * 16 * len(self.rho))))
        for i in range(0, len(rho), rows):
            part = slice(i, i + rows)
            for orders in _batches(self.top, len(rho[part]), len(self.rho)):
                fields = ring_fields(
                    rho[part],
                    z[part],
                    self.rho,
                    self.z,
                    self.index,
                    self.wavelength0,
                    orders,
                )
                for m, field in zip(orders, fields):
                    for sign in (1, -1) if m else (1,):
                        moments = self.moments[self.top + sign * m]
                        if not np.any(moments):
                            continue
                        if sign < 0:
                            moments = _MIRROR_DIPOLE[:, None] * moments
                        value = np.einsum("fdpr,dr->fp", field, moments)
                        if sign < 0:
                            value = _MIRROR[:, None] * value
                        out[self.top + sign * m][:, part] = value
        return out


@on_cpu
def harmonics(source, rho, z, top, **options):
    """Orders -top..top of light at (rho, z), from its fields around circles.

    ``source`` is anything with ``evaluate`` or ``field`` (a beam, a Solution,
    an exact reference); ``options`` go to it. Orders beyond ``top`` must be
    negligible.
    """
    rho, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
    count = 2 * top + 4
    phi = 2 * np.pi * np.arange(count) / count
    c, s = np.cos(phi)[:, None], np.sin(phi)[:, None]
    points = np.stack(np.broadcast_arrays(rho * c, rho * s, z), -1)
    field = getattr(source, "field", None) or source.evaluate
    field = field(PointGrid(points), **options)
    out = []
    for v in (field.electric.values, Z0 * field.magnetic):
        out += [v[..., 0] * c + v[..., 1] * s, v[..., 1] * c - v[..., 0] * s, v[..., 2]]
    out = np.fft.fft(np.array(out), axis=1) / count
    return np.moveaxis(out[:, np.arange(-top, top + 1)], 1, 0)


@dataclass(frozen=True)
class PathSolution:
    """The light each interface sends out, and how well it was solved.

    ``outgoing`` is the light that follows the path, one entry per element:
    ``transmitted`` at a Refraction and ``reflected`` at a Reflection.

    ``residual`` is the relative L2 jump left in the tangential E and Z0 H of
    each interface, at points between those that were fitted; ``edge`` the
    largest field at the aperture relative to the largest on the interface.
    """

    transmitted: tuple[Rings, ...]
    reflected: tuple[Rings, ...]
    outgoing: tuple[Rings, ...]
    residual: tuple[float, ...]
    edge: tuple[float, ...]

    def harmonics(self, rho, z):
        """The light that leaves the last interface."""
        return self.outgoing[-1].harmonics(rho, z)


@dataclass(frozen=True)
class BodySolution:
    """The total field of a closed body: the light ``scattered`` outside, to be
    added to the incident one, and the light ``inside``."""

    scattered: Rings
    inside: Rings
    residual: float

    def harmonics(self, rho, z):
        """The scattered light, at points outside the body."""
        return self.scattered.harmonics(rho, z)


def _spread(arc, spacing, density):
    """Arc lengths, half a step off both ends, ``density`` to each spacing."""
    steps = np.concatenate(
        ([0], np.cumsum(np.diff(arc) * (1 / spacing[1:] + 1 / spacing[:-1]) / 2))
    )
    count = int(np.ceil(steps[-1] * density))
    return np.interp((np.arange(count) + 0.5) * steps[-1] / count, steps, arc)


@dataclass(frozen=True)
class _Curve:
    """A meridian: points and normals by arc length, and the ring spacing there."""

    arc: np.ndarray
    at: object  # arc lengths -> (rho, z, normal_rho, normal_z)
    spacing: np.ndarray

    def nodes(self, density=1.0):
        return self.at(_spread(self.arc, self.spacing, density))

    def rings(self, side, offset):
        s = _spread(self.arc, self.spacing, 1.0)
        step = np.interp(s, self.arc, self.spacing)
        rho, z, nr, nz = self.at(s)
        a, b = rho + side * offset * step * nr, z + side * offset * step * nz
        keep = a > 0.25 * step
        return a[keep], b[keep], nr[keep], nz[keep]


def _meridian(surface, rho):
    xy = np.stack((rho, 0 * rho), -1)
    points, normals = surface.points(xy), surface.normals(xy)
    return points[:, 0], points[:, 2], normals[:, 0], normals[:, 2]


def _arc(rho, z):
    return np.concatenate(([0], np.cumsum(np.hypot(np.diff(rho), np.diff(z)))))


def _upright(surface):
    origin = np.asarray(surface.frame.origin)
    if np.any(origin[:2]) or not np.allclose(surface.frame.basis, np.eye(3)):
        raise ValueError("surfaces must be coaxial with z and upright")


def _face(surface, aperture, spacing):
    """The meridian of a face from the axis out to ``aperture``."""
    _upright(surface)
    fine = np.linspace(0, aperture, 8001)
    arc = _arc(*_meridian(surface, fine)[:2])
    return _Curve(
        arc,
        lambda s: _meridian(surface, np.interp(s, arc, fine)),
        np.full(len(arc), spacing),
    )


def lens_contour(front, back, rim, fillet, spacing, offset):
    """The closed meridian of a lens: two faces, a cylinder of radius ``rim`` and
    round edges of radius ``fillet`` tangent to both, normals outward.

    The spacing narrows toward the edges, so that rings inside stay well within
    the fillet's own centre of curvature.
    """
    pieces = []
    for surface, side in ((front, -1), (back, 1)):
        _upright(surface)

        def centre(rho, surface=surface, side=side):
            r, z, nr, nz = (v[0] for v in _meridian(surface, np.array([rho])))
            return r - side * fillet * nr, z - side * fillet * nz

        join = brentq(
            lambda rho, c=centre: c(rho)[0] - (rim - fillet), rim - 3 * fillet, rim
        )
        fine = np.linspace(0, join, 8001)
        r, z, nr, nz = _meridian(surface, fine)
        face = np.array([r, z, side * nr, side * nz])
        start = np.arctan2(face[3, -1], face[2, -1])
        angle = np.linspace(start, 0, 401)[1:]
        cr, cz = centre(join)
        n = np.array([np.cos(angle), np.sin(angle)])
        edge = np.concatenate((np.array([[cr], [cz]]) + fillet * n, n))
        pieces.append((face, edge))
    (face0, edge0), (face1, edge1) = pieces
    if edge1[1, -1] <= edge0[1, -1]:
        raise ValueError("the faces and fillets leave no rim")
    z = np.linspace(edge0[1, -1], edge1[1, -1], 2001)[1:-1]
    wall = np.array([rim + 0 * z, z, 1 + 0 * z, 0 * z])
    curve = np.concatenate((face0, edge0, wall, edge1[:, ::-1], face1[:, ::-1]), axis=1)
    arc = _arc(*curve[:2])
    fine = min(spacing, 0.6 * fillet / offset)
    distance = np.full(len(arc), np.inf)
    first = face0.shape[1]
    second = first + edge0.shape[1] + wall.shape[1]
    for a, b in ((first, first + 400), (second, second + 400)):
        away = np.maximum(np.maximum(arc[a] - arc, arc - arc[b - 1]), 0)
        distance = np.minimum(distance, away)
    keep = np.concatenate(([True], np.diff(arc) > 0))

    def at(s):
        r, h, nr, nz = (np.interp(s, arc[keep], row[keep]) for row in curve)
        size = np.hypot(nr, nz)
        return r, h, nr / size, nz / size

    return _Curve(arc, at, np.minimum(spacing, fine + 0.1 * distance))


def _tangential(fields, nr, nz):
    """(E_t, E_phi, H_t, H_phi) with t = (nz, -nr) in (rho, z)."""
    e, h = fields[:3], fields[3:]
    return np.array([e[0] * nz - e[2] * nr, e[1], h[0] * nz - h[2] * nr, h[1]])


def _solve(curve, sides, indices, light, top, wavelength, offset, oversampling, cutoff):
    """Rings of the light in each of two media, given the ``light`` that arrives.

    ``sides`` place the rings of the first (which adds to the incident light)
    and of the second medium along the normals. Returns both and the residual.
    """
    rings = [(*curve.rings(side, offset), index) for side, index in zip(sides, indices)]
    fit, check = curve.nodes(oversampling), curve.nodes(1 / 1.37)
    given = [light(*points[:2]) for points in (fit, check)]
    moments = [np.zeros((2 * top + 1, 3, len(r[0])), complex) for r in rings]
    left = 0.0
    signs = _MIRROR[[0, 1, 3, 4]]  # of the four tangential components

    def blocks(points, orders):
        rho, z, nr, nz = points
        out = []
        for (a, b, tr, tz, index), sign in zip(rings, (-1, 1)):
            fields = ring_fields(rho, z, a, b, index, wavelength, orders)
            along = fields[:, :, 0] * tz - fields[:, :, 2] * tr
            pair = np.concatenate((along, fields[:, :, 1]), axis=-1)
            out.append([sign * _tangential(f, nr[:, None], nz[:, None]) for f in pair])
        return [np.concatenate(pair, axis=-1) for pair in zip(*out)]

    total = sum(np.sum(np.abs(v) ** 2) for v in given)
    for orders in _batches(top, len(fit[0]), 2 * len(rings[0][0])):
        systems = [blocks(points, orders) for points in (fit, check)]
        for row, m in enumerate(orders):
            for sign in (1, -1) if m else (1,):
                # Order -m is order m of the light mirrored in y.
                rhs = []
                for points, fields in zip((fit, check), given):
                    value = _tangential(fields[top + sign * m], *points[2:])
                    if sign < 0:
                        value = signs[:, None] * value
                    rhs.append((value * np.sqrt(points[0])).ravel())
                # A dark order needs no rings.
                if np.linalg.norm(rhs[0]) ** 2 < 1e-24 * total:
                    continue
                matrices = [
                    (s[row] * np.sqrt(points[0])[:, None]).reshape(-1, s[row].shape[-1])
                    for s, points in zip(systems, (fit, check))
                ]
                scale = np.linalg.norm(matrices[0], axis=0)
                scale = np.where(scale > 1e-150, scale, np.inf)
                x = (
                    lstsq(
                        matrices[0] / scale,
                        rhs[0],
                        cond=cutoff,
                        lapack_driver="gelsy",
                    )[0]
                    / scale
                )
                left += np.linalg.norm(matrices[1] @ x - rhs[1]) ** 2
                start = 0
                for moment, (a, _, tr, tz, _) in zip(moments, rings):
                    n = len(a)
                    along, around = x[start : start + n], x[start + n : start + 2 * n]
                    value = np.array([along * tz, around, -along * tr])
                    if sign < 0:
                        value = _MIRROR_DIPOLE[:, None] * value
                    moment[top + sign * m] = value
                    start += 2 * n
    weight = np.sqrt(check[0])
    size = sum(
        np.linalg.norm(_tangential(v, *check[2:]) * weight) ** 2 for v in given[1]
    )
    parts = [
        Rings(a, b, moment, index, wavelength)
        for moment, (a, b, _, _, index) in zip(moments, rings)
    ]
    return *parts, float(np.sqrt(left / size))


@on_cpu
def solve_path(
    incident,
    elements,
    apertures,
    *,
    orders=1,
    per_wavelength=3.0,
    offset=5.0,
    oversampling=2.0,
    cutoff=1e-13,
):
    """Carry ``incident`` through ``elements``, which share the z axis.

    They are Refractions, and Reflections with a medium ``behind``, in the
    order the light meets them; surfaces are given with their normal along +z.
    ``orders`` is the largest azimuthal order of the light: 1 for linearly
    polarized light along the axis, about k sin(tilt) times the lit radius more
    for oblique light.

    ``per_wavelength`` rings per wavelength of the denser medium stand
    ``offset`` ring spacings off the interface. Refine both, and enlarge
    ``orders`` and ``apertures`` (one radius per element), to establish
    convergence.
    """
    wavelength = incident.wavelength0

    def light(rho, z):
        return harmonics(incident, rho, z, orders)

    transmitted, reflected, outgoing, residuals, edges = [], [], [], [], []
    travel = 1  # +1 along the normals, -1 against them
    for element, aperture in zip(elements, apertures, strict=True):
        turns = isinstance(element, Reflection)
        if turns and element.behind is None:
            raise ValueError("an ideal mirror has no interface to solve")
        media = (
            (element.medium, element.behind)
            if turns
            else (element.before, element.after)
        )
        n1, n2 = (getattr(m, "material", m).n for m in media)
        curve = _face(
            element.surface, aperture, wavelength / max(n1, n2) / per_wavelength
        )
        # The reflected light is radiated from beyond the interface, and the
        # refracted light from the side the light arrives from.
        back, forward, residual = _solve(
            curve,
            (travel, -travel),
            (n1, n2),
            light,
            orders,
            wavelength,
            offset,
            oversampling,
            cutoff,
        )
        size = np.sqrt(
            np.sum(np.abs(light(*curve.nodes()[:2])[:, :3]) ** 2, axis=(0, 1))
        )
        transmitted.append(forward)
        reflected.append(back)
        residuals.append(residual)
        edges.append(float(size[-1] / size.max()))
        outgoing.append(back if turns else forward)
        light = outgoing[-1].harmonics
        travel = -travel if turns else travel
    return PathSolution(
        tuple(transmitted),
        tuple(reflected),
        tuple(outgoing),
        tuple(residuals),
        tuple(edges),
    )


@on_cpu
def solve_body(
    incident,
    front,
    back,
    rim,
    interior,
    *,
    fillet=0.5,
    orders=1,
    per_wavelength=3.0,
    offset=5.0,
    oversampling=2.0,
    cutoff=1e-13,
):
    """The total field of the lens between ``front`` and ``back``, cut at ``rim``.

    Its two edges are rounded with radius ``fillet``, in units of length; shrink
    it to approach a sharp edge.
    """
    wavelength = incident.wavelength0
    n1 = incident.region.material.n
    n2 = getattr(interior, "material", interior).n
    spacing = wavelength / max(n1, n2) / per_wavelength
    scattered, inside, residual = _solve(
        lens_contour(front, back, rim, fillet, spacing, offset),
        (-1, 1),
        (n1, n2),
        lambda rho, z: harmonics(incident, rho, z, orders),
        orders,
        wavelength,
        offset,
        oversampling,
        cutoff,
    )
    return BodySolution(scattered, inside, residual)


def relative(actual, reference, rho):
    """Relative L2 difference of E and of H over a disc sampled at radii ``rho``."""
    weight = np.sqrt(rho)

    def norm(v):
        return np.linalg.norm(v * weight)

    return tuple(
        float(norm(actual[:, s] - reference[:, s]) / norm(reference[:, s]))
        for s in (slice(0, 3), slice(3, 6))
    )
