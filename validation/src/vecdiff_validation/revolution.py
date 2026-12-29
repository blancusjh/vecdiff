"""Maxwell reference for smooth dielectric surfaces of revolution.

One interface at a time, by the method of fundamental solutions. The light on
each side of an interface is radiated by rings of electric dipoles placed a
short distance beyond it, on the other side, and the ring currents follow from
the continuity of the tangential E and H on the interface by least squares.
No Fresnel coefficient, ray or tangent plane enters.

The rings of the light refracted (or reflected) by one interface radiate in
unbounded medium, so they are the incident field of the next one: the sequence
is the wave that met each surface once, in the order given. When the surfaces
are the two halves of a sphere it is a Debye term. That is the light ``propagation.Propagator`` and
``alternatives.WavePropagator`` compute, without the internal reflections and
the rim that a closed-body solver adds.

An interface is cut at ``aperture``, a radius beyond which the light must be
negligible; ``RevolutionSolution.edge`` reports what reaches it. The light is
a linearly polarized beam along the common axis, for which azimuthal orders
+1 and -1 suffice and are mirror images: one meridian is solved.

Fields are ordered (E_rho, E_phi, E_z, Z0 H_rho, Z0 H_phi, Z0 H_z); each is
the coefficient of exp(i phi).
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lstsq
from vecdiff._backend import cpu_reference, on_cpu
from vecdiff.media.medium import Z0
from vecdiff.sampling import PointGrid
from vecdiff.system import Reflection

_DIGITS = 25.0  # exp(-25) = 1e-11, truncation of the azimuthal sums


def ring_fields(rho, z, ring_rho, ring_z, index, wavelength0=1.0):
    """Fields at (rho, z) of unit dipole rings, shape (6, 3, points, rings).

    Axis 1 is the dipole direction (rho, phi, z) of the ring, whose moment
    varies as exp(i phi). The azimuthal integrals are trapezoidal sums, which
    converge geometrically off the ring (native/rings.f90).
    """
    from vecdiff_validation import _reference_core

    return _reference_core.ring_fields(
        *(np.asarray(v, float).ravel() for v in (rho, z, ring_rho, ring_z)),
        2 * np.pi / wavelength0,
        index,
        _DIGITS,
    )


@cpu_reference
@dataclass(frozen=True)
class Rings:
    """Dipole rings radiating in unbounded medium: the light of one region."""

    rho: np.ndarray
    z: np.ndarray
    moments: np.ndarray  # (3, rings)
    index: float
    wavelength0: float

    def order(self, rho, z):
        out = []
        size = max(1, 2_000_000 // max(1, len(self.rho)))
        rho, z = np.asarray(rho, float).ravel(), np.asarray(z, float).ravel()
        for i in range(0, len(rho), size):
            fields = ring_fields(
                rho[i : i + size],
                z[i : i + size],
                self.rho,
                self.z,
                self.index,
                self.wavelength0,
            )
            out.append(np.einsum("fdpr,dr->fp", fields, self.moments))
        return np.concatenate(out, axis=1)


def meridian_points(rho, z):
    """Points of the half planes phi = 0 and phi = 90 degrees, shape (2, n, 3)."""
    rho, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
    zero = np.zeros_like(rho)
    return np.stack((np.stack((rho, zero, z), -1), np.stack((zero, rho, z), -1)))


@on_cpu
def meridian_order(source, rho, z, **options):
    """Order +1 of light polarized along x, from its fields at two azimuths.

    ``source`` is anything with ``evaluate`` or ``field`` (a beam, a Solution,
    an exact reference); ``options`` go to it.
    """
    points = PointGrid(meridian_points(rho, z))
    field = getattr(source, "field", None) or source.evaluate
    field = field(points, **options)
    e, h = field.electric.values, Z0 * field.magnetic
    return np.array(
        [
            e[0, :, 0] / 2,
            -e[1, :, 0] / 2j,
            e[0, :, 2] / 2,
            h[1, :, 1] / 2j,
            h[0, :, 1] / 2,
            h[1, :, 2] / 2j,
        ]
    )


@cpu_reference
@dataclass(frozen=True)
class RevolutionSolution:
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

    def order(self, rho, z):
        """Fields of the light that leaves the last interface."""
        return self.outgoing[-1].order(rho, z)


def _chart(surface, aperture, spacing):
    """Radii at equal arc length on the meridian, half a step off the axis."""
    fine = np.linspace(0, aperture, 4001)
    slope = surface.gradient(np.stack((fine, 0 * fine), -1))[:, 0]
    speed = np.sqrt(1 + slope**2)
    arc = np.concatenate(([0], np.cumsum((speed[1:] + speed[:-1]) / 2 * np.diff(fine))))
    count = int(np.ceil(arc[-1] / spacing))
    return np.interp((np.arange(count) + 0.5) * arc[-1] / count, arc, fine)


def _meridian(surface, rho):
    xy = np.stack((rho, 0 * rho), -1)
    points, normals = surface.points(xy), surface.normals(xy)
    return points[:, 0], points[:, 2], normals[:, 0], normals[:, 2]


def _tangential(fields, nr, nz):
    """(E_t, E_phi, H_t, H_phi) with t = (nz, -nr) in (rho, z)."""
    e, h = fields[:3], fields[3:]
    return np.array([e[0] * nz - e[2] * nr, e[1], h[0] * nz - h[2] * nr, h[1]])


@on_cpu
def solve_path(
    incident,
    elements,
    apertures,
    *,
    per_wavelength=4.0,
    offset=4.0,
    oversampling=2.0,
    cutoff=1e-13,
):
    """Carry ``incident`` through ``elements``, which share its z axis.

    They are Refractions, and Reflections with a medium ``behind``, in the
    order the light meets them; surfaces are given with their normal along +z.

    ``per_wavelength`` rings per wavelength of the denser medium stand
    ``offset`` ring spacings off the interface. Refine both, and enlarge
    ``apertures`` (one radius per element), to establish convergence.
    """
    wavelength = incident.wavelength0

    def light(rho, z):
        return meridian_order(incident, rho, z)

    transmitted, reflected, outgoing, residuals, edges = [], [], [], [], []
    travel = 1  # +1 along the normals, -1 against them
    for element, aperture in zip(elements, apertures, strict=True):
        surface = element.surface
        origin = np.asarray(surface.frame.origin)
        if np.any(origin[:2]) or not np.allclose(surface.frame.basis, np.eye(3)):
            raise ValueError("surfaces must be coaxial with z and upright")
        turns = isinstance(element, Reflection)
        if turns and element.behind is None:
            raise ValueError("an ideal mirror has no interface to solve")
        media = (
            (element.medium, element.behind)
            if turns
            else (element.before, element.after)
        )
        n1, n2 = (getattr(m, "material", m).n for m in media)
        spacing = wavelength / max(n1, n2) / per_wavelength
        rho, z, nr, nz = _meridian(surface, _chart(surface, aperture, spacing))
        rings = []
        # The refracted light is radiated from the side the light arrives from,
        # and the reflected light from the other one.
        for side, n in ((-travel, n2), (travel, n1)):
            a, b = rho + side * offset * spacing * nr, z + side * offset * spacing * nz
            keep = a > 0.25 * spacing
            rings.append((a[keep], b[keep], n, nz[keep], nr[keep]))

        def system(points):
            r, h, pr, pz = points
            blocks = []
            for (a, b, n, tr, tz), sign in zip(rings, (1, -1)):
                f = ring_fields(r, h, a, b, n, wavelength)
                along = f[:, 0] * tr - f[:, 2] * tz
                pair = np.concatenate((along, f[:, 1]), axis=-1)
                blocks.append(sign * _tangential(pair, pr[:, None], pz[:, None]))
            matrix = np.concatenate(blocks, axis=-1)
            weight = np.sqrt(r)
            rhs = _tangential(light(r, h), pr, pz)
            return (
                (matrix * weight[None, :, None]).reshape(-1, matrix.shape[-1]),
                (rhs * weight).ravel(),
            )

        fit = _meridian(surface, _chart(surface, aperture, spacing / oversampling))
        matrix, rhs = system(fit)
        scale = np.linalg.norm(matrix, axis=0)
        x = lstsq(matrix / scale, rhs, cond=cutoff, lapack_driver="gelsy")[0] / scale
        check, value = system(
            _meridian(surface, _chart(surface, aperture, 1.37 * spacing))
        )
        residuals.append(
            float(np.linalg.norm(check @ x - value) / np.linalg.norm(value))
        )
        parts, start = [], 0
        for a, b, n, tr, tz in rings:
            m = len(a)
            along, around = x[start : start + m], x[start + m : start + 2 * m]
            moments = np.array([along * tr, around, -along * tz])
            parts.append(Rings(a, b, moments, n, wavelength))
            start += 2 * m
        transmitted.append(parts[0])
        reflected.append(parts[1])
        size = np.linalg.norm(light(rho, z)[:3], axis=0)
        edges.append(float(size[-1] / size.max()))
        outgoing.append(parts[int(turns)])
        light = outgoing[-1].order
        travel = -travel if turns else travel
    return RevolutionSolution(
        tuple(transmitted),
        tuple(reflected),
        tuple(outgoing),
        tuple(residuals),
        tuple(edges),
    )


@on_cpu
def relative(actual, reference, rho):
    """Relative L2 difference of E and of H over a disc sampled at radii ``rho``."""
    weight = np.sqrt(rho)

    def norm(v):
        return np.linalg.norm(v * weight)

    return tuple(
        float(norm(actual[s] - reference[s]) / norm(reference[s]))
        for s in (slice(0, 3), slice(3, 6))
    )
