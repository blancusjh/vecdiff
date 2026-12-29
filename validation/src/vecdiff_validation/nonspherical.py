"""Nonspherical lenses against the Maxwell reference of ``revolution``.

Every length scales with R, the vertex radius of the main face, except the
wavelength (1). A collimated Gaussian beam polarized along x lights each
two-surface lens on its axis. The errors are relative L2 differences of
complex E and H against ``revolution.solve_path``, with nothing fitted,
on a disc that holds the beam R/2 behind the lens. The light propagates in
free space from there on, so that error is the one of the whole field.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import vecdiff as vd
from scipy.fft import next_fast_len

from vecdiff_validation.revolution import meridian_order, relative, solve_path

AIR = vd.media.HomogeneousRegion("air", vd.media.Dielectric(1.0))
GLASS = vd.media.HomogeneousRegion("glass", vd.media.Dielectric(1.5))


@dataclass(frozen=True)
class Lens:
    """Two faces in units of R: (curvature, conic, (A4, A6, ...)) or None, a plane."""

    front: tuple | None
    back: tuple | None
    thickness: float
    waist: float = 0.2
    apertures: tuple[float, float] = (0.85, 0.8)

    def surfaces(self, R):
        def face(shape, z):
            frame = vd.geometry.Frame([0, 0, z])
            if shape is None:
                return vd.surfaces.Plane(frame)
            curvature, conic, terms = shape
            terms = tuple(a / R ** (2 * j - 1) for j, a in enumerate(terms, 2))
            return vd.surfaces.EvenAsphere(curvature / R, conic, terms, frame)

        return face(self.front, 0.0), face(self.back, self.thickness * R)


LENSES = {
    "ball": Lens((1, 0, ()), (-1, 0, ()), 2.0),
    # Stigmatic: a hyperboloid focuses collimated light leaving the glass.
    "plane-hyperboloid": Lens(None, (-1, -2.25, ()), 0.4),
    # Stigmatic in the glass; the plane then aberrates the converging beam.
    "ellipsoid-plane": Lens((1, -1 / 2.25, ()), None, 0.8),
    "even asphere": Lens(
        (0.7, -0.5, (-0.6, 0.8)), (-0.8, 0.5, (0.5, -0.4)), 0.7, 0.2, (0.8, 0.75)
    ),
    "aspheric meniscus": Lens(
        (1.0, -1, (0.1,)), (0.6, 0.5, (-0.2, 0.1)), 0.7, 0.2, (0.8, 0.75)
    ),
}


def refractions(faces):
    return [
        vd.system.Refraction(faces[0], AIR, GLASS),
        vd.system.Refraction(faces[1], GLASS, AIR),
    ]


def internal_reflection(faces):
    """In through the front, reflected by the back, out through the front."""
    front, back = refractions(faces)
    turn = vd.system.Reflection(faces[1], GLASS, behind=AIR)
    return [front, turn, vd.system.Refraction(faces[0], GLASS, AIR)]


def beam(R, waist):
    return vd.fields.PlaneBeam(
        vd.fields.profiles.Gaussian(waist * R),
        vd.fields.polarization.x,
        wavelength0=1.0,
        region=AIR,
        frame=vd.geometry.Frame([0, 0, -1.0]),
    )


def continued(surface, core, tail):
    """The face up to radius ``core``, then flattening where no light arrives.

    Wave transport needs a height on its whole lattice; an asphere has none, or
    a very steep one, beyond its rim.
    """
    if isinstance(surface, vd.surfaces.Plane):
        return surface

    def reach(r):
        excess = np.maximum(r - core, 0)
        return np.where(r > core, core - tail * np.expm1(-excess / tail), r)

    def height(r):
        r = reach(r)
        return surface.height(np.stack((r, 0 * r), -1))

    def slope(r):
        inner = reach(r)
        rate = np.where(r > core, np.exp(-np.maximum(r - core, 0) / tail), 1.0)
        return rate * surface.gradient(np.stack((inner, 0 * inner), -1))[..., 0]

    return vd.surfaces.AxisymmetricSurface(height, slope, surface.frame)


def lattice(R, halfwidth, spacing):
    count = 2 * next_fast_len(int(np.ceil(halfwidth * R / spacing)), real=True)
    axis = (np.arange(count) - count // 2) * spacing
    return vd.sampling.CartesianGrid(axis, axis, vd.geometry.Frame([0, 0, -1.0]))


def sampled(R, waist, grid):
    """The beam sampled on ``grid``."""
    light = beam(R, waist).profile(*np.meshgrid(grid.u, grid.v))
    values = np.stack((light, np.zeros_like(light)), -1)
    return vd.fields.TransverseElectricField(grid, 1.0, values)


def spectral(lens, R, *, transmission=None, halfwidth=1.0, spacing=0.42, **options):
    """The wave route's Solution for ``lens`` at size R.

    Twelve angular nodes, not the default 18: the partial waves that the
    treatment interpolates between also light the steep outer zone, where they
    pass the critical angle, and more nodes then lose accuracy (docs/VALIDATION.md).
    """
    transmission = transmission or vd.alternatives.SpectralFresnel(nodes=12)
    faces = [
        continued(f, a * R, 0.05 * R) for f, a in zip(lens.surfaces(R), lens.apertures)
    ]
    return vd.alternatives.WavePropagator(
        vd.system.OpticalSystem(refractions(faces)),
        transmission=transmission,
        **options,
    )(sampled(R, lens.waist, lattice(R, halfwidth, spacing)))


def eikonal(lens, R, **options):
    """The eikonal route's Solution for ``lens`` at size R."""
    system = vd.system.OpticalSystem(refractions(lens.surfaces(R)))
    return vd.propagation.Propagator(system, **options)(beam(R, lens.waist))


def reference(lens, R, **options):
    apertures = [a * R for a in lens.apertures]
    return solve_path(
        beam(R, lens.waist), refractions(lens.surfaces(R)), apertures, **options
    )


def disc(lens, R, spacing=0.25):
    """Radii and depth of the comparison disc."""
    count = int(np.ceil(0.9 * R / spacing))
    rho = (np.arange(count) + 0.5) * 0.9 * R / count
    return rho, np.full(count, (lens.thickness + 0.5) * R)


def compare(name, R, routes=("spectral", "eikonal"), **options):
    """One row: the reference's residuals and each route's error and time."""
    lens = LENSES[name]
    rho, z = disc(lens, R)
    start = perf_counter()
    exact = reference(lens, R)
    target = exact.order(rho, z)
    row = dict(
        lens=name,
        R=R,
        reference_s=perf_counter() - start,
        residual=exact.residual,
        edge=exact.edge,
    )
    run = dict(
        spectral=spectral,
        local=lambda lens, R, **kw: spectral(lens, R, transmission="local", **kw),
        eikonal=eikonal,
    )
    for route in routes:
        start = perf_counter()
        try:
            solution = run[route](lens, R, **options.get(route, {}))
            field = meridian_order(solution, rho, z)
        except ValueError as refusal:
            row[route] = dict(refused=str(refusal))
            continue
        error = relative(field, target, rho)
        row[route] = dict(E=error[0], H=error[1], s=perf_counter() - start)
    return row


def freeform(R):
    """Faces of a plano-freeform lens with no axis of symmetry: astigmatism,
    a twist and a cubic term."""
    a, b, twist, cubic = 1 / 1.0, 1 / 1.6, 0.1, 0.15

    def height(xy):
        x, y = xy[..., 0] / R, xy[..., 1] / R
        return -R * (a * x**2 / 2 + b * y**2 / 2 + twist * x * y + cubic * x**3)

    def gradient(xy):
        x, y = xy[..., 0] / R, xy[..., 1] / R
        return -np.stack((a * x + twist * y + 3 * cubic * x**2, b * y + twist * x), -1)

    def hessian(xy):
        x = xy[..., 0] / R
        cross = np.full_like(x, twist)
        rows = (a + 6 * cubic * x, cross), (cross, np.full_like(x, b))
        return -np.stack([np.stack(row, -1) for row in rows], -2) / R

    frame = vd.geometry.Frame([0, 0, 1.1 * R])
    return (
        vd.surfaces.Plane(),
        vd.surfaces.FreeformSurface(height, gradient, frame, hessian),
    )


def compare_freeform(R, *, halfwidth=0.85, spacing=0.42, **eikonal_options):
    """Eikonal against spectral, E and H, on a plane that holds the beam."""
    system = vd.system.OpticalSystem(refractions(freeform(R)))
    light = sampled(R, 0.2, lattice(R, halfwidth, spacing))
    treatment = vd.alternatives.SpectralFresnel(nodes=12)
    count = int(np.ceil(1.3 * R / 0.5))
    axis = np.linspace(-0.65 * R, 0.65 * R, count)
    x, y = np.meshgrid(axis, axis)
    target = vd.sampling.PointGrid(np.stack((x, y, 0 * x + 1.6 * R), -1))
    wave = vd.alternatives.WavePropagator(system, transmission=treatment)(light)
    rays = vd.propagation.Propagator(system, **eikonal_options)(
        light, carrier=vd.fields.Carrier.collimated([0, 0, 1])
    )
    a, b = rays.field(target), wave.field(target)

    def error(p, q):
        return float(np.linalg.norm(p - q) / np.linalg.norm(q))

    return dict(
        R=R,
        E=error(a.electric.values, b.electric.values),
        H=error(a.magnetic, b.magnetic),
    )
