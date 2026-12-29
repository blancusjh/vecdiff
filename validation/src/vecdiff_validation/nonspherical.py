"""Nonspherical lenses against the Maxwell reference of ``revolution``.

Every length scales with R, the vertex radius of the main face, except the
wavelength (1). A collimated Gaussian beam lights each two-surface lens, along
its axis or tilted from it. The errors are relative L2 differences of
complex E and H against ``revolution.solve_path``, with nothing fitted,
on a disc that holds the beam R/2 behind the lens. The light propagates in
free space from there on, so that error is the one of the whole field.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import vecdiff as vd
from scipy.fft import next_fast_len

from vecdiff_validation.revolution import (
    harmonics,
    relative,
    solve_body,
    solve_path,
)

AIR = vd.media.HomogeneousRegion("air", vd.media.Dielectric(1.0))
GLASS = vd.media.HomogeneousRegion("glass", vd.media.Dielectric(1.5))


def medium(index):
    """A region of the given index; the standard air and glass where they fit."""
    known = {1.0: AIR, 1.5: GLASS}
    return known.get(index) or vd.media.HomogeneousRegion(
        f"n = {index}", vd.media.Dielectric(index)
    )


@dataclass(frozen=True)
class Lens:
    """Two faces in units of R: (curvature, conic, (A4, A6, ...)) or None, a plane."""

    front: tuple | None
    back: tuple | None
    thickness: float
    waist: float = 0.2
    apertures: tuple[float, float] = (0.85, 0.8)
    index: float = 1.5
    outside: float = 1.0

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


# The same faces with other indices. Curvatures scale so that the lens keeps
# about the same power; the hyperboloid stays stigmatic for its index.
INDICES = {
    "hyperboloid, n = 1.33": Lens(
        None, (-1.5, -(1.33**2), ()), 0.5, 0.15, (0.6, 0.6), 1.33
    ),
    "hyperboloid, n = 2": Lens(None, (-0.5, -4.0, ()), 0.4, 0.2, (0.8, 0.8), 2.0),
    "hyperboloid, n = 3.5": Lens(None, (-0.2, -12.25, ()), 0.3, 0.2, (0.8, 0.8), 3.5),
    "even asphere, n = 2": Lens(
        (0.35, -0.5, (-0.3, 0.4)), (-0.4, 0.5, (0.25, -0.2)), 0.5, 0.2, (0.8, 0.8), 2.0
    ),
    "even asphere, n = 1.5 in water": Lens(
        (0.7, -0.5, (-0.6, 0.8)),
        (-0.8, 0.5, (0.5, -0.4)),
        0.7,
        0.2,
        (0.8, 0.75),
        1.5,
        1.33,
    ),
}


def refractions(faces, index=1.5, outside=1.0, edge=None):
    before, inside = medium(outside), medium(index)
    return [
        vd.system.Refraction(faces[0], before, inside, edge=edge),
        vd.system.Refraction(faces[1], inside, before, edge=edge),
    ]


def internal_reflections(faces, count, edge=None):
    """The path through a glass lens in air with ``count`` internal reflections."""
    enter, leave = refractions(faces, edge=edge)
    turns = [
        vd.system.Reflection(faces[1 - i % 2], GLASS, behind=AIR) for i in range(count)
    ]
    if count % 2:
        leave = vd.system.Refraction(faces[0], GLASS, AIR, edge=edge)
    return [enter, *turns, leave]


def direction(tilt):
    """Unit vector ``tilt`` radians from z toward x."""
    return np.array([np.sin(tilt), 0.0, np.cos(tilt)])


def beam(R, waist, tilt=0.0, outside=1.0):
    """A Gaussian beam of waist ``waist * R`` aimed at the first vertex.

    Along the axis it is polarized along x; a tilted one halfway between the
    plane of incidence and its normal, to test both.
    """
    n = direction(tilt)
    u = np.array([n[2], 0.0, -n[0]])
    state = vd.fields.polarization
    return vd.fields.PlaneBeam(
        vd.fields.profiles.Gaussian(waist * R),
        state.cartesian(1, 1) if tilt else state.x,
        wavelength0=1.0,
        region=medium(outside),
        frame=vd.geometry.Frame(-n, np.stack((u, [0.0, 1.0, 0.0], n), -1)),
    )


def light_of(lens, R, tilt=0.0):
    return beam(R, lens.waist, tilt, lens.outside)


def top_order(lens, R, tilt):
    """The largest azimuthal order of the light: 1 along the axis."""
    if not tilt:
        return 1
    return (
        int(np.ceil(2 * np.pi * lens.outside * 2.5 * lens.waist * R * np.sin(tilt)))
        + 10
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


def sampled(beam, grid):
    """The beam sampled on ``grid``."""
    field = beam.evaluate(grid).electric.values[..., :2]
    return vd.fields.TransverseElectricField(grid, 1.0, field)


def spectral(
    lens, R, tilt=0.0, *, transmission=None, halfwidth=1.0, spacing=0.42, **options
):
    """The wave route's Solution for ``lens`` at size R."""
    transmission = transmission or vd.alternatives.SpectralFresnel(nodes=12)
    faces = [
        continued(f, a * R, 0.05 * R) for f, a in zip(lens.surfaces(R), lens.apertures)
    ]
    path = vd.system.OpticalSystem(refractions(faces, lens.index, lens.outside))
    # A quarter of a wavelength more than Nyquist for the band in the glass.
    spacing = min(spacing, 0.63 / max(lens.index, lens.outside))
    return vd.alternatives.WavePropagator(path, transmission=transmission, **options)(
        sampled(light_of(lens, R, tilt), lattice(R, halfwidth, spacing))
    )


def eikonal(lens, R, tilt=0.0, *, halfwidth=1.0, spacing=0.42, **options):
    """The eikonal route's Solution: the meridian, or the lattice if tilted."""
    path = refractions(lens.surfaces(R), lens.index, lens.outside)
    propagator = vd.propagation.Propagator(vd.system.OpticalSystem(path), **options)
    light = light_of(lens, R, tilt)
    if not tilt:
        return propagator(light)
    return propagator(
        sampled(light, lattice(R, halfwidth, spacing)), carrier=light.carrier
    )


def reference(lens, R, tilt=0.0, **options):
    return solve_path(
        light_of(lens, R, tilt),
        refractions(lens.surfaces(R), lens.index, lens.outside),
        [a * R for a in lens.apertures],
        orders=top_order(lens, R, tilt),
        **options,
    )


def disc(lens, R, spacing=0.25):
    """Radii and depth of the comparison disc."""
    count = int(np.ceil(0.9 * R / spacing))
    rho = (np.arange(count) + 0.5) * 0.9 * R / count
    return rho, np.full(count, (lens.thickness + 0.5) * R)


def compare(name, R, routes=("spectral", "eikonal"), *, tilt=0.0, **options):
    """One row: the reference's residuals and each route's error and time.

    ``name`` is one of LENSES or INDICES and ``tilt`` the angle of incidence in
    degrees; ``options`` holds keywords for a route under its name.
    """
    lens = {**LENSES, **INDICES}[name]
    angle = np.radians(tilt)
    top = top_order(lens, R, angle)
    rho, z = disc(lens, R)
    start = perf_counter()
    exact = reference(lens, R, angle)
    target = exact.harmonics(rho, z)
    row = dict(
        lens=name,
        R=R,
        tilt=tilt,
        reference_s=perf_counter() - start,
        residual=exact.residual,
        edge=exact.edge,
    )
    for route in routes:
        start = perf_counter()
        run = dict(spectral=spectral, eikonal=eikonal)[route]
        try:
            solution = run(lens, R, angle, **options.get(route, {}))
            field = harmonics(solution, rho, z, top)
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
    light = sampled(beam(R, 0.2), lattice(R, halfwidth, spacing))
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


# The hyperboloid with next to no cylindrical wall at a rim of 0.6 R, against
# "plane-hyperboloid", whose wall is 0.24 R long.
THIN = Lens(None, (-1, -2.25, ()), 0.24)


def compare_edges(
    name, R, waist, routes=("spectral", "eikonal"), *, rim=0.6, distances=(2, 8)
):
    """A lens that ends at radius ``rim * R``, against its whole closed body.

    The lens (of LENSES, or "thin hyperboloid") sits in water (index 1.33), so that its internal
    reflections, which the body's total field holds and the path does not, stay
    near 0.4 % of the light. The routes' field is the path through faces with an
    edge, plus the light that passes beside the lens: the incident light less
    that carried through a Stop as wide as the lens. ``no_edge`` leaves the rim
    out of the path. ``distances`` behind the lens are in units of R. The
    body's edges are rounded; ``fillet`` is the change when their radius goes
    from 1/2 to 1/4 wavelength.
    """
    water, radius = 1.33, rim * R
    lens = THIN if name == "thin hyperboloid" else LENSES[name]
    faces = lens.surfaces(R)
    light = beam(R, waist, outside=water)
    path = vd.system.OpticalSystem
    bodies = [solve_body(light, *faces, radius, GLASS, fillet=f) for f in (0.5, 0.25)]
    depth = float(faces[0].points(np.array([[radius, 0.0]]))[0, 2])
    stop = path(vd.system.Stop(radius, z=depth), medium=medium(water))
    through = vd.propagation.Propagator(stop)(light)
    whole = vd.propagation.Propagator(path(refractions(faces, 1.5, water)))(light)
    edged = path(refractions(faces, 1.5, water, edge=radius))
    solutions, refused = {}, {}
    for route in routes:
        try:
            if route == "eikonal":
                solutions[route] = vd.propagation.Propagator(edged)(light)
            else:
                solutions[route] = vd.alternatives.WavePropagator(edged)(
                    sampled(light, lattice(R, 1.6, 0.33))
                )
        except ValueError as refusal:
            refused[route] = str(refusal)
    count = int(np.ceil(0.9 * R / 0.25))
    rho = (np.arange(count) + 0.5) * 0.9 * R / count
    row = dict(
        lens=name,
        R=R,
        waist=waist,
        rim=rim,
        rim_amplitude=float(np.exp(-((rim / waist) ** 2))),
        residual=[body.residual for body in bodies],
        refused=refused,
        planes=[],
    )
    for distance in distances:
        z = np.full(count, (lens.thickness + distance) * R)
        incident = harmonics(light, rho, z, 1)
        rounder, target = (body.harmonics(rho, z) + incident for body in bodies)
        beside = incident - harmonics(through.spectrum, rho, z, 1)

        def error(field, target=target):
            return relative(field, target, rho)[0]

        plane = dict(
            distance=distance,
            fillet=error(rounder),
            no_edge=error(harmonics(whole.spectrum, rho, z, 1)),
        )
        for route, solution in solutions.items():
            plane[route] = error(harmonics(solution.spectrum, rho, z, 1) + beside)
        row["planes"].append(plane)
    return row
