"""Reflection in wave transport (alternatives.WavePropagator), both treatments.

Planes against the exact planar boundary (scatter_plane) and closed-form
products of Fresnel coefficients; spheres against single terms of the Debye
series, which hold one reflection each and no geometrical optics; a focusing
mirror against the eikonal method.
"""

import numpy as np
import pytest
import vecdiff as o
from numpy.testing import assert_allclose

host = o.backend.to_numpy
F, S = o.fields, o.surfaces
Frame = o.geometry.Frame
Reflection, Refraction = o.system.Reflection, o.system.Refraction
WavePropagator = o.alternatives.WavePropagator
AIR = o.media.HomogeneousRegion("air", o.media.Dielectric(1.0))
GLASS = o.media.HomogeneousRegion("glass", o.media.Dielectric(1.5))
TREATMENTS = ("spectral", "local")


def lattice(half, step, frame):
    count = int(2 * half / step) // 2 * 2
    axis = (np.arange(count) - count // 2) * step
    return o.sampling.CartesianGrid(axis, axis, frame)


def modes_on(grid, region, terms, wavelength=1.0):
    """A sum of lattice plane waves: (ix, iy, Ex, Ey) for each."""
    nv, nu = grid.shape
    j, i = np.meshgrid(np.arange(nu) - nu // 2, np.arange(nv) - nv // 2)
    values = np.zeros(grid.shape + (2,), complex)
    for ix, iy, ex, ey in terms:
        phase = np.exp(2j * np.pi * (ix * j / nu + iy * i / nv))
        values += phase[..., None] * np.array([ex, ey])
    return F.angular_spectrum(
        F.TransverseElectricField(grid, wavelength, values), region
    )


def relative(got, exact):
    return np.linalg.norm(host(got) - host(exact)) / np.linalg.norm(host(exact))


TERMS = [(1, 0, 1, 0.3j), (-2, 1, 0.4, -0.2), (0, 3, 0.1j, 0.5)]


@pytest.mark.parametrize("wavelength", [1.0, 532e-9])
@pytest.mark.parametrize("before, behind", [(AIR, GLASS), (GLASS, AIR)])
def test_reflection_at_a_plane_is_the_exact_boundary(wavelength, before, behind):
    """Several waves at once, on a frame at an angle to the global axes; from
    glass one of them (0, 7) is totally reflected."""
    c, s = np.cos(0.43), np.sin(0.43)
    frame = Frame(
        np.array([2.0, -1.0, 0.5]) * wavelength, [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    )
    grid = lattice(4.8 * wavelength, 0.4 * wavelength, frame)
    terms = TERMS + ([(0, 7, 0.3, 0.6j)] if before is GLASS else [])
    source = modes_on(grid, before, terms, wavelength)
    plane = S.Plane(frame.translated(1.7 * wavelength * frame.normal))
    # From glass the responses have a critical angle, which bounded-order
    # interpolation in direction cannot follow: more nodes, three patches.
    fresnel = o.alternatives.SpectralFresnel(nodes=18, cutoff=0)
    solution = WavePropagator(
        [Reflection(plane, before, behind=behind)], transmission=fresnel
    )(source)
    exact = o.alternatives.scatter_plane(
        source, o.system.PlanarInterface(plane.frame, before, behind)
    )
    target = grid.translated(-2 * wavelength * frame.normal)
    expected = exact.reflected.evaluate(target)
    actual = solution.spectrum.evaluate(target)
    tolerance = 1e-10 if before is AIR else 2e-4
    assert relative(actual.electric.values, expected.electric.values) < tolerance
    assert relative(actual.magnetic, expected.magnetic) < tolerance
    assert solution.spectrum.region == before
    assert_allclose(host(solution.spectrum.plane.normal), -host(frame.normal))
    # In front of the plane the solution is the incident and the reflected light.
    total = solution.field(target).electric.values
    incident = source.evaluate(target).electric.values
    assert relative(total, incident + actual.electric.values) < 1e-12


@pytest.mark.parametrize("treatment", TREATMENTS)
@pytest.mark.parametrize("mode", [(0, 0), (2, 0), (2, 3)])
def test_ideal_mirror_cancels_the_tangential_field(treatment, mode):
    grid = lattice(6.0, 0.4, Frame([0, 0, -3.0]))
    source = modes_on(grid, AIR, [(*mode, 1.0, 0.4j)])
    solution = WavePropagator([Reflection(S.Plane(), AIR)], transmission=treatment)(
        source
    )
    points = o.sampling.CartesianGrid(grid.u, grid.v, Frame())
    total = solution.field(points, side="minus")
    scale = np.abs(host(total.magnetic)).max()
    assert np.abs(host(total.electric.values)[..., :2]).max() < 1e-11
    assert np.abs(host(total.magnetic)[..., 2]).max() < 1e-11 * scale
    assert_allclose(solution.reports[0].radiated_power_fraction, 1, atol=1e-11)


@pytest.mark.parametrize("treatment", TREATMENTS)
def test_reflection_from_an_absorbing_medium_at_oblique_incidence(treatment):
    """TE incidence: r_s = (cos - w) / (cos + w), w = sqrt(n^2 - sin^2), Im w > 0."""
    index = 0.8 + 5.0j
    metal = o.media.HomogeneousRegion("metal", o.media.Medium(index, name="metal"))
    grid = lattice(6.0, 0.4, Frame([0, 0, -2.0]))
    source = modes_on(grid, AIR, [(4, 0, 0.0, 1.0)])
    solution = WavePropagator(
        [Reflection(S.Plane(), AIR, behind=metal)], transmission=treatment
    )(source)
    sine = 4 / 12.0
    cosine = np.sqrt(1 - sine**2)
    w = np.sqrt(index**2 - sine**2)
    assert w.imag > 0
    expected = (cosine - w) / (cosine + w) * np.exp(2j * np.pi * cosine * 2.0)
    at_vertex = o.sampling.PointGrid([[0.0, 0.0, 0.0]])
    got = host(solution.spectrum.evaluate(at_vertex).electric.values)[0]
    assert_allclose(got, [0, expected, 0], atol=1e-11)


@pytest.mark.parametrize("treatment", TREATMENTS)
def test_ghost_of_a_plate_is_the_product_of_its_coefficients(treatment):
    """In, back, forth and out: four encounters on two planes, sharing the
    transports of the sides they meet twice."""
    grid = lattice(4.0, 0.4, Frame([0, 0, -1.0]))
    source = modes_on(grid, AIR, [(0, 0, 1.0, 0.5j)])
    front, back = S.Plane.z(0), S.Plane.z(2.3)
    solution = WavePropagator(
        [
            Refraction(front, AIR, GLASS),
            Reflection(back, GLASS, behind=AIR),
            Reflection(front, GLASS, behind=AIR),
            Refraction(back, GLASS, AIR),
        ],
        transmission=treatment,
    )(source)
    phase = np.exp(2j * np.pi * (1.0 + 3 * 1.5 * 2.3 + 1.2))
    value = 0.8 * 0.2 * 0.2 * 1.2 * phase
    got = host(solution.electric(o.sampling.PointGrid([[0.3, 0.2, 3.5]])).values)
    assert_allclose(got, [[value, 0.5j * value, 0]], atol=1e-11)
    assert_allclose(host(solution.spectrum.plane.basis), np.eye(3), atol=0)
    legs = solution.legs
    assert legs[1][0] is legs[3][0]
    assert len({id(t) for leg in legs for t in leg}) == 6


# The local treatment needs one ray per point: wider beams, in wavelengths.
RADII = {"spectral": (10.0, 20.0, 40.0), "local": (20.0, 40.0)}


def gaussian_on_sphere(radius, step=0.4, waist=1 / 8):
    """A Gaussian beam on a sphere whose front vertex is the origin.

    The chart reaches as far as the cap's equator lets its corners go: what it
    cuts off the beam radiates from the edge and sets the floor of the error.
    """
    frame = Frame([0, 0, -radius / 4])
    beam = F.PlaneBeam(
        F.profiles.Gaussian(waist * radius),
        F.polarization.x,
        wavelength0=1.0,
        region=AIR,
        frame=frame,
    )
    grid = lattice(0.69 * radius, step, frame)
    values = F.BeamSpectrum(beam, grid).evaluate(grid).electric.values
    points = np.random.default_rng(0).uniform(-0.2 * radius, 0.2 * radius, (200, 3))
    points[:, 2] = -radius / 4
    return (
        beam,
        F.TransverseElectricField(grid, 1.0, values[..., :2]),
        o.volumes.SphereVolume([0, 0, radius], radius),
        o.sampling.PointGrid(points),
    )


def debye_error(radius, term, elements, treatment, step=0.4):
    from vecdiff.references import MieSphere

    beam, source, sphere, points = gaussian_on_sphere(radius, step)
    solution = WavePropagator(elements, transmission=treatment)(source)
    got = solution.spectrum.evaluate(points)
    exact = MieSphere(beam, sphere, GLASS).evaluate(points, term=term, side="exterior")
    electric = relative(got.electric.values, exact.electric.values)
    assert abs(relative(got.magnetic, exact.magnetic) - electric) < 0.2 * electric
    return electric, solution


@pytest.mark.parametrize("treatment", TREATMENTS)
def test_external_reflection_of_a_sphere_tends_to_debye_term_zero(treatment):
    """Measured: spectral 0.68, 0.011, 0.0029 % (R = 10, 20, 40 lambda); local
    1.4, 0.63, 0.30 % (R = 20, 40, 80)."""
    errors = []
    for radius in RADII[treatment]:
        cap = S.SphericalCap(radius)
        error, solution = debye_error(
            radius, 0, [Reflection(cap, AIR, behind=GLASS)], treatment
        )
        errors.append(error)
        assert abs(solution.reports[0].radiated_power_fraction - 1) < 1e-3
    assert all(b < 0.6 * a for a, b in zip(errors, errors[1:]))
    assert errors[-1] < {"spectral": 5e-5, "local": 0.008}[treatment]


@pytest.mark.parametrize("treatment", TREATMENTS)
def test_light_reflected_once_inside_a_sphere_tends_to_debye_term_two(treatment):
    """In through the front, back from the far side through a focus, and out.

    Measured: spectral 28, 1.0, 0.036, 0.0040 % (R = 10, 20, 40, 80 lambda);
    local 1.6, 0.41, 0.38 % (R = 20, 40, 80), where it levels off.
    """
    errors = []
    for radius in RADII[treatment]:
        front = S.SphericalCap(radius)
        back = S.SphericalCap(-radius, Frame([0, 0, 2 * radius]))
        path = [
            Refraction(front, AIR, GLASS),
            Reflection(back, GLASS, behind=AIR),
            Refraction(front, GLASS, AIR),
        ]
        errors.append(debye_error(radius, 2, path, treatment, 0.3)[0])
    assert all(b < 0.6 * a for a, b in zip(errors, errors[1:]))
    assert errors[-1] < {"spectral": 5e-4, "local": 0.006}[treatment]


@pytest.mark.parametrize("treatment", TREATMENTS)
def test_paraboloidal_mirror_agrees_with_the_eikonal_method_as_it_grows(treatment):
    """E and H in the focal plane of an aspheric mirror, two methods apart as 1 / R.

    Measured: spectral 1.5, 0.76, 0.38 %, local 1.4, 0.69, 0.34 % (R = 40,
    80, 160 lambda).
    """
    errors = []
    for radius in (40.0, 80.0):
        beam = F.PlaneBeam(
            F.profiles.Gaussian(radius / 8),
            F.polarization.x,
            wavelength0=1.0,
            region=AIR,
            frame=Frame([0, 0, -radius / 4]),
        )
        grid = lattice(0.45 * radius, 0.4, beam.frame)
        values = F.BeamSpectrum(beam, grid).evaluate(grid).electric.values
        source = F.TransverseElectricField(grid, 1.0, values[..., :2])
        mirror = Reflection(S.EvenAsphere(-1 / radius, conic=-1.0), AIR)
        focal = lattice(2.5, 0.25, Frame([0, 0, -radius / 2]))
        eikonal = o.propagation.Propagator([mirror], fans=[(25, 32)])(beam)
        expected = eikonal.spectrum.evaluate(focal)
        solution = WavePropagator([mirror], transmission=treatment)(source)
        got = solution.spectrum.evaluate(focal)
        errors.append(relative(got.electric.values, expected.electric.values))
        assert relative(got.magnetic, expected.magnetic) < 1.1 * errors[-1]
    assert errors[1] < 0.6 * errors[0] and errors[1] < 0.01


def test_radiated_power_fraction_shows_light_beyond_the_band():
    """A wave a mirror turns more steeply than max_sine leaves the spectrum."""
    grid = lattice(18.0, 0.4, Frame([0, 0, -1.0]))
    envelope = np.exp(-(host(grid.points)[..., :2] ** 2).sum(-1) / 4.0**2)
    source = F.TransverseElectricField(
        grid, 1.0, np.stack((envelope, 0 * envelope), axis=-1)
    )
    slope = np.tan(0.5 * np.arcsin(0.6))
    tilted = S.FreeformSurface(
        lambda xy: slope * xy[..., 0],
        lambda xy: o.backend.bd.broadcast_to(
            o.backend.bd.asarray([slope, 0.0]), xy.shape
        ),
    )
    fractions = [
        WavePropagator([Reflection(tilted, AIR)], max_sine=band)(source)
        .reports[0]
        .radiated_power_fraction
        for band in (0.9, 0.4)
    ]
    assert abs(fractions[0] - 1) < 0.01 and fractions[1] < 0.05


def test_a_closed_sphere_is_met_on_the_side_the_light_reaches():
    """One Sphere for all three encounters is the path of its two caps."""
    radius = 12.0
    _, source, _, points = gaussian_on_sphere(radius)
    ball, front = S.Sphere(radius), S.SphericalCap(radius)
    back = S.SphericalCap(-radius, Frame([0, 0, 2 * radius]))
    fields = [
        WavePropagator(
            [
                Refraction(first, AIR, GLASS),
                Reflection(second, GLASS, behind=AIR),
                Refraction(first, GLASS, AIR),
            ]
        )(source).electric(points)
        for first, second in ((ball, ball), (front, back))
    ]
    assert relative(fields[0].values, fields[1].values) < 1e-12
    mirror = Reflection(S.Plane.z(1.0), AIR)
    behind = Reflection(S.Plane.z(2.0), AIR)
    with pytest.raises(ValueError, match="out of order"):
        WavePropagator([mirror, behind])(source)


def test_the_spread_is_the_largest_value_in_each_window():
    from vecdiff.alternatives.surface_interaction import _spread

    a = np.random.default_rng(0).random((9, 13))
    for k in range(15):
        expected = [
            [
                a[max(0, i - k) : i + k + 1, max(0, j - k) : j + k + 1].max()
                for j in range(13)
            ]
            for i in range(9)
        ]
        assert_allclose(host(_spread(o.backend.bd.asarray(a), k)), expected, atol=0)


def test_more_angular_nodes_leave_no_false_light_in_the_dark_part_of_a_face():
    """A ball crossed by a beam: at 26 nodes some partial waves pass the critical
    angle on the steep, unlit part of the back face. Against Debye term 1 the
    error was 0.27 % with the false light they leave, and is 0.014 % without."""
    from vecdiff.references import MieSphere

    radius = 20.0
    frame = Frame([0, 0, -1.0])
    beam = F.PlaneBeam(
        F.profiles.Gaussian(0.2 * radius),
        F.polarization.x,
        wavelength0=1.0,
        region=AIR,
        frame=frame,
    )
    grid = lattice(0.69 * radius, 0.42, frame)
    values = F.BeamSpectrum(beam, grid).evaluate(grid).electric.values
    path = [
        Refraction(S.SphericalCap(radius), AIR, GLASS),
        Refraction(S.SphericalCap(-radius, Frame([0, 0, 2 * radius])), GLASS, AIR),
    ]
    fresnel = o.alternatives.SpectralFresnel(nodes=26)
    solution = WavePropagator(path, transmission=fresnel)(
        F.TransverseElectricField(grid, 1.0, values[..., :2])
    )
    points = np.random.default_rng(0).uniform(-0.3 * radius, 0.3 * radius, (200, 3))
    points[:, 2] = 2.5 * radius
    points = o.sampling.PointGrid(points)
    sphere = o.volumes.SphereVolume([0, 0, radius], radius)
    exact = MieSphere(beam, sphere, GLASS).evaluate(points, term=1, side="exterior")
    got = solution.spectrum.electric(points).values
    assert solution.reports[1].unlit_removed_relative_amplitude > 1e-3
    error = relative(got, exact.electric.values)
    assert error < 1e-3


def test_reflecting_paths_need_a_treatment_that_reflects():
    class TransmitsOnly:
        def transmit(self, *args):
            raise AssertionError

    mirror = Reflection(S.Plane(), AIR)
    with pytest.raises(ValueError, match="reflect method"):
        WavePropagator([mirror], transmission=TransmitsOnly())
    with pytest.raises(ValueError, match="finite material edges and stops"):
        WavePropagator([Reflection(S.Plane(), AIR, edge=2.0)])
    grid = lattice(4.0, 0.4, Frame())
    source = modes_on(grid, AIR, [(0, 0, 1.0, 0.0)])
    leg = o.alternatives.SurfaceTransport(grid, mirror.surface, AIR, 1.0)
    for fresnel in (o.alternatives.SpectralFresnel(), o.alternatives.LocalFresnel()):
        with pytest.raises(ValueError, match=r"carried by reflect\(\)"):
            fresnel.transmit(source, mirror, leg)
