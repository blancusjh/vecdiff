"""Finite faces and stops in wave transport (alternatives.WavePropagator).

The field a cut face radiates is compared with the surface integral of the
same currents over the disc, on a polar Gauss-Legendre rule and with the free
space dyadic: no lattice, no Fourier transform and no band.
"""

import numpy as np
import pytest
import vecdiff as o
from numpy.testing import assert_allclose
from scipy.special import j1
from vecdiff.alternatives._fresnel import apply_reflection, apply_transmission
from vecdiff.alternatives.finite_faces import ContinuedFace, disc_weights

host = o.backend.to_numpy
F, S, Y = o.fields, o.surfaces, o.system
Frame = o.geometry.Frame
WavePropagator = o.alternatives.WavePropagator
AIR = o.media.HomogeneousRegion("air", o.media.Dielectric(1.0))
GLASS = o.media.HomogeneousRegion("glass", o.media.Dielectric(1.5))
JONES = np.array([1.0, 0.4j])


def lattice(half, step, frame):
    count = int(2 * half / step) // 2 * 2
    axis = (np.arange(count) - count // 2) * step
    return o.sampling.CartesianGrid(axis, axis, frame)


def plane_wave(grid):
    """Light along z on ``grid``, of phase zero there."""
    values = np.ones(grid.shape + (1,)) * JONES
    return F.TransverseElectricField(grid, 1.0, values)


def gaussian(waist, grid):
    beam = F.PlaneBeam(
        F.profiles.Gaussian(waist),
        F.polarization.x,
        wavelength0=1.0,
        region=AIR,
        frame=grid.frame,
    )
    values = F.BeamSpectrum(beam, grid).evaluate(grid).electric.values
    return beam, F.TransverseElectricField(grid, 1.0, values[..., :2])


def relative(got, exact):
    return np.linalg.norm(host(got) - host(exact)) / np.linalg.norm(host(exact))


def radiated(points, surface, trace, radius, index, sense):
    """E at ``points`` of J = n x H and M = -n x E on the disc of ``surface``,
    n the unit normal times ``sense``, toward the side the light leaves into."""
    k = 2 * np.pi * index
    x, w = np.polynomial.legendre.leggauss(200)
    r, w = radius * (x + 1) / 2, radius * w / 2
    phi = 2 * np.pi * np.arange(256) / 256
    xy = np.stack((np.outer(r, np.cos(phi)), np.outer(r, np.sin(phi))), -1)
    xy = xy.reshape(-1, 2)
    weight = np.repeat(w * r * 2 * np.pi / 256, 256) * host(surface.area_jacobian(xy))
    at, normal = host(surface.points(xy)), sense * host(surface.normals(xy))
    electric, magnetic = trace(at, host(surface.normals(xy)))
    J = np.cross(normal, magnetic / index) * weight[:, None]
    M = -np.cross(normal, electric) * weight[:, None]
    out = []
    for point in points:
        offset = point - at
        R = np.linalg.norm(offset, axis=1)
        u = offset / R[:, None]
        G = np.exp(1j * k * R) / (4 * np.pi * R)
        x = k * R
        along = (-(1 + 3j / x - 3 / x**2) * np.sum(u * J, axis=1))[:, None] * u
        dyadic = (1 + 1j / x - 1 / x**2)[:, None] * J + along
        curl = ((1j * k - 1 / R) * G)[:, None] * np.cross(u, M)
        out.append(np.sum(1j * k * G[:, None] * dyadic - curl, axis=0))
    return np.array(out)


def observed(depth, reach=6.0):
    points = np.random.default_rng(1).uniform(-reach, reach, (40, 3))
    points[:, 2] = depth
    return points


def test_disc_weights_integrate_the_lattice_band_exactly():
    grid = lattice(8.0, 0.4, Frame())
    grid = o.sampling.CartesianGrid(grid.u + 0.1, grid.v - 0.13, Frame())
    weights, points = host(disc_weights(grid, 5.0)), host(grid.points)
    for mode in ((0, 0), (3, 2), (-9, 14)):
        q = 2 * np.pi * np.array(mode) / (len(grid.u) * 0.4)
        size = np.linalg.norm(q)
        exact = 2 * np.pi * 5 * j1(5 * size) / size if size else np.pi * 25
        got = 0.16 * np.sum(weights * np.exp(1j * points[..., :2] @ q))
        assert_allclose(got, exact, atol=1e-10)


def test_a_face_is_itself_within_its_edge_and_smooth_beyond():
    cap = S.SphericalCap(10.0)
    face = ContinuedFace(cap, 8.0, 1.0)
    xy = np.random.default_rng(0).uniform(-14, 14, (400, 2))
    inside = np.linalg.norm(xy, axis=1) < 8
    assert_allclose(host(face.height(xy[inside])), host(cap.height(xy[inside])))
    step = 1e-5 * np.eye(2)
    slope = np.stack(
        [host(face.height(xy + s) - face.height(xy - s)) / 2e-5 for s in step], -1
    )
    assert_allclose(host(face.gradient(xy)), slope, atol=1e-8)


@pytest.mark.parametrize("kind", ["stop", "face"])
def test_light_cut_on_a_plane_is_the_diffraction_integral_of_the_disc(kind):
    """Measured: 0.41 % (stop), 0.30 % (glass); a wider lattice alone leaves it."""
    radius = 6.0
    grid = lattice(24.0, 0.25, Frame([0, 0, -2.0]))
    element, index, t = {
        "stop": (Y.Stop(radius, medium=AIR), 1.0, 1.0),
        "face": (Y.Refraction(S.Plane(), AIR, GLASS, edge=radius), 1.5, 0.8),
    }[kind]
    solution = WavePropagator(Y.OpticalSystem(element, medium=AIR))(plane_wave(grid))

    def trace(points, normals):
        electric = np.zeros((len(points), 3), complex)
        electric[:, :2] = t * JONES
        return electric, index * np.cross([0, 0, 1.0], electric)

    points = observed(12.0)
    got = solution.spectrum.evaluate(o.sampling.PointGrid(points))
    exact = radiated(points, S.Plane(), trace, radius, index, 1)
    assert relative(got.electric.values, exact) < 6e-3
    # The lattice's half-width is 4 radii: all but pi / 64 of the light is cut.
    share = solution.reports[0].cut_relative_amplitude
    assert_allclose(share, np.sqrt(1 - np.pi / 64), rtol=1e-12)


@pytest.mark.parametrize("treatment", ["spectral", "local"])
@pytest.mark.parametrize("branch, bound", [("transmitted", 0.006), ("reflected", 0.02)])
def test_light_cut_on_a_curved_face_is_its_diffraction_integral(
    treatment, branch, bound
):
    """Measured: 0.42 % refracted and 1.5 % reflected at a spacing of 0.25;
    reflected 6.9 % at 0.4, which the steep reflected light undersamples."""
    radius, cap = 8.0, S.SphericalCap(20.0)
    grid = lattice(40.0, 0.25, Frame([0, 0, -2.0]))
    if branch == "transmitted":
        element = Y.Refraction(cap, AIR, GLASS, edge=radius)
        index, depth, sense, apply = 1.5, 25.0, 1, apply_transmission
    else:
        element = Y.Reflection(cap, AIR, behind=GLASS, edge=radius)
        index, depth, sense, apply = 1.0, -10.0, -1, apply_reflection
    solution = WavePropagator([element], transmission=treatment, max_sine=0.95)(
        plane_wave(grid)
    )

    def trace(points, normals):
        wave = JONES * np.exp(2j * np.pi * (points[:, 2:] + 2))
        field = host(apply(np.array([0, 0, 1.0]), normals, 1.0, 1.5, wave))
        return field[:, :3], field[:, 3:]

    points = observed(depth)
    got = solution.spectrum.evaluate(o.sampling.PointGrid(points))
    exact = radiated(points, cap, trace, radius, index, sense)
    assert relative(got.electric.values, exact) < bound


@pytest.mark.parametrize("treatment", ["spectral", "local"])
def test_a_face_with_an_edge_agrees_with_the_eikonal_method_as_it_grows(treatment):
    """Near the axis behind a cap cut where the beam is still 37 % of its peak,
    on a lattice wider than the sphere. Measured: 2.9, 1.1 % (R = 20, 40)."""
    errors = []
    for radius in (20.0, 40.0):
        grid = lattice(1.1 * radius, 0.4, Frame([0, 0, -1.0]))
        beam, source = gaussian(0.35 * radius, grid)
        path = [Y.Refraction(S.SphericalCap(radius), AIR, GLASS, edge=0.35 * radius)]
        points = lattice(8.0, 0.5, Frame([0, 0, 3 * radius]))
        eikonal = o.propagation.Propagator(path)(beam).spectrum.electric(points)
        wave = WavePropagator(path, transmission=treatment, max_sine=0.95)(source)
        errors.append(relative(wave.spectrum.electric(points).values, eikonal.values))
        assert 0.3 < wave.reports[0].cut_relative_amplitude < 0.4
    assert errors[1] < 0.5 * errors[0] and errors[1] < 0.015


def test_a_lens_whose_faces_would_cross_beyond_their_edges():
    """A biconvex lens on a lattice wider than its faces: in order within the
    edges, and its reversed ghost shares the faces."""
    R = 20.0
    front = S.SphericalCap(R)
    back = S.SphericalCap(-R, Frame([0, 0, 0.2 * R]))
    grid = lattice(1.1 * R, 0.4, Frame([0, 0, -1.0]))
    _, source = gaussian(0.15 * R, grid)
    e = 0.4 * R
    enter = Y.Refraction(front, AIR, GLASS, edge=e)
    leave = Y.Refraction(back, GLASS, AIR, edge=e)
    ghost = [
        enter,
        Y.Reflection(back, GLASS, behind=AIR, edge=e),
        Y.Reflection(front, GLASS, behind=AIR, edge=e),
        leave,
    ]
    quick = o.alternatives.SpectralFresnel(nodes=6)
    direct = WavePropagator([enter, leave], transmission=quick)(source)
    assert abs(direct.reports[1].radiated_power_fraction - 1) < 1e-2
    twice = WavePropagator(ghost, transmission=quick)(source)
    assert twice.legs[1][0] is twice.legs[3][0]
    with pytest.raises(ValueError):
        # Without edges the caps end inside the lattice.
        WavePropagator([Y.Refraction(front, AIR, GLASS)])(source)


def test_a_stop_alone_takes_the_medium_of_the_light():
    grid = lattice(8.0, 0.4, Frame())
    source = F.angular_spectrum(plane_wave(grid), GLASS)
    solution = WavePropagator(Y.Stop(4.0, z=1.0))(source)
    assert solution.spectrum.region == GLASS
