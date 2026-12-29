"""What a meridian costs: rays traced, transforms made and memory held.

Counts, not seconds, so that a loaded machine passes too; the seconds and the
gigabytes are measured by ``validation/meridian_cost.py``.
"""

import tracemalloc

import numpy as np
import pytest
import vecdiff as vd
from numpy.testing import assert_allclose
from vecdiff._backend import to_numpy
from vecdiff.fourier import polar
from vecdiff.propagation import propagator
from vecdiff.transport import InterfaceMap, MeridianTransport, RefractedRays

pytest.importorskip("finufft")

AIR, GLASS = vd.media.air, vd.media.Dielectric(1.5, "glass")


def relay(surfaces, waist, *, stop=None):
    """Weak lenses in a row, and a Gaussian beam of ``waist`` wavelengths."""
    radius, width, elements = 36 * waist, 3 * waist, []
    for index in range(surfaces):
        frame = vd.geometry.Frame([0, 0, index * width])
        bend = radius if index % 4 in (0, 3) else -radius
        media = (AIR, GLASS) if index % 2 == 0 else (GLASS, AIR)
        surface = vd.surfaces.SphericalCap(bend, frame)
        elements.append(vd.system.Refraction(surface, *media))
    if stop is not None:
        elements.insert(1, vd.system.Stop(stop, z=width / 2))
    beam = vd.fields.PlaneBeam(
        vd.fields.profiles.Gaussian(waist),
        vd.fields.polarization.x,
        wavelength0=1.0,
        region=AIR,
        frame=vd.geometry.Frame([0, 0, -width]),
    )
    r = np.linspace(0, 1.5 * waist, 61)
    line = np.c_[r, 0.3 * r, np.full(61, surfaces * width)]
    return vd.system.OpticalSystem(*elements), beam, vd.sampling.PointGrid(line)


def difference(field, reference):
    field, reference = (to_numpy(f.values) for f in (field, reference))
    return np.linalg.norm(field - reference) / np.linalg.norm(reference)


@pytest.mark.parametrize("stop", [None, 40.0])
def test_a_meridian_keeps_the_tolerance_asked_of_it(stop):
    system, beam, line = relay(4, 50.0, stop=stop)
    strict = vd.propagation.Propagator(system)(beam)
    reference = strict.electric(line)
    sizes = [len(strict.spectrum.radius)]
    for tolerance in (1e-8, 1e-5, 1e-2):
        solution = vd.propagation.Propagator(system, tolerance=tolerance)(beam)
        assert difference(solution.electric(line), reference) < tolerance
        sizes.append(len(solution.spectrum.radius))
    # A looser tolerance never takes more nodes, and the loosest takes fewer.
    assert sorted(sizes, reverse=True) == sizes and sizes[-1] < 0.8 * sizes[0]


def test_the_tolerance_and_what_is_kept_are_checked():
    system, _, _ = relay(2, 20.0)
    for wrong in ({"tolerance": 0.0}, {"tolerance": 2.0}, {"keep": "none"}):
        with pytest.raises(ValueError, match="tolerance|keep"):
            vd.propagation.Propagator(system, **wrong)


def test_keeping_the_last_light_gives_the_same_field_and_releases_the_rest():
    system, beam, line = relay(4, 30.0)
    kept = vd.propagation.Propagator(system)(beam)
    last = vd.propagation.Propagator(system, keep="last")(beam)
    assert difference(last.electric(line), kept.electric(line)) == 0
    assert len(last.spectra) == len(kept.spectra)
    assert not hasattr(last.spectra[2], "radius")
    with pytest.raises(ValueError, match="keep"):
        last.spectra[2].electric(line)


def test_a_leg_traces_as_many_rays_whatever_comes_before_it(monkeypatch):
    traced, trace = [], MeridianTransport._trace
    monkeypatch.setattr(
        MeridianTransport,
        "_trace",
        lambda leg, radii, map=None: (
            traced.append(len(radii) * depth(map or leg.map)) or trace(leg, radii, map)
        ),
    )

    def depth(map):
        """How many surfaces a ray of the map crosses."""
        family, count = map.family, 1
        while type(family) is RefractedRays:
            family, count = family.previous.family, count + 1
        return count

    counts = {}
    for surfaces in (4, 12):
        system, beam, _ = relay(surfaces, 40.0)
        traced.clear()
        vd.propagation.Propagator(system, tolerance=1e-6)(beam)
        counts[surfaces] = sum(traced) / surfaces
    assert counts[12] < 1.3 * counts[4]


def test_memory_does_not_grow_with_the_surfaces_when_only_the_last_light_is_kept():
    peaks = {}
    for surfaces in (3, 9):
        system, beam, _ = relay(surfaces, 1000.0)
        tracemalloc.start()
        solution = vd.propagation.Propagator(system, tolerance=1e-6, keep="last")(beam)
        peaks[surfaces] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peaks[9] < 1.3 * peaks[3]
    assert peaks[9] < 100e6 + 3000 * len(solution.spectrum.radius)


@pytest.mark.parametrize("tolerance", [1e-13, 1e-6])
def test_a_hankel_sum_transforms_its_points_about_once(monkeypatch, tolerance):
    points, far = [], polar._far
    monkeypatch.setattr(
        polar,
        "_far",
        lambda S, c, x, t, orders, sources, low, targets, **options: (
            points.append((len(sources) + len(targets)) * c.shape[1])
            or far(S, c, x, t, orders, sources, low, targets, **options)
        ),
    )
    x, t = np.linspace(0, 4000.0, 20001), np.linspace(0, 7.0, 15001)
    # A chirp, whose sum spreads over every t.
    g = np.exp(-((x / 3000) ** 2) + 7e-4j * x**2) * x
    # Orders m + 1 and m - 1 for m = +-1: two of the four columns repeat.
    c = np.stack([g, (1 + 2j) * g * x, g * x, 1j * g], -1)
    order = [2, 0, 0, -2]
    fast = to_numpy(
        polar.hankel_sum(c, x, t, order=order, method="fast", tolerance=tolerance)
    )
    assert sum(points) < 1.5 * 2 * (len(x) + len(t))
    pick = np.arange(0, len(t), 499)
    direct = to_numpy(polar.hankel_sum(c, x, t[pick], order=order, method="direct"))
    error = np.linalg.norm(fast[pick] - direct, axis=0)
    assert (error < 3 * max(tolerance, 1e-12) * np.linalg.norm(direct, axis=0)).all()


def test_a_stop_hands_on_the_light_its_edge_diffracts(monkeypatch):
    """The field beyond a stop no longer depends on how far its fan is carried."""
    system, beam, line = relay(2, 300.0, stop=300.0)
    margin = propagator.diffracted
    fields = {}
    for factor in (0.1, 1.0, 2.0):
        monkeypatch.setattr(
            propagator, "diffracted", lambda *a, f=factor: f * margin(*a)
        )
        solution = vd.propagation.Propagator(system, tolerance=1e-6)(beam)
        fields[factor] = solution.electric(line)
    settled = difference(fields[1.0], fields[2.0])
    assert settled < 2e-3
    assert settled < 0.2 * difference(fields[0.1], fields[2.0])


def test_the_tabulated_rays_are_the_traced_ones():
    """Those a leg hands on, against the same rays traced through every surface."""
    system, beam, _ = relay(5, 60.0)
    legs = vd.propagation.Propagator(system)(beam).legs
    chain = legs[0].map
    for leg in legs[1:]:
        chain = InterfaceMap(
            leg.map.surface,
            RefractedRays(chain),
            leg.map.n_incident,
            leg.map.n_transmitted,
            leg.map.offset,
        )
    labels = legs[-1].preimage[::37]
    traced = chain.forward(np.c_[labels, 0 * labels])
    assert_allclose(legs[-1].radius[::37], to_numpy(traced.output)[:, 0], atol=2e-11)
    assert_allclose(
        to_numpy(legs[-1].rays.path)[::37],
        to_numpy(traced.path),
        atol=2e-10,
    )
