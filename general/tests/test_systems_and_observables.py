"""Physical checks for prescriptions, coherent sources, and multi-surface transport."""

import numpy as np
import pytest
import vecdiff as optics
from numpy.testing import assert_allclose
from vecdiff.io import load_system, save_system
from vecdiff.observables import detector_image, energy_density, irradiance, stokes

WAVELENGTH = 532e-9


def slab_system(edges=(5e-6, 8e-6)):
    incident = optics.media.HomogeneousRegion("entrance", optics.media.Dielectric(1.0))
    glass = optics.media.HomogeneousRegion("glass", optics.media.Dielectric(1.5))
    exit_region = optics.media.HomogeneousRegion("exit", optics.media.Dielectric(1.0))
    front = optics.surfaces.Plane()
    back = optics.surfaces.Plane(optics.geometry.Frame(origin=[0, 0, 10e-6]))
    return optics.system.OpticalSystem(
        optics.system.Refraction(front, incident, glass, edge=edges[0]),
        optics.system.Refraction(back, glass, exit_region, edge=edges[1]),
    )


def plane_wave(region, direction=(0, 0, 1), amplitude=(1, 0, 0)):
    return optics.fields.PlaneWaveExpansion(
        2 * np.pi * region.material.n / WAVELENGTH * np.array([direction]),
        np.array([amplitude]),
        np.zeros(3),
        WAVELENGTH,
        region,
    )


def test_spatial_material_assignment_including_explicit_lens_rim():
    system = slab_system()
    front, back = (interface.surface for interface in system.elements)
    volume = optics.volumes.VolumeBetweenSurfaces(front, back, 5e-6)
    body = optics.media.MaterialRegion("lens", volume, optics.media.Dielectric(1.5))
    matter = optics.media.MaterialDistribution(optics.media.Dielectric(1.0), (body,))
    points = np.array([[0, 0, 5e-6], [6e-6, 0, 5e-6], [0, 0, -1e-6]])
    assert_allclose(matter.refractive_index(points), [1.5, 1.0, 1.0])
    assert matter.refractive_index(points[0]) == 1.5


def test_prescription_round_trip_preserves_coherent_complex_solution(tmp_path):
    system = slab_system(edges=(None, None))
    path = tmp_path / "slab.json"
    save_system(system, path)
    restored = load_system(path)
    source = plane_wave(system.elements[0].before)
    first = optics.alternatives.WavePropagator(system)(sample(source))
    second = optics.alternatives.WavePropagator(restored)(sample(source))
    grid = optics.sampling.PointGrid([[0, 0, 11e-6], [0.2e-6, 0.1e-6, 12e-6]])
    assert_allclose(first.electric(grid).values, second.electric(grid).values)
    assert [e.edge for e in restored.elements] == [e.edge for e in system.elements]
    assert restored.regions == system.regions


def test_operational_transport_matches_two_planar_fresnel_encounters():
    system = slab_system(edges=(None, None))
    source = plane_wave(system.elements[0].before, amplitude=(1, 0.3j, 0))
    axis = (np.arange(24) - 12) * WAVELENGTH
    quadrature = optics.sampling.CartesianGrid(axis, axis)
    result = optics.alternatives.WavePropagator(system)(sample(source, quadrature))
    expected_phase = np.exp(2j * np.pi / WAVELENGTH * 1.5 * 10e-6)
    expected = 0.8 * 1.2 * expected_phase * np.array([1, 0.3j, 0])
    # The transmitted field on the back face, its exit side.
    back = system.elements[1].surface
    second = result.field(back.sample(u=axis, v=axis), side="plus")
    assert_allclose(
        second.electric.values,
        np.broadcast_to(expected, second.electric.grid.points.shape),
        atol=2e-10,
    )


def test_modal_transport_preserves_interference_and_linearity():
    system = slab_system(edges=(None, None))
    region = system.elements[0].before
    first = plane_wave(region, amplitude=(1, 0.2j, 0))
    second = plane_wave(
        region, direction=(0.25, 0, np.sqrt(1 - 0.25**2)), amplitude=(0, 0.7j, 0)
    )
    combined = optics.fields.PlaneWaveExpansion(
        np.concatenate((first.wavevectors, second.wavevectors)),
        np.concatenate((first.amplitudes, second.amplitudes)),
        first.origin,
        WAVELENGTH,
        region,
    )
    axis = (np.arange(24) - 12) * WAVELENGTH
    grid = optics.sampling.CartesianGrid(axis, axis)
    observation = optics.sampling.PointGrid([[0, 0, 20e-6], [0.5e-6, 0.2e-6, 20e-6]])
    propagator = optics.alternatives.WavePropagator(system)
    values = [
        propagator(sample(s, grid)).electric(observation).values
        for s in (first, second, combined)
    ]
    assert_allclose(values[2], values[0] + values[1], atol=1e-12)


def test_energy_polarization_and_coherent_detector_interference():
    region = optics.media.HomogeneousRegion("air", optics.media.Dielectric(1.0))
    grid = optics.sampling.PlaneGrid(
        np.linspace(-1e-6, 1e-6, 8), np.linspace(-1e-6, 1e-6, 8)
    )
    field = plane_wave(region, amplitude=(1, 1j, 0)).evaluate(grid)
    assert_allclose(
        stokes(field.electric),
        np.broadcast_to([2, 0, 0, 2], grid.shape + (4,)),
        atol=1e-14,
    )
    assert_allclose(
        energy_density(field, region.material), region.material.epsilon, rtol=1e-12
    )
    coherent = detector_image([field, field], [1, -1], coherent=True)
    incoherent = detector_image([field, field], [1, -1], coherent=False)
    assert_allclose(coherent, 0, atol=1e-30)
    assert_allclose(incoherent, 2 * field.poynting()[..., 2])


def test_irradiance_is_the_poynting_flux_through_the_detector_not_the_squared_field():
    """A plane wave at 30 degrees in glass: I = cos(30) n |E|^2 / (2 Z0) on z = const."""
    glass = optics.media.HomogeneousRegion("glass", optics.media.Dielectric(1.5))
    s = np.array([np.sin(np.pi / 6), 0, np.cos(np.pi / 6)])
    amplitude = np.array([np.cos(np.pi / 6), 0.4j, -np.sin(np.pi / 6)])
    grid = optics.sampling.PlaneGrid(
        np.linspace(-1e-6, 1e-6, 4), np.linspace(-1e-6, 1e-6, 3)
    )
    field = plane_wave(glass, direction=s, amplitude=amplitude).evaluate(grid)
    squared = field.electric.norm2()
    Z0 = optics.media.medium.Z0
    assert_allclose(field.irradiance(), np.cos(np.pi / 6) * 1.5 * squared / (2 * Z0))
    assert_allclose(irradiance(field, s), 1.5 * squared / (2 * Z0))
    assert_allclose(stokes(field), stokes(field.electric))
    with pytest.raises(ValueError, match="normal"):
        irradiance(field, [0, 0, 2.0])


def test_sequential_plane_assembly_preserves_single_pass_phase():
    system = slab_system(edges=(None, None))
    source = plane_wave(system.elements[0].before)
    axis = (np.arange(24) - 12) * WAVELENGTH
    solution = optics.alternatives.WavePropagator(system)(
        sample(source, optics.sampling.CartesianGrid(axis, axis))
    )
    observation = optics.sampling.PointGrid([[0, 0, 12e-6]])
    actual = solution.electric(observation).values[0]
    expected = np.array([0.96, 0, 0]) * np.exp(
        2j * np.pi / WAVELENGTH * (1.5 * 10e-6 + 2e-6)
    )
    assert_allclose(actual, expected, atol=1e-13)
    assert len(solution.reports) == 2


def test_faces_wider_than_the_lattice_are_not_cut():
    axis = (np.arange(24) - 12) * WAVELENGTH
    grid = optics.sampling.CartesianGrid(axis, axis)
    fields = []
    for edges in ((None, None), (18 * WAVELENGTH, 18 * WAVELENGTH)):
        system = slab_system(edges=edges)
        source = plane_wave(system.elements[0].before)
        solution = optics.alternatives.WavePropagator(system)(sample(source, grid))
        fields.append(solution.spectrum.expansion.amplitudes)
        assert all(r.cut_relative_amplitude == 0 for r in solution.reports)
    assert_allclose(fields[1], fields[0], atol=1e-13)
    # An edge between the lattice's half-width and its corner would overlap itself.
    system = slab_system(edges=(13 * WAVELENGTH, None))
    with pytest.raises(ValueError, match="widen the lattice"):
        optics.alternatives.WavePropagator(system)(sample(source, grid))


def sample(source, grid=None):
    if grid is None:
        axis = (np.arange(24) - 12) * WAVELENGTH
        grid = optics.sampling.CartesianGrid(axis, axis)
    return optics.fields.angular_spectrum(source.evaluate(grid).electric, source.region)
