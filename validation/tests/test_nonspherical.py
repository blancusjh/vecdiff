"""The reference for surfaces of revolution, and both routes against it."""

import numpy as np
import pytest
import vecdiff as vd
from vecdiff.references import MieSphere
from vecdiff.system import Reflection
from vecdiff_validation.nonspherical import (
    AIR,
    GLASS,
    LENSES,
    beam,
    compare,
    compare_freeform,
    disc,
    internal_reflections,
    reference,
    refractions,
)
from vecdiff_validation.revolution import (
    harmonics,
    relative,
    ring_fields,
    solve_path,
)


def ball(R):
    light = beam(R, 0.2)
    volume = vd.volumes.SphereVolume([0, 0, R], R)
    return LENSES["ball"].surfaces(R), light, MieSphere(light, volume, GLASS)


def test_ring_fields_satisfy_maxwell():
    # Z0 H = curl E / (i k0) for order exp(i phi), by central differences.
    rho, z, h, n = 2.3, 0.4, 1e-4, 1.5
    ring = (np.array([1.9]), np.array([-0.3]))

    def at(r, s):
        return ring_fields([r], [s], *ring, n)[0, ..., 0, 0]

    dr = (at(rho + h, z) - at(rho - h, z)) / (2 * h)
    dz = (at(rho, z + h) - at(rho, z - h)) / (2 * h)
    e, magnetic = np.split(at(rho, z), 2)
    curl = np.array(
        [
            1j * e[2] / rho - dz[1],
            dz[0] - dr[2],
            e[1] / rho + dr[1] - 1j * e[0] / rho,
        ]
    )
    np.testing.assert_allclose(
        curl / (2j * np.pi), magnetic, atol=1e-6 * np.abs(magnetic).max()
    )


def test_reference_is_the_debye_term_of_a_sphere():
    faces, light, mie = ball(20.0)
    rho, z = disc(LENSES["ball"], 20.0)
    solution = solve_path(light, refractions(faces), (17.0, 16.0))
    exact = harmonics(mie, rho, z, 1, side="exterior", term=1)
    assert max(relative(solution.harmonics(rho, z), exact, rho)) < 1e-7
    assert max(solution.residual) < 1e-6 and max(solution.edge) < 1e-6
    # The light reflected by the first face is term 0.
    first = solve_path(light, [Reflection(faces[0], AIR, behind=GLASS)], (17.0,))
    exact = harmonics(mie, rho, 0 * rho - 10.0, 1, side="exterior", term=0)
    assert max(relative(first.harmonics(rho, 0 * rho - 10.0), exact, rho)) < 1e-7


def test_reference_follows_an_internal_reflection():
    faces, light, mie = ball(20.0)
    rho = (np.arange(60) + 0.5) * 0.2
    solution = solve_path(light, internal_reflections(faces, 1), (17.0, 16.0, 16.0))
    exact = harmonics(mie, rho, 0 * rho - 10.0, 1, side="exterior", term=2)
    # 1.8e-4: the returning light still reaches the edge of the front chart.
    assert max(relative(solution.harmonics(rho, 0 * rho - 10.0), exact, rho)) < 3e-4
    assert solution.edge[-1] > 1e-3


def test_reference_converges_on_an_asphere():
    lens = LENSES["even asphere"]
    rho, z = disc(lens, 10.0)
    coarse = reference(lens, 10.0).harmonics(rho, z)
    fine = reference(lens, 10.0, per_wavelength=6, offset=6).harmonics(rho, z)
    assert max(relative(coarse, fine, rho)) < 1e-5


def test_reference_refuses_what_it_cannot_solve():
    faces, light, _ = ball(10.0)
    with pytest.raises(ValueError, match="ideal mirror"):
        solve_path(light, [Reflection(faces[0], AIR)], (8.0,))
    tilted = vd.surfaces.Plane(vd.geometry.Frame([1.0, 0, 0]))
    with pytest.raises(ValueError, match="coaxial"):
        solve_path(light, [vd.system.Refraction(tilted, AIR, GLASS)], (8.0,))


NONSPHERICAL = [name for name in LENSES if name != "ball"]


@pytest.mark.parametrize("name", NONSPHERICAL)
def test_both_routes_on_nonspherical_lenses(name):
    # At R = 20 the largest errors are 1.44e-4 (spectral) and 5.1e-3 (eikonal).
    small, large = (compare(name, R) for R in (10.0, 20.0))
    for quantity in "EH":
        assert large["spectral"][quantity] < 1.7e-4
        assert large["eikonal"][quantity] < 6e-3
        assert large["spectral"][quantity] < small["spectral"][quantity] / 1.8
        assert large["eikonal"][quantity] < small["eikonal"][quantity] / 1.8


def test_eikonal_and_spectral_agree_on_a_freeform_lens():
    # 3.9e-3 at R = 20; no reference of revolution exists for this face.
    row = compare_freeform(20.0)
    assert max(row["E"], row["H"]) < 4.6e-3
