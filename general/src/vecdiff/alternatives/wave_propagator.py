"""Wave transport through an optical system: another method, kept for checks."""

from dataclasses import is_dataclass, replace

from vecdiff._backend import bd
from vecdiff._printing import guarded, number, shorten
from vecdiff.alternatives.surface_interaction import LocalFresnel, SpectralFresnel
from vecdiff.alternatives.surface_transfer import SurfaceTransport
from vecdiff.fields import (
    ElectricField,
    ElectromagneticField,
    PlaneSpectrum,
    TransverseElectricField,
)
from vecdiff.fields.beams import _Beam
from vecdiff.media.absorption import ALTERNATIVE, require_transparent
from vecdiff.media.medium import Z0
from vecdiff.propagation.homogeneous import PlaneTransport
from vecdiff.propagation.path import views
from vecdiff.propagation.propagator import (
    Solution,
    check_incident,
    check_placement,
    identity,
    lattice_key,
    optical_system,
    sampled_spectrum,
)
from vecdiff.sampling import CartesianGrid
from vecdiff.system import Reflection, Refraction


def wave_system(system):
    """The system, if its path is refractions and reflections of unbounded faces."""
    system = optical_system(system)
    if not all(
        isinstance(e, (Refraction, Reflection)) and e.edge is None
        for e in system.elements
    ):
        raise ValueError(
            "wave transport carries refractions and reflections of unbounded "
            "faces: finite material edges and stops are not supported by it"
        )
    return system


def turned_grid(grid):
    """The same lattice points, on the axes of the grid's reversed frame.

    That frame is (u, -v, -normal), so the v axis changes sign and order: row
    i of the turned grid is row n - 1 - i of ``grid``.
    """
    return CartesianGrid(grid.u, -grid.v[::-1], grid.frame.reversed())


def turned_trace(field, transport):
    """E/H on a surface as sampled on the turned lattice of ``transport``."""
    electric = ElectricField(
        transport.grid, field.electric.wavelength0, field.electric.values[::-1]
    )
    return ElectromagneticField(electric, field.magnetic[::-1])


def radiated_fraction(trace, spectrum, transport):
    """The power of a radiated spectrum over the flux of its surface trace, or None.

    One where the band and the lattice hold the whole wave that leaves; what
    travels more steeply than ``max_sine`` is missing from it.
    """
    poynting = bd.cross(trace.electric.values, trace.magnetic.conj()).real
    grid = transport.grid
    flux = float(bd.sum(bd.sum(poynting * grid.normals, axis=-1) * grid.weights))
    if not flux > 0:
        return None
    amplitudes = spectrum.expansion.amplitudes.reshape(transport.plane.shape + (3,))
    density = bd.sum(abs(amplitudes) ** 2, axis=-1) * transport.kz / transport.k
    cell = transport.size * float(transport.plane.weights.flat[0])
    index = transport.region.material.n
    return float(bd.sum(density)) * cell * index / Z0 / flux


TREATMENTS = {"spectral": SpectralFresnel, "local": LocalFresnel}


def treatment(transmission):
    """The Fresnel treatment named by ``transmission``, or the one given."""
    if isinstance(transmission, str) and transmission in TREATMENTS:
        return TREATMENTS[transmission]()
    if isinstance(transmission, str) or not hasattr(transmission, "transmit"):
        raise ValueError(
            "transmission must be 'spectral', 'local' or a Fresnel treatment"
        )
    return transmission


def _view_key(surface, view):
    """What tells the views of one ``surface`` apart: where their frames lie."""
    # Adding zero turns -0.0 into 0.0, so equal frames have equal bytes.
    frame = view.frame
    return (id(surface), (frame.origin + 0.0).tobytes(), (frame.basis + 0.0).tobytes())


class WavePropagator:
    """Light through an optical system by wave transport, without a carrier.

    At each surface the field is transported exactly from its plane spectrum
    to the surface (``SurfaceTransport``), transmitted or reflected there by a
    Fresnel treatment, and radiated back into a plane spectrum of the region it
    leaves into. The path holds refractions and reflections (a boundary, or an
    ideal mirror) of unbounded faces. After a reflection the light travels back:
    its spectrum lies on the same lattice points in the reversed frame (u, -v,
    -normal), where it travels forward, and the surfaces that follow are met
    from their other side, as in ``propagation.Propagator``.
    ``transmission`` is "spectral" (``SpectralFresnel``, Fresnel resolved by
    incident direction), "local" (``LocalFresnel``, one local direction from
    the field's phase gradient) or a treatment with a ``transmit`` method, and
    a ``reflect`` method if the path reflects.
    ``max_sine`` is the band of plane waves the surface transport keeps and
    ``transport_tolerance`` the tolerance of its kernel and inverse. A curved
    mirror turns light by twice its slope: ``radiated_power_fraction`` of each
    report falls below one where the light that leaves exceeds that band; the
    missing share of amplitude is the square root of what it lacks.

    It is the check on ``propagation.Propagator``, not the method: it takes a
    sampled field or a PlaneSpectrum, whose lattice it transports, and returns
    the same Solution, whose ``reports`` are the treatment's and whose
    ``legs`` the (incident, outgoing) surface transports of each surface.
    """

    def __init__(
        self,
        system=(),
        *,
        transmission="spectral",
        max_sine=0.85,
        transport_tolerance=1e-10,
    ):
        self.system = wave_system(system)
        for element in self.system.elements:
            for region in (element.incident, element.outgoing):
                require_transparent(region, "the wave propagator", ALTERNATIVE)
        self.elements = self.system.elements
        self.region = self.system.region
        self.transmission = treatment(transmission)
        self._reflects = any(e.branch != "transmitted" for e in self.elements)
        if self._reflects and not hasattr(self.transmission, "reflect"):
            raise ValueError(
                "the path reflects light: the Fresnel treatment needs a reflect method"
            )
        if not 0 < max_sine < 1 or not 0 < transport_tolerance < 1:
            raise ValueError("max_sine and transport_tolerance must lie in (0, 1)")
        self.max_sine, self.transport_tolerance = max_sine, transport_tolerance
        self._key, self._legs, self._path = None, (), self.elements

    @guarded
    def __repr__(self):
        """Its system in one line, its Fresnel treatment and band."""
        return shorten(
            f"WavePropagator({self.system!r}, transmission={self.transmission!r}, "
            f"max_sine={number(self.max_sine)}, "
            f"transport_tolerance={number(self.transport_tolerance)})"
        )

    @guarded
    def __str__(self):
        return f"{self.system}\n{self!r}"

    def __call__(self, light):
        """The Solution for ``light``, a sampled field or a PlaneSpectrum."""
        source = check_incident(self._incident(light), self.region)
        legs = self._prepare(source)
        spectra, reports = [source], []
        for element, (incident, outgoing) in zip(self._path, legs):
            current = spectra[-1]
            distance = float(
                (incident.plane.frame.origin - current.plane.origin)
                @ current.plane.normal
            )
            current = PlaneTransport().spectrum(current, distance)
            if identity(element):
                # Equal-index transport is an identity, without a spectral cut
                # or finite-chart reconstruction of an already known solution.
                spectra.append(current.relabeled(element.outgoing))
                continue
            if element.branch == "transmitted":
                response = self.transmission.transmit(current, element, incident)
                trace = response.field
            else:
                response = self.transmission.reflect(current, element, incident)
                trace = turned_trace(response.field, outgoing)
            spectra.append(outgoing.radiate(trace))
            report = response.report
            if is_dataclass(report) and hasattr(report, "radiated_power_fraction"):
                fraction = radiated_fraction(trace, spectra[-1], outgoing)
                report = replace(report, radiated_power_fraction=fraction)
            reports.append(report)
        return Solution(tuple(spectra), self._path, tuple(reports), legs)

    def _incident(self, light):
        if isinstance(light, _Beam):
            raise TypeError(
                "a beam is light for propagation.Propagator, which carries it "
                "along its carrier; sample it on a CartesianGrid for wave transport"
            )
        if isinstance(light, (ElectricField, TransverseElectricField)):
            return sampled_spectrum(light, self.region)
        if not isinstance(light, PlaneSpectrum):
            raise TypeError("wave transport takes a sampled field or a PlaneSpectrum")
        return light

    def _oriented(self, source):
        """The elements with each surface in the view the light meets it in.

        Every surface lies on the lattice's axis (check_placement), so the
        view is the next one along it whose normal the light travels along:
        the surface, its reverse, or the far side of a closed one.
        """
        if not self._reflects:
            return self.elements
        axis = bd.asarray(source.plane.normal)
        sense, height = 1, -bd.inf
        found, elements = {}, []
        for index, element in enumerate(self.elements, 1):
            best = None
            for view in views(element.surface):
                if sense * float(view.frame.normal @ axis) <= 0:
                    continue
                vertex = view.points(bd.zeros((1, 2)))[0]
                at = float((vertex - source.plane.origin) @ axis) * sense
                if at > height + 1e-9 * source.wavelength0 and (
                    best is None or at < best[0]
                ):
                    best = (at, view)
            if best is None:
                raise ValueError(
                    f"the light does not meet element {index} after the one "
                    "before it: the path is out of order"
                )
            height, view = best
            key = _view_key(element.surface, view)
            elements.append(replace(element, surface=found.setdefault(key, view)))
            if element.branch != "transmitted":
                sense, height = -sense, -height
        return tuple(elements)

    def _prepare(self, source):
        """The incident and outgoing surface transports of every surface, reused."""
        grid, wavelength = source.grid, source.wavelength0
        if not isinstance(grid, CartesianGrid):
            raise TypeError("wave transport requires a CartesianGrid PlaneSpectrum")
        key = lattice_key(grid, wavelength)
        elements = self._path if key == self._key else self._oriented(source)
        # Placements are checked on every call, also when transports are reused.
        lattices = []
        for element in elements:
            check_placement((element,), grid, wavelength)
            lattices.append(grid)
            if element.branch != "transmitted":
                grid = turned_grid(grid)
        if key == self._key:
            return self._legs
        options = dict(max_sine=self.max_sine, tolerance=self.transport_tolerance)
        known, transports = {}, {}

        def transport(lattice, given, view, region):
            # A path that meets a surface again from the same side shares it.
            key = _view_key(given, view)
            view = known.setdefault(key, view)
            key += (region.name, (lattice.v + 0.0).tobytes())
            if key not in transports:
                plane = CartesianGrid(lattice.u, lattice.v, view.frame)
                transports[key] = SurfaceTransport(
                    plane, view, region, wavelength, **options
                )
            return transports[key]

        given = [e.surface for e in self.elements]
        for surface, element in zip(given, elements):
            known[_view_key(surface, element.surface)] = element.surface
        legs = []
        for surface, element, lattice in zip(given, elements, lattices):
            incident = transport(lattice, surface, element.surface, element.incident)
            view = element.surface
            if element.branch != "transmitted":
                # The light leaves on the side it came from: the surface's reverse.
                view, lattice = view.reversed(), turned_grid(lattice)
            outgoing = transport(lattice, surface, view, element.outgoing)
            legs.append((incident, outgoing))
        for (_, left), (right, _) in zip(legs, legs[1:]):
            depth = (right.grid.points - left.grid.points) @ left.plane.frame.normal
            if bd.any(depth <= 0):
                raise ValueError(
                    "successive surface charts intersect or are out of order"
                )
        self._key, self._legs, self._path = key, tuple(legs), elements
        return self._legs
