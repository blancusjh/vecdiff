"""Transmission and reflection at dielectric boundaries.

Planar scattering is exact mode by mode. Curved surfaces apply tangent-plane
Fresnel, of the transmitted or the reflected wave, to individual incident
directions (SpectralFresnel) or to one local direction (LocalFresnel)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from vecdiff._backend import bd, divide, to_numpy
from vecdiff._printing import call, guarded, number, shorten
from vecdiff.alternatives._directions import (
    direction_from_wavevector,
    reflected_direction,
    transmitted_direction,
)
from vecdiff.alternatives._fresnel import (
    _apply,
    apply_fresnel,
    fresnel_reflection_matrix,
    fresnel_transmission_matrix,
    interaction_basis,
)
from vecdiff.alternatives.surface_transfer import BandPlanCache
from vecdiff.fields import ElectricField, ElectromagneticField
from vecdiff.fields.spectrum import PlaneSpectrum, PlaneWaveExpansion
from vecdiff.fourier.nufft import phase_factor
from vecdiff.media import Z0
from vecdiff.media.absorption import ALTERNATIVE, require_transparent
from vecdiff.sampling.grids import Grid
from vecdiff.system import PlanarInterface


@dataclass(frozen=True, repr=False)
class InterfaceSolution:
    interface: PlanarInterface
    incident: PlaneWaveExpansion
    reflected: PlaneWaveExpansion
    transmitted: PlaneWaveExpansion
    incident_side: str

    @guarded
    def __repr__(self):
        """Its interface, the side lit and the number of modes of each wave."""
        counts = ", ".join(
            f"{name} {len(getattr(self, name).wavevectors)}"
            for name in ("incident", "reflected", "transmitted")
        )
        return shorten(
            f"InterfaceSolution({self.interface!r}, lit from {self.incident_side}, "
            f"modes: {counts})"
        )

    def evaluate(self, grid: Grid, *, side):
        """Total E/H in one half-space. The side is required for boundary traces."""

        if side not in ("minus", "plus"):
            raise ValueError("side must be 'minus' or 'plus'")

        frame = self.interface.frame
        signed_distance = (grid.points - frame.origin) @ frame.normal
        coordinate_scale = max(
            1.0, float(bd.max(bd.abs(grid.points))), float(bd.max(bd.abs(frame.origin)))
        )
        tolerance = 32 * np.finfo(float).eps * coordinate_scale

        if (side == "minus" and bd.any(signed_distance > tolerance)) or (
            side == "plus" and bd.any(signed_distance < -tolerance)
        ):
            raise ValueError("observation points lie outside the requested half-space")

        if side != self.incident_side:
            return self.transmitted.evaluate(grid)

        incident = self.incident.evaluate(grid)
        reflected = self.reflected.evaluate(grid)

        return ElectromagneticField(
            ElectricField(
                grid,
                self.incident.wavelength0,
                incident.electric.values + reflected.electric.values,
            ),
            incident.magnetic + reflected.magnetic,
        )


def scatter_plane(incident, interface):
    """Scatter every mode, preserving coherent phase and both branches.

    Incident evanescent modes are outside this first implementation's domain.
    Transmitted evanescent waves under TIR are retained. Exact grazing and
    critical incidence require a separate limiting treatment and are rejected.
    """

    if isinstance(incident, PlaneSpectrum):
        incident = incident.expansion

    if not isinstance(incident, PlaneWaveExpansion) or not isinstance(
        interface, PlanarInterface
    ):
        raise TypeError("expected a plane spectrum and PlanarInterface")

    for region in (interface.minus, interface.plus):
        require_transparent(region, "scatter_plane", ALTERNATIVE)
    if incident.region == interface.minus:
        normal, destination, side = interface.frame.normal, interface.plus, "minus"
    elif incident.region == interface.plus:
        normal, destination, side = -interface.frame.normal, interface.minus, "plus"
    else:
        raise ValueError("incident region is not adjacent to the interface")

    occupied = bd.any(incident.amplitudes != 0, axis=-1)
    k = incident.wavevectors[occupied]
    amplitudes = incident.amplitudes[occupied]

    phase = phase_factor(k, (interface.frame.origin - incident.origin)[None, :])[0]
    amplitudes = amplitudes * phase[:, None]
    vacuum_wavenumber = 2 * bd.pi / incident.wavelength0
    incident_index = incident.region.material.n
    transmitted_index = destination.material.n

    direction_incident = direction_from_wavevector(
        k, vacuum_wavenumber * incident_index
    )
    direction_transmitted = transmitted_direction(
        direction_incident, normal, incident_index, transmitted_index
    )
    direction_reflected = reflected_direction(direction_incident, normal)

    transmission = fresnel_transmission_matrix(
        direction_incident,
        direction_transmitted,
        normal,
        incident_index,
        transmitted_index,
    )
    reflection = fresnel_reflection_matrix(
        direction_incident,
        direction_transmitted,
        normal,
        incident_index,
        transmitted_index,
    )

    electric_transmitted = apply_fresnel(amplitudes, transmission)
    electric_reflected = apply_fresnel(amplitudes, reflection)

    wavevector_transmitted = (
        vacuum_wavenumber * transmitted_index * direction_transmitted
    )
    wavevector_reflected = vacuum_wavenumber * incident_index * direction_reflected

    def make(vectors, values, region):
        return PlaneWaveExpansion(
            vectors, values, interface.frame.origin, incident.wavelength0, region
        )

    return InterfaceSolution(
        interface,
        make(k, amplitudes, incident.region),
        make(wavevector_reflected, electric_reflected, incident.region),
        make(wavevector_transmitted, electric_transmitted, destination),
        side,
    )


@dataclass(frozen=True)
class TransmissionReport:
    retained_modes: int
    omitted_modal_l2: float
    transport_ranks: tuple[int, ...]
    # Power the outgoing spectrum holds over the flux of the surface trace.
    radiated_power_fraction: float | None = None
    # Share of the surface field beyond the edge of the face, or outside the hole.
    cut_relative_amplitude: float = 0.0
    # Share of the computed surface field removed where no light arrives.
    unlit_removed_relative_amplitude: float = 0.0


@dataclass(frozen=True)
class Transmission:
    """E/H of the wave that leaves (transmitted or reflected) on the interface,
    before outgoing reconstruction."""

    field: ElectromagneticField
    report: TransmissionReport | LocalTransmissionReport


def _indices(interface, branches):
    """(n1, n2) of an encounter on one of ``branches``; n2 None at a mirror."""
    if interface.branch not in branches:
        method = {"transmitted": "transmit"}.get(interface.branch, "reflect")
        raise ValueError(f"a {interface.branch} encounter is carried by {method}()")
    far = interface.far
    return interface.incident.material.n, None if far is None else far.material.n


def _spread(values, reach):
    """The largest of ``values`` (v, u) within ``reach`` samples along each axis."""
    for axis in (0, 1):
        count = values.shape[axis]
        # Windows of 1, 3, 7, ... samples; a longer step would skip the rim.
        covered = 0
        while covered < min(reach, count - 1):
            step = min(covered + 1, reach - covered, count - 1)
            padded = bd.zeros(
                tuple(n + 2 * step * (a == axis) for a, n in enumerate(values.shape))
            )
            inner = [slice(None)] * 2
            inner[axis] = slice(step, step + count)
            padded[tuple(inner)] = values
            for start in (0, 2 * step):
                inner[axis] = slice(start, start + count)
                values = bd.maximum(values, padded[tuple(inner)])
            covered += step
    return values


# The most a boundary raises the field, with a margin: |t_p| <= 2 n1 / n2.
_LARGEST_GAIN = 4.0


def _unlit_removed(out, wave, transport):
    """``out`` held to what the incident field near each point can give, in place.

    The partial waves of the interpolation nodes light the whole chart and
    cancel where the light does not go, but only while the response is smooth
    in direction. Where a steep, unlit part of the face passes the critical
    angle for some nodes they leave false light, orders above the incident
    field. The outgoing E is limited there to _LARGEST_GAIN times the largest
    incident transverse E within a wavelength, which holds a null of
    interfering waves. Returns the share of amplitude removed.
    """
    shape = transport.plane.shape
    wavelength = 2 * bd.pi / transport.k
    reach = int(bd.ceil(wavelength / min(transport.plane.spacing)))
    limit = bd.linalg.norm(wave, axis=-1).reshape(shape)
    limit = _LARGEST_GAIN * _spread(limit, reach).ravel()
    size = bd.linalg.norm(out[:, :3], axis=-1)
    scale = bd.minimum(limit / bd.maximum(size, 1e-300), 1.0)
    weights = transport.grid.weights.ravel()
    total = float(bd.sum(weights * size**2))
    removed = float(bd.sum(weights * (size * (1 - scale)) ** 2))
    out *= scale[:, None]
    return float(np.sqrt(removed / max(total, 1e-300)))


REFLECTED = ("reflected", "mirror")


class SpectralFresnel:
    """Apply local tangent-plane Fresnel separately to incident directions.

    Inputs are forward propagating PlaneSpectra on the incident transport grid.
    `angular_limit` bounds each local transverse direction coordinate; `cutoff`
    is relative modal amplitude. Removed modal L2 is always reported, and so is
    the false light the interpolation leaves where none arrives, which is removed. The exit
    interpolation uses a fine central patch and coarser outer patches. Plans
    are cached for fixed geometry/material/wavelength and modal support.

    ``transmit`` gives the refracted wave of a system.Refraction and ``reflect``
    the reflected wave of a system.Reflection (a boundary, whose medium behind
    may absorb, or an ideal mirror), by the same decomposition.

    ``coefficients="unity"`` sets t_s=t_p=1 for a vector unity-transmission control
    (a reflection then has the ideal mirror's amplitudes, of modulus one).
    Refraction, polarization rotation, E/H completion and transport stay the
    same; this does not replace vector transport with a scalar Helmholtz solver.
    """

    @guarded
    def __repr__(self):
        """Its coefficients, angular nodes and limits, and cutoff."""
        return call(
            "SpectralFresnel",
            coefficients=repr(self.coefficients),
            nodes=self.nodes,
            outer_nodes=self.outer_nodes,
            central_width=number(self.central_width),
            angular_limit=number(self.angular_limit),
            cutoff=number(self.cutoff),
        )

    def __init__(
        self,
        *,
        nodes=18,
        outer_nodes=6,
        central_width=0.3,
        angular_limit=0.65,
        cutoff=1e-7,
        workers=2,
        threads=None,
        cache_bytes=1024**3,
        coefficients="fresnel",
    ):
        if coefficients not in ("fresnel", "unity"):
            raise ValueError("coefficients must be 'fresnel' or 'unity'")
        if (
            not isinstance(nodes, int)
            or not isinstance(outer_nodes, int)
            or min(nodes, outer_nodes) < 2
        ):
            raise ValueError("angular node counts must be integers >= 2")
        if not 0 < central_width < angular_limit < 1 / bd.sqrt(2):
            raise ValueError("require 0 < central_width < angular_limit < 1/sqrt(2)")
        if not 0 <= cutoff < 1:
            raise ValueError("modal cutoff must lie in [0, 1)")
        self.nodes, self.outer_nodes = nodes, outer_nodes
        self.coefficients = coefficients

        self.central_width, self.angular_limit, self.cutoff = (
            central_width,
            angular_limit,
            cutoff,
        )
        self.threads = threads or os.cpu_count() or 1
        self._plans = BandPlanCache(workers=workers, cache_bytes=cache_bytes)

    def transmit(self, spectrum, interface, transport):
        """Return coherent transmitted E/H; no single resultant ray is inferred."""
        return self._interact(spectrum, interface, transport, ("transmitted",))

    def reflect(self, spectrum, interface, transport):
        """Return coherent reflected E/H on the interface, on its incident side."""
        return self._interact(spectrum, interface, transport, REFLECTED)

    def _interact(self, spectrum, interface, transport, branches):
        from scipy.interpolate import BarycentricInterpolator  # lazy: slow to import

        if not isinstance(spectrum, PlaneSpectrum):
            raise TypeError("direction-resolved Fresnel requires a PlaneSpectrum")
        n1, n2 = _indices(interface, branches)
        modes = spectrum.expansion
        before = interface.incident
        if modes.region != before or transport.region != before:
            raise ValueError(
                "spectrum and incident transport must belong to the encounter's "
                "incident region"
            )
        if modes.wavelength0 != transport.wavelength0:
            raise ValueError("spectrum and transport wavelengths differ")
        if transport.surface is not interface.surface:
            raise ValueError("transport must evaluate this interface surface")
        if spectrum.grid.shape != transport.plane.shape or not bd.allclose(
            spectrum.grid.points,
            transport.plane.points,
            rtol=0,
            atol=1e-12 * modes.wavelength0,
        ):
            raise ValueError("spectrum must use the incident transport plane")
        basis = transport.plane.frame.basis
        k = modes.wavevectors @ basis
        occupied = bd.any(modes.amplitudes != 0, axis=-1)
        if bd.any(abs(k[occupied].imag) > 1e-12 * transport.k) or bd.any(
            k[occupied, 2].real <= 0
        ):
            raise ValueError(
                "incident evanescent/backward waves require a different transport model"
            )
        if interface.branch == "transmitted" and n1 == n2:
            return Transmission(
                transport.forward(spectrum),
                TransmissionReport(int(occupied.sum()), 0.0, (transport.rank,)),
            )
        magnitude = bd.linalg.norm(modes.amplitudes, axis=-1)
        direction_xy = k[:, :2].real / transport.k
        keep = (magnitude > self.cutoff * magnitude.max()) & (
            bd.max(abs(direction_xy), axis=-1) <= self.angular_limit
        )
        omitted = float(
            bd.linalg.norm(magnitude[~keep]) / max(bd.linalg.norm(magnitude), 1e-300)
        )
        out = bd.zeros((transport.size, 6), complex)
        incident = bd.zeros((transport.size, 2), complex)
        ranks = []
        unlit = 0.0
        if bd.any(keep):
            if bd.any(keep & ~transport.active.ravel()):
                raise ValueError(
                    "retained modes exceed the incident transport bandwidth"
                )
            wavevectors = k[keep].real
            d = wavevectors / bd.linalg.norm(wavevectors, axis=-1, keepdims=True)
            a = modes.amplitudes[keep] @ basis
            bounds = bd.max(abs(d[:, :2]), axis=0) * (1 + 1e-12)
            normals = transport.grid.normals.reshape(-1, 3) @ basis
            edges = [bd.array([-v, v]) for v in bounds]
            # Beyond a rarer medium the response has a critical angle.
            critical = n2 is not None and not isinstance(n2, complex) and n1 > n2
            if critical:
                c = self.central_width
                edges = [
                    bd.array([-v, -c, c, v]) if v > c else bd.array([-v, v])
                    for v in bounds
                ]
            for tx in range(len(edges[0]) - 1):
                for ty in range(len(edges[1]) - 1):
                    lo = bd.array([edges[0][tx], edges[1][ty]])
                    hi = bd.array([edges[0][tx + 1], edges[1][ty + 1]])
                    select = bd.all(
                        (d[:, :2] >= lo) & ((d[:, :2] < hi) | (lo == hi)), axis=-1
                    )
                    if not bd.any(select):
                        continue
                    central = bd.all(lo >= -self.central_width - 1e-7) and bd.all(
                        hi <= self.central_width + 1e-7
                    )
                    nt = self.nodes if central or not critical else self.outer_nodes
                    cheb = bd.cos(bd.pi * (bd.arange(nt) + 0.5) / nt)
                    axes, weights = [], []
                    for j in range(2):
                        if hi[j] == lo[j]:
                            axes.append(bd.array([lo[j]]))
                            weights.append(bd.ones((int(select.sum()), 1)))
                        else:
                            axis = cheb * (hi[j] - lo[j]) / 2 + (hi[j] + lo[j]) / 2
                            axes.append(axis)
                            weights.append(
                                bd.asarray(
                                    BarycentricInterpolator(
                                        to_numpy(axis), np.eye(nt), axis=0
                                    )(to_numpy(d[select, j]))
                                )
                            )
                    ids = bd.flatnonzero(keep)[select]
                    plan = self._plans.plan(transport, ids)
                    ranks.append(plan.rank)
                    amplitudes = a[select, :2] * transport.size

                    def node(index, axes=axes, weights=weights, ids=ids, plan=plan):
                        ix, iy = index
                        x, y = axes[0][ix], axes[1][iy]
                        direction = bd.array([x, y, bd.sqrt(1 - x * x - y * y)])
                        lattice = bd.zeros((transport.size, 2), complex)
                        lattice[ids] = (
                            amplitudes
                            * (weights[0][:, ix] * weights[1][:, iy])[:, None]
                        )
                        wave = plan(
                            lattice.reshape(transport.plane.shape + (2,))
                        ).reshape(-1, 2)
                        response = _apply(
                            direction,
                            normals,
                            n1,
                            n2,
                            wave,
                            interface.branch,
                            self.coefficients,
                        )
                        return response, wave

                    # Nodes are independent; summing in node order keeps the
                    # result identical to a serial loop.
                    # Batches bound the number of pending node fields in memory.
                    indices = list(bd.ndindex(len(axes[0]), len(axes[1])))
                    batch = 2 * self.threads
                    with ThreadPoolExecutor(self.threads) as pool:
                        for start in range(0, len(indices), batch):
                            for contribution, wave in pool.map(
                                node, indices[start : start + batch]
                            ):
                                out += contribution
                                incident += wave
            unlit = _unlit_removed(out, incident, transport)
        shape = transport.grid.shape + (3,)
        field = ElectromagneticField(
            ElectricField(
                transport.grid, modes.wavelength0, (out[:, :3] @ basis.T).reshape(shape)
            ),
            (out[:, 3:] @ basis.T).reshape(shape) / Z0,
        )
        return Transmission(
            field,
            TransmissionReport(
                int(keep.sum()),
                omitted,
                tuple(ranks),
                unlit_removed_relative_amplitude=unlit,
            ),
        )


@dataclass(frozen=True)
class LocalTransmissionReport:
    """Single-direction diagnostics, not estimates of physical field error."""

    retained_modes: int
    omitted_modal_l2: float
    transport_ranks: tuple[int, ...]
    eikonal_relative_residual: float
    longitudinal_relative_amplitude: float
    dark_samples: int
    discarded_surface_relative_amplitude: float
    radiated_power_fraction: float | None = None
    # Share of the surface field beyond the edge of the face, or outside the hole.
    cut_relative_amplitude: float = 0.0


class LocalFresnel:
    r"""Pointwise Fresnel using an internally estimated vector phase gradient.

    k_eff = Im(sum_c conj(E_c) grad(E_c)) / sum_c |E_c|².
    Spatial derivatives are computed from the incident modal representation,
    then restricted to the surface. This equals the phase gradient for a
    common scalar phase and real vector envelope; general polarization and
    interfering branches can violate that assumption. Eikonal magnitude and
    longitudinal-field residuals are checked before using the direction.

    This is a single-branch approximation, not an automatic branch separator.
    No Poynting direction or user-supplied eikonal is used. Dark samples are
    zeroed below the relative amplitude cutoff. The dyadic projects onto the
    inferred incident polarization plane; that loss is explicitly reported.
    ``transmit`` serves a system.Refraction and ``reflect`` a system.Reflection.
    """

    def __init__(
        self,
        *,
        validity_tolerance=0.1,
        cutoff=1e-6,
        coefficients="fresnel",
        modal_cutoff=1e-7,
        angular_limit=0.65,
    ):
        if not 0 < validity_tolerance < 1 or not 0 <= cutoff < 1:
            raise ValueError(
                "local validity tolerance and cutoff must lie in (0, 1) and [0, 1)"
            )
        if coefficients not in ("fresnel", "unity"):
            raise ValueError("coefficients must be 'fresnel' or 'unity'")
        self.validity_tolerance = validity_tolerance
        self.cutoff, self.coefficients = cutoff, coefficients
        if not 0 <= modal_cutoff < 1 or not 0 < angular_limit < 1:
            raise ValueError("invalid local incident angular band or modal cutoff")
        self.modal_cutoff, self.angular_limit = modal_cutoff, angular_limit

    @guarded
    def __repr__(self):
        """Its coefficients, validity tolerance, cutoffs and angular limit."""
        return call(
            "LocalFresnel",
            coefficients=repr(self.coefficients),
            validity_tolerance=number(self.validity_tolerance),
            cutoff=number(self.cutoff),
            modal_cutoff=number(self.modal_cutoff),
            angular_limit=number(self.angular_limit),
        )

    def transmit(self, spectrum, interface, transport):
        """Transmitted E/H on the interface along the inferred direction."""
        return self._interact(spectrum, interface, transport, ("transmitted",))

    def reflect(self, spectrum, interface, transport):
        """Reflected E/H on the interface along the inferred direction."""
        return self._interact(spectrum, interface, transport, REFLECTED)

    def _interact(self, spectrum, interface, transport, branches):
        n1, n2 = _indices(interface, branches)
        if (
            transport.surface is not interface.surface
            or spectrum.expansion.region != interface.incident
        ):
            raise ValueError("local Fresnel requires the incident interface transport")
        modes = spectrum.expansion
        magnitude = bd.linalg.norm(modes.amplitudes, axis=-1)
        k = modes.wavevectors @ transport.plane.frame.basis
        occupied = magnitude > 0
        if bd.any(abs(k[occupied].imag) > 1e-12 * transport.k) or bd.any(
            k[occupied, 2].real <= 0
        ):
            raise ValueError(
                "local Fresnel requires forward propagating incident modes"
            )
        keep = (
            (magnitude > self.modal_cutoff * magnitude.max())
            & (bd.max(abs(k[:, :2].real / transport.k), axis=-1) <= self.angular_limit)
            & transport.active.ravel()
        )
        omitted = float(
            bd.linalg.norm(magnitude[~keep]) / max(bd.linalg.norm(magnitude), 1e-300)
        )
        retained = PlaneSpectrum(
            spectrum.grid,
            replace(modes, amplitudes=bd.where(keep[:, None], modes.amplitudes, 0)),
        )
        electric, derivative = transport.electric_jet(retained)
        intensity = bd.sum(abs(electric) ** 2, axis=-1)
        lit = intensity > self.cutoff**2 * intensity.max()
        wavevector = divide(
            bd.imag(bd.sum(electric.conj()[..., :, None] * derivative, axis=-2)),
            intensity[..., None],
            lit[..., None],
        )
        length = bd.linalg.norm(wavevector, axis=-1)
        if bd.any(lit & (length <= 1e-12 * transport.k)):
            raise ValueError(
                "local phase gradient is undefined in an illuminated region; use the spectral treatment"
            )
        direction = divide(wavevector, length[..., None], lit[..., None])
        direction[~lit] = transport.plane.frame.normal
        weights = intensity * transport.grid.weights * lit
        total = max(float(weights.sum()), 1e-300)
        eikonal = float(
            bd.sqrt(bd.sum(weights * (length / transport.k - 1) ** 2) / total)
        )
        longitudinal = bd.sum(direction * electric, axis=-1)
        projection = float(
            bd.sqrt(
                bd.sum(abs(longitudinal) ** 2 * transport.grid.weights * lit) / total
            )
        )
        if max(eikonal, projection) > self.validity_tolerance:
            raise ValueError(
                f"local single-direction approximation failed: eikonal residual={eikonal:.3g}, "
                f"longitudinal amplitude={projection:.3g}; use the spectral treatment"
            )
        cosine = bd.sum(direction * transport.grid.normals, axis=-1)
        # Faint light an edge diffracts may graze the next face: it is dropped
        # with the dark samples. More than that has no single forward direction.
        grazing = lit & (cosine <= 1e-10)
        unsupported = float(bd.sqrt(weights[grazing].sum() / total))
        if unsupported > 0.01 * self.validity_tolerance:
            raise ValueError(
                "local Fresnel requires forward, non-grazing incidence on the surface; "
                f"unsupported relative amplitude={unsupported:.3g}"
            )
        lit = lit & ~grazing
        direction[grazing] = transport.plane.frame.normal
        s, pi, po, do, a_s, a_p, n_o = interaction_basis(
            direction,
            transport.grid.normals,
            n1,
            n2,
            interface.branch,
            self.coefficients,
        )
        leaving = (a_s * bd.sum(s * electric, axis=-1))[..., None] * s + (
            a_p * bd.sum(pi * electric, axis=-1)
        )[..., None] * po
        leaving[~lit] = 0
        field = ElectromagneticField(
            ElectricField(transport.grid, spectrum.expansion.wavelength0, leaving),
            n_o / Z0 * bd.cross(do, leaving),
        )
        report = LocalTransmissionReport(
            int(keep.sum()),
            omitted,
            (transport.rank,),
            eikonal,
            projection,
            int(bd.count_nonzero(~lit)),
            float(
                bd.sqrt(
                    bd.sum(intensity[~lit] * transport.grid.weights[~lit])
                    / max(bd.sum(intensity * transport.grid.weights), 1e-300)
                )
            ),
        )
        return Transmission(field, report)
