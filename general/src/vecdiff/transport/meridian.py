"""Axisymmetric eikonal transport: the map on one meridian, Hankel spectra per azimuthal order.

When the surfaces are surfaces of revolution about the incident field's axis
and the carrier is symmetric about it, the plane-surface-plane map is radial:
P at radius rho goes to P' at Phi(rho) on the same azimuth, and the carried
dyadic acts on the cylindrical components (E_rho, E_phi, E_z) by a matrix of
rho alone. Each azimuthal order m of the incident field is carried
separately along one meridian. On the output plane E_x + i E_y and
E_x - i E_y of order m are Hankel transforms of orders m + 1 and m - 1, and
E_z of order m follows from transversality. The leg is the lattice leg of
LatticeTransport on the meridian, with the same InterfaceMap and dyadic;
only the representation differs, and its cost grows linearly with the
radius instead of quadratically.

The transmitted spectrum is sampled in the polar angle theta of its plane
waves, kappa = k sin(theta): the obliquity 1/k_z of E_z and the phase k_z z
stay smooth up to grazing, so no spectral cutoff is imposed. Its panels
resolve every phase the representation can carry for the extent of the
carried field and of the region evaluated.
"""

from dataclasses import replace

import numpy as np

from vecdiff._backend import bd, to_numpy
from vecdiff._prescription import encounter
from vecdiff._printing import (
    block,
    fan,
    guarded,
    number,
    on_plane,
    sequence,
    shorten,
    travel,
)
from vecdiff.fields.beam_spectrum import BeamSpectrum
from vecdiff.fields.hankel_spectrum import (
    HankelSpectrum,
    check_coaxial,
    panel_legendre,
)
from vecdiff.geometry.frames import Frame
from vecdiff.sampling import PointGrid
from vecdiff.transport.dyadic import carried, encounter_indices, ray_weights
from vecdiff.transport.meridian_rays import MeridianRays, half_angle
from vecdiff.transport.rays import InterfaceMap, RefractedRays
from vecdiff.transport.report import TransportReport

# Gauss-Legendre panels on the reference plane: 71 nodes per 15 wavelengths
# of the transmitted medium, and no wider than 10 lambda0 (index below 1.5):
# where the map compresses, the carried phase can outrun the medium's
# wavenumber (the meniscus's rim planes need it in air).
_PLANE_PANEL, _PLANE_NODES = 15.0, 71
# More plane nodes than this means an edge ray almost parallel to the plane.
_MAX_PLANE_NODES = 50_000_000
# Rays are traced this many at a time: a RayMap takes about 0.8 kB per ray.
_BLOCK = 2**16
# A sampled incident field is read on rings of this many azimuths. Its weakest
# orders are dropped while together they hold at most _RING_FLOOR of it, and
# at most _MAX_ORDERS are kept; what is dropped counts as unsupported in the
# report, and beyond _RING_TOLERANCE the input is not axisymmetric at all.
_RING_SAMPLES, _MAX_ORDERS = 64, 16
_RING_FLOOR, _RING_TOLERANCE = 1e-5, 1e-2


def surfaces_of_revolution():
    from vecdiff.surfaces import (
        AxisymmetricSurface,
        CartesianOval,
        EvenAsphere,
        Plane,
        SphericalCap,
    )

    return (Plane, SphericalCap, EvenAsphere, AxisymmetricSurface, CartesianOval)


def of_revolution(surface):
    """Whether a surface, or the surface it is the reverse of, is one of revolution."""
    from vecdiff.surfaces import ReversedSurface

    if isinstance(surface, ReversedSurface):
        surface = surface.base
    return isinstance(surface, surfaces_of_revolution())


def turned_over(harmonics):
    """The harmonics of a field seen from the other side of its plane.

    In the reversed frame (u, -v, -n) the azimuth is -phi, the azimuthal unit
    vector -e_phi and the normal -n: order m becomes -m, with E_rho kept and
    E_phi, E_z negated.
    """
    return {-m: (rho, -phi, -z) for m, (rho, phi, z) in harmonics.items()}


def ring_harmonics(spectrum, plane, radii, measure, *, method="auto"):
    """{m: (E_rho, E_phi, E_z)} of a plane spectrum on rings, and the share left out.

    The rings are read at _RING_SAMPLES azimuths; ``measure`` is their
    rho d rho weight. The weakest orders are left out while their relative
    amplitude stays below _RING_FLOOR, and at most _MAX_ORDERS are kept; the
    relative amplitude of the rest is returned.
    """
    import importlib.util

    if method == "auto":
        method = "nufft" if importlib.util.find_spec("finufft") else "direct"

    count = _RING_SAMPLES
    phi = 2 * bd.pi * bd.arange(count) / count
    radial = bd.cos(phi)[:, None] * plane.u + bd.sin(phi)[:, None] * plane.v
    azimuthal = -bd.sin(phi)[:, None] * plane.u + bd.cos(phi)[:, None] * plane.v
    points = plane.origin + radii[:, None, None] * radial[None]
    E = spectrum.evaluate(PointGrid(points), method=method).electric.values
    components = bd.stack(
        (bd.sum(E * radial, -1), bd.sum(E * azimuthal, -1), E @ plane.normal), axis=-1
    )
    coefficients = bd.fft.fft(components, axis=1) / count
    m = np.rint(np.fft.fftfreq(count, 1 / count)).astype(int)
    energy = to_numpy(bd.sum(measure[:, None] * bd.sum(abs(coefficients) ** 2, -1), 0))
    rising = np.argsort(energy)
    dropped = np.cumsum(energy[rising]) <= _RING_FLOOR**2 * max(energy.sum(), 1e-300)
    keep = rising[~dropped][::-1][:_MAX_ORDERS]
    left = np.delete(energy, keep)
    share = float(np.sqrt(np.sum(left) / max(np.sum(energy), 1e-300)))

    return {
        int(m[j]): tuple(coefficients[:, j, axis] for axis in range(3)) for j in keep
    }, share


class MeridianTransport:
    """Eikonal leg across one surface of revolution, carried along a meridian.

    ``axis`` is the incident field's frame, whose normal is the symmetry
    axis; the reference planes sit ``offset`` from the surface vertex along
    it. ``window`` weights the carried rays as in LatticeTransport. The fan
    of carried rays ends where the surface stops supporting the carrier,
    where the window closes, or at ``reach`` (a sampled input's inscribed
    radius); the search for that edge starts from ``scale``. A surface that
    carries every ray, such as a plane under a collimated beam, leaves the
    edge to ``extent``, the radius where the incident field ends. After another
    leg ``carrier`` is that leg's ``outgoing_rays()``, and ``reach`` and
    ``scale`` are values of their parameter. The leg tabulates its own
    outgoing rays, by Newton steps with the analytic D Phi, and samples their
    parameter by Gauss-Legendre panels, none wider on the input or the output
    plane than the light there allows. It holds that table and no array of its
    nodes: their rays and dyadic are computed when they are asked for.
    ``branch`` is that of the encounter, as for LatticeTransport: a reflected leg's
    HankelSpectrum lies on the same plane, in the incident medium,
    travelling back. After a reflection the axis is turned over (its frame
    reversed, u, -v, -n) so that it follows the light; the incident field's
    harmonics are turned over with it (``turned_over``).
    """

    def __init__(
        self,
        encounter,
        carrier,
        axis,
        wavelength0,
        *,
        offset=0.0,
        window=None,
        reach=None,
        scale=None,
        extent=None,
    ):
        branch, n_incident, n_far = encounter_indices(encounter)
        surface = encounter.surface
        wavelength0 = float(wavelength0)

        if not of_revolution(surface):
            raise ValueError(
                f"{type(surface).__name__} is not a surface of revolution; "
                "axisymmetric transport takes Plane, SphericalCap, EvenAsphere, "
                "AxisymmetricSurface or CartesianOval; others take the lattice "
                "(a sampled field, or a beam with lattice=)"
            )

        check_coaxial(surface.frame, axis, wavelength0, "the surface")
        # A surface of revolution turned about its axis is itself: every
        # surface takes the axis frame's axes, so all meridians coincide.
        surface = replace(surface, frame=Frame(surface.frame.origin, axis.basis))
        self.encounter, self.carrier, self.wavelength0 = encounter, carrier, wavelength0
        self.window, self.branch = window, branch
        self.aperture = encounter.aperture
        reflected = branch != "transmitted"
        self.outgoing = encounter.outgoing
        self.direction = -1 if reflected else 1
        self.map = InterfaceMap(
            surface,
            carrier,
            n_incident,
            n_far,
            offset,
            branch="reflected" if reflected else "transmitted",
        )
        self.plane = Frame(
            surface.frame.origin + float(offset) * axis.normal, axis.basis
        )
        scale = float(
            next((v for v in (scale, reach) if v is not None), 100 * wavelength0)
        )
        if not isinstance(carrier, RefractedRays):
            self._check_carrier(scale)
        self._rim = self._fan(reach, scale, extent)
        # The fan's edge on the first plane of the family.
        self.edge = float(to_numpy(self._first(bd.asarray([self._rim]))[0])[0])
        self.image = float(self._table[1][-1])
        self._edges = self._panels()
        if self._count > _MAX_PLANE_NODES:
            raise ValueError(
                f"the carried fan's image reaches {self.image / wavelength0:.3g} "
                "wavelengths: its edge rays leave nearly parallel to the plane; "
                "bound the fan with a window"
            )
        self._rays = self._tabulate(self.map, self._table)
        u = self.image * (np.arange(1024) + 0.5) / 1024
        columns = self._rays.table(bd.asarray(u))
        reached = self._trace(columns[:, 4]).output[:, 0]
        self.residual = float(bd.max(bd.abs(reached - columns[:, 2])))

    def _panels(self):
        """Panel edges, as output radii: no panel is wider than _PLANE_PANEL
        wavelengths on the output plane, nor on the input plane."""
        radii, image, start = self._table
        widths = [
            _PLANE_PANEL * self.wavelength0 / max(n, 1.5)
            for n in (self.outgoing.material.n, self.map.n_incident)
        ]
        steps = np.maximum(np.diff(image) / widths[0], np.diff(start) / widths[1])
        steps += (image[0] / widths[0]) / len(steps)
        passed = np.r_[0.0, np.cumsum(steps)]
        count = max(1, int(np.ceil(passed[-1])))
        rho = np.interp(np.linspace(0, passed[-1], count + 1), passed, radii)
        # The same edges in the parameter of the outgoing rays.
        u = (rho * (image[-1] / radii[-1]) + np.interp(rho, radii, image)) / 2
        u[0], u[-1] = 0.0, image[-1]
        return u

    @property
    def _nodes(self):
        """(u, weights) of the quadrature over the outgoing rays."""
        return panel_legendre(self._edges, _PLANE_NODES)

    @property
    def _count(self):
        """How many nodes the quadrature has."""
        return (len(self._edges) - 1) * _PLANE_NODES

    @property
    def radius(self):
        """The radii of the nodes on the output plane."""
        return to_numpy(self._rays.table(bd.asarray(self._nodes[0]))[:, 2])

    @property
    def weights(self):
        """The dr weights of the nodes on the output plane."""
        u, weights = self._nodes
        return weights * to_numpy(self._rays.table(bd.asarray(u))[:, 3])

    @property
    def preimage(self):
        """The label of each node's ray, its radius on the family's first plane."""
        return to_numpy(self._rays.first(self._nodes[0])[0])

    @property
    def rays(self):
        """The RayMap of the nodes' rays, computed on each reading."""
        return self._meridian(self._rays.origin(self._nodes[0]))

    def outgoing_rays(self, reach=None):
        """The rays leaving this leg, for the next one: a MeridianRays.

        They cover the carried fan, or, for a ``reach`` beyond its image,
        what the surfaces carry up to there: past a stop's edge the next leg
        reads the light the edge diffracts.
        """
        if reach is None or reach <= self.image:
            return self._rays

        rim, map, step = self._rim, self.map, reach - self.image
        for _ in range(12):
            top = self._rim + step
            family = map.family
            if isinstance(family, MeridianRays) and top > family.top:
                map = map.carried_by(family.leg.outgoing_rays(top))
            radii = np.linspace(self._rim, top, 257)
            rays = self._trace(radii, map)
            alive = self._unfolded(rays)
            image = to_numpy(rays.output)[:, 0]
            alive[1:] &= np.diff(np.where(alive, image, np.nan)) > 0
            if not alive.all():
                first = int(np.argmin(alive))
                if first:
                    rim = self._bisect(
                        radii[first - 1],
                        radii[first],
                        lambda r: self._unfolded(self._trace(r, map)),
                    )
                break
            rim = top
            if image[-1] >= reach:
                break
            step *= 2

        if rim <= self._rim:
            return self._rays
        table = np.linspace(0.0, rim, 4097)
        return self._tabulate(
            map, (table, to_numpy(self._trace(table, map).output)[:, 0])
        )

    def _tabulate(self, map, table):
        """The rays leaving along ``map``: ``table`` holds radii and their images."""
        top = float(table[1][-1])
        scale = top / float(table[0][-1])

        def sample(u):
            radii = self._invert(u, map, table, scale)
            rays = self._trace(radii, map)
            t, bend = half_angle(rays, self.direction)
            image = to_numpy(rays.output)[:, 0]
            slope = to_numpy(rays.jacobian)[:, 0, 0]
            # d radii / d u of u = (scale radii + image) / 2.
            rate = 2 / (scale + slope)
            label, stretch = (to_numpy(a) for a in self._first(radii, map))
            columns = (t, bend * rate, image, slope * rate, radii, label)
            return np.stack((*columns, stretch * rate), -1)

        label = to_numpy(self._first(bd.asarray(table[0][-1:]), map)[0])[0]
        family = map.family
        turn = self._orientation()
        if isinstance(family, MeridianRays):
            turn *= family.turn
        return MeridianRays(
            self,
            map,
            sample,
            top,
            (float(table[0][-1]), float(label)),
            heading=self.direction,
            turn=turn,
        )

    @guarded
    def __repr__(self):
        """Its encounter, the fan's edge and image, its nodes and wavelength."""
        return shorten(
            f"MeridianTransport({encounter(self.encounter)}, fan edge "
            f"{number(self.edge)} -> image {number(self.image)}, "
            f"{self._count} plane nodes, wavelength0={number(self.wavelength0)})"
        )

    @guarded
    def __str__(self):
        """What it carries across, along which meridian, with which fan and aperture."""
        lines = [
            ("encounter", encounter(self.encounter)),
            ("branch", self.branch),
            (
                "outgoing",
                f"{self.outgoing.name!r}, travelling {travel(self.direction)}",
            ),
            ("reference plane", on_plane(self.plane)),
            ("fan edge", f"{number(self.edge)} on the input plane"),
            ("image radius", f"{number(self.image)} on the output plane"),
            ("plane nodes", str(self._count)),
            ("wavelength0", number(self.wavelength0)),
            ("fan", fan(self.window)),
            ("aperture", "none" if self.aperture is None else number(self.aperture)),
            ("Newton residual", number(self.residual, 3)),
            ("surface band", sequence(self.band)),
        ]
        return block("MeridianTransport: an eikonal leg along one meridian", lines)

    def footprint(self, count=4096, azimuths=16):
        """Points on the output plane and directions (global) of carried rays,
        the meridian's turned to ``azimuths`` azimuths about the axis."""
        nodes = self._nodes[0]
        keep = np.arange(0, len(nodes), max(1, len(nodes) * azimuths // count))
        rays = self._trace(self._rays.origin(nodes[keep]))
        output = to_numpy(rays.output)[:, 0]
        direction = to_numpy(rays.transmitted)
        frame = self.map.surface.frame
        basis, origin = to_numpy(frame.basis), to_numpy(frame.origin)
        points, directions = [], []
        for phi in 2 * np.pi * np.arange(azimuths) / azimuths:
            c, s = np.cos(phi), np.sin(phi)
            points.append(
                origin
                + np.c_[c * output, s * output, np.full(len(output), self.map.offset)]
                @ basis.T
            )
            turned = np.c_[
                c * direction[:, 0] - s * direction[:, 1],
                s * direction[:, 0] + c * direction[:, 1],
                direction[:, 2],
            ]
            directions.append(turned @ basis.T)
        return bd.asarray(np.concatenate(points)), bd.asarray(
            np.concatenate(directions)
        )

    def _trace(self, radii, map=None):
        """RayMap at input radii along the surface frame's u axis.

        The radii, and the derivatives of the map, are those of the incoming
        rays' own plane: this leg's input plane for a carrier, else the
        previous leg's output plane.
        """
        radii = bd.asarray(radii, dtype=float)
        map = self.map if map is None else map

        return map.forward(bd.stack((radii, bd.zeros_like(radii)), axis=-1))

    def _first(self, radii, map=None):
        """(label on the family's first plane, its slope) of incoming radii."""
        family = (self.map if map is None else map).family
        if isinstance(family, MeridianRays):
            return family.first(radii)
        radii = bd.asarray(radii, dtype=float)
        return radii, bd.ones_like(radii)

    def _meridian(self, radii):
        """RayMap at incoming radii, labelled on the first plane of the family."""
        rays = self._trace(radii)
        family = self.map.family
        if not isinstance(family, MeridianRays):
            return rays
        radii = bd.asarray(radii, dtype=float)
        label, slope = family.first(radii)
        axis = radii <= 1e-9 * family.top
        around = bd.where(axis, 1 / slope, radii / bd.where(axis, 1.0, label))
        scale = bd.stack((1 / slope, family.turn * around), axis=-1)[:, None]
        derivatives = (
            "jacobian",
            "start_jacobian",
            "surface_derivative",
            "transmitted_derivative",
        )
        return replace(
            rays,
            label=bd.stack((label, bd.zeros_like(label)), axis=-1),
            **{name: getattr(rays, name) * scale for name in derivatives},
        )

    def _check_carrier(self, scale):
        """The carrier must turn with the azimuth and keep to the meridians."""
        radii = scale * np.array([0.05, 0.3, 0.7, 1.0])
        phi = np.array([0.0, 0.9, 2.3, 4.4])
        c, s = np.cos(phi), np.sin(phi)
        local = np.stack(
            (
                np.outer(radii, c),
                np.outer(radii, s),
                np.full((len(radii), len(phi)), self.map.offset),
            ),
            axis=-1,
        )
        frame = self.map.surface.frame
        world = frame.origin + bd.asarray(local) @ frame.basis.T
        direction = to_numpy(self.carrier.directions(world) @ frame.basis)
        jacobian = to_numpy(
            bd.einsum(
                "ji,abjk,kl->abil",
                frame.basis,
                self.carrier.jacobians(world),
                frame.basis,
            )
        )
        turn = np.zeros((len(phi), 3, 3))
        turn[:, 0, 0] = turn[:, 1, 1] = c
        turn[:, 0, 1], turn[:, 1, 0], turn[:, 2, 2] = -s, s, 1
        expected = np.einsum("bij,aj->abi", turn, direction[:, 0])
        turned = np.einsum("bij,ajk,blk->abil", turn, jacobian[:, 0], turn)
        size = max(float(np.abs(jacobian).max()), 1e-300)

        if (
            np.abs(direction - expected).max() > 1e-10
            or np.abs(direction[:, 0, 1]).max() > 1e-10
            or np.abs(jacobian - turned).max() > 1e-10 * size
        ):
            raise ValueError(
                "the carrier is not symmetric about the incident field's axis"
            )

    def _orientation(self):
        """+1 if this plane's v axis is that of the incoming rays' plane, else -1."""
        first = self.map
        while first.family is not None:
            first = first.family.previous
            if isinstance(self.map.family, MeridianRays):
                break
        v = to_numpy(first.surface.frame.v) @ to_numpy(self.map.surface.frame.v)
        return 1.0 if v > 0 else -1.0

    def _unfolded(self, rays):
        """Rays the surface supports, before any caustic and on their own side.

        The meridian carries the rays that met no caustic on this leg: its
        map is inverted as an increasing function of the radius. A circle of
        the incoming plane maps to a circle of this one: radially outward,
        and turning the same way, or the other way where this plane's axes
        are those of the incoming one reversed.
        """
        start = to_numpy(rays.start_jacobian)
        return (
            to_numpy(rays.valid)
            & (to_numpy(rays.caustics) == 0)
            & (start[:, 0, 0] > 0)
            & (self._orientation() * start[:, 1, 1] > 0)
        )

    def _supported(self, radii):
        """Rays the surface supports and the window still weights."""
        labelled = callable(self.window)
        rays = self._meridian(radii) if labelled else self._trace(radii)
        valid = self._unfolded(rays if not labelled else self._trace(radii))
        supported = valid.copy()

        if valid.any():
            weight = to_numpy(
                ray_weights(self.window, rays.subset(bd.asarray(valid)), self.aperture)
            )
            supported[valid] = weight > 0

        return supported

    @staticmethod
    def _bisect(lo, hi, holds):
        """The last radius in [lo, hi) where ``holds``: 32 samples a round
        narrow the bracket 32 times."""
        for _ in range(10):
            samples = np.linspace(lo, hi, 34)[1:-1]
            inside = holds(samples)
            last = int(np.argmin(inside)) if not inside.all() else len(samples)
            lo = samples[last - 1] if last else lo
            hi = samples[last] if last < len(samples) else hi
        return lo

    def _fan(self, reach, scale, extent=None):
        """Input radius where the carried fan ends."""
        top = float(reach if reach is not None else 2 * scale)

        for _ in range(12):
            radii = np.linspace(0.0, top, 4097)
            supported = self._supported(radii)
            if not supported[0]:
                axial = self._trace(radii[:1])
                if bool(axial.valid[0]) and int(axial.caustics[0]) != 0:
                    raise ValueError(
                        "the carrier focuses inside this leg; the meridian leg "
                        "carries no rays through a focus: pass lattice= to carry "
                        "them on a lattice, or move the reference plane past the focus"
                    )
                if bool(axial.valid[0]) and float(axial.start_jacobian[0, 0, 0]) < 0:
                    raise ValueError(
                        "the light focuses between the previous leg and this one: "
                        "its rays reach this plane across the axis, which the "
                        "meridian does not carry; pass lattice= to carry them on "
                        "a lattice"
                    )
                raise ValueError("this surface does not carry the carrier's axial ray")
            if not supported.all():
                first = int(np.argmin(supported))
                edge = self._bisect(radii[first - 1], radii[first], self._supported)
                break
            if reach is not None:
                edge = top
                break
            top *= 2
        else:
            # Every radius is carried (a plane, or a surface far wider than
            # the field): the fan ends where the incident field does.
            if extent is None:
                raise ValueError(
                    "the surface carries the field at every radius searched and "
                    "the incident field declares no extent; bound the fan with "
                    "a window (a callable of the RayMap, on its label radius)"
                )
            edge = float(extent)

        table = np.linspace(0.0, edge, 4097)
        rays = self._trace(table)
        image, start = (to_numpy(a)[:, 0] for a in (rays.output, rays.start))

        if np.any(np.diff(image) <= 0) or np.any(np.diff(start) <= 0):
            raise ValueError(
                "the meridian map folds or crosses the axis inside the carried fan"
            )

        self._table = (table, image, start)
        heights = to_numpy(rays.surface_height)
        # The heights the surface spans where it carries light, in its frame.
        self.band = (float(heights.min()), float(heights.max()))
        self.boundary = float(max(0.0, heights.max() - self.map.offset))

        return float(edge)

    def _invert(self, u, map, table, scale):
        """Incoming radii of outgoing parameters u = (scale radius + image) / 2:
        table interpolation, then Newton steps."""
        radii, image = table[:2]
        rho = np.interp(u, (scale * radii + image) / 2, radii)
        limit = 8 * np.finfo(float).eps * radii[-1]
        active = np.ones(len(u), bool)

        for _ in range(30):
            index = np.flatnonzero(active)
            if not len(index):
                break
            rays = self._trace(rho[index], map)
            image = to_numpy(rays.output)[:, 0]
            slope = to_numpy(rays.jacobian)[:, 0, 0]
            step = (scale * rho[index] + image - 2 * u[index]) / (scale + slope)
            step = np.where(np.isfinite(step), step, 0.0)
            rho[index] = np.clip(rho[index] - step, 0.0, radii[-1])
            active[index[~(np.abs(step) > limit)]] = False

        return rho

    @property
    def _transfer(self):
        """The dyadic of every node, computed on each reading."""
        return self._dyadic(self.rays)

    def _dyadic(self, rays):
        """Rows E'_rho, E'_phi of the carried dyadic acting on (E_rho, E_phi, E_z)."""
        # On the meridian the TE axis n x s_i is the azimuthal direction; the
        # dyadic does not depend on its sign.
        s = bd.zeros(rays.incident.shape)
        s[:, 1] = 1.0
        k0 = 2 * bd.pi / self.wavelength0
        weight = (
            ray_weights(self.window, rays, self.aperture)
            * rays.flux
            * bd.exp(1j * k0 * rays.path)
        )
        columns = [
            carried(
                bd.broadcast_to(unit, rays.incident.shape),
                rays,
                s,
                self.map.n_incident,
                self.map.n_transmitted,
                self.branch,
            )
            for unit in bd.eye(3)
        ]

        return weight[:, None, None] * bd.stack(columns, axis=-1)[:, :2]

    def transmit(self, incident, *, method="auto"):
        """(HankelSpectrum of the outgoing region on the output plane, TransportReport).

        The outgoing region is the transmitted one, or for a reflected leg
        the incident one, the field travelling back.
        """
        from vecdiff.fields.spectrum import PlaneSpectrum

        if incident.region != self.encounter.incident:
            raise ValueError(
                "incident field must live in the encounter's incident region"
            )

        # Each node's ray comes from the table, and its image is the radius the
        # field is given at: the table's error moves the node, not the phase.
        nodes, widths = self._nodes
        blocks = []
        for start in range(0, len(nodes), _BLOCK):
            part = slice(start, start + _BLOCK)
            columns = self._rays.table(bd.asarray(nodes[part]))
            incoming = columns[:, 4]
            rays = (
                self._meridian(incoming)
                if callable(self.window)
                else self._trace(incoming)
            )
            # d rho' = (d r / d u) du on the output plane, and the input plane's
            # quadrature of the carried disk by the ratio of the derivatives.
            weights = bd.asarray(widths[part]) * columns[:, 3]
            measure = (
                weights
                * rays.start[:, 0]
                * rays.start_jacobian[:, 0, 0]
                / rays.jacobian[:, 0, 0]
            )
            blocks.append(
                (
                    rays.output[:, 0],
                    weights,
                    rays.start[:, 0],
                    measure,
                    self._dyadic(rays),
                )
            )
        image, weights, radii, measure, transfer = (
            bd.concatenate(parts) for parts in zip(*blocks)
        )
        del blocks

        if isinstance(incident, (BeamSpectrum, HankelSpectrum)):
            # Harmonics about the incident field's own axes, then about this
            # leg's, which follow the light and may be those turned over.
            own = incident.beam.frame if hasattr(incident, "beam") else incident.frame
            harmonics, power = incident.harmonics(
                Frame(self.plane.origin, own.basis), radii
            )
            if float(own.normal @ self.plane.normal) < 0:
                harmonics = turned_over(harmonics)
        elif isinstance(incident, PlaneSpectrum):
            harmonics, share = ring_harmonics(
                incident, self.plane, radii, measure, method=method
            )
            if share > _RING_TOLERANCE:
                raise ValueError(
                    "the sampled incident field is not a few azimuthal orders about "
                    f"the axis: {share:.1e} of it lies beyond {_MAX_ORDERS} orders"
                )
            lattice = incident.propagate(0.0).electric.values
            power = float(bd.sum(abs(lattice) ** 2)) * float(
                np.prod([float(d) for d in incident.grid.spacing])
            )
        else:
            raise TypeError(
                "axisymmetric transport takes a beam, a plane spectrum or a "
                "transmitted Hankel field"
            )

        held = (
            2
            * bd.pi
            * sum(
                bd.sum(measure * sum(abs(c) ** 2 for c in parts))
                for parts in harmonics.values()
            )
        )
        unsupported = float(np.sqrt(max(0.0, 1 - float(held) / max(power, 1e-300))))
        carried = {}

        for m, parts in harmonics.items():
            vector = bd.stack(parts, axis=-1)
            radial, azimuthal = (
                bd.sum(transfer[:, row] * vector, -1) for row in (0, 1)
            )
            carried[m] = (radial + 1j * azimuthal, radial - 1j * azimuthal)

        field = HankelSpectrum(
            self.plane,
            self.outgoing,
            self.wavelength0,
            image,
            weights,
            carried,
            self.direction,
        )
        report = TransportReport(unsupported, 0, self.residual, tuple(sorted(carried)))

        return field, report
