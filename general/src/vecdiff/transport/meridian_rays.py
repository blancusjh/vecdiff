"""The rays leaving one meridian leg, tabulated on its output plane.

The rays of an axisymmetric leg are a curve: the radius r where each crosses
the output plane and its direction (sin theta, 0, +-cos theta). A MeridianRays
holds that curve on Chebyshev panels, refined until their last coefficients
reach roundoff, so a later leg follows its rays from the plane before it and
not from the first surface: the cost of a leg does not grow with the number
of legs behind it. The table resolves the surfaces, not the wavelength; a few
hundred nodes serve an aperture of any size.

The curve's parameter u is half the sum of r and the leg's own parameter
(for its first leg, the input radius), scaled to one range. Where the output
plane touches a caustic r stands still as the input radius goes on, and at
the critical angle the input radius stands still as r goes on; u grows
through both, and every column is smooth in it.
"""

import numpy as np

from vecdiff._backend import bd, to_numpy
from vecdiff._printing import guarded, number, shorten
from vecdiff.transport.rays import RefractedRays

_NODES = 20
_FIRST_PANELS, _MAX_ROUNDS = 8, 48
# A panel is refined while its last coefficients exceed the tolerance and
# still fall: below _PLATEAU, a tail that one bisection does not lower by
# _FALL is the roundoff of the samples (a tabulated surface is that smooth).
_PLATEAU, _FALL = 1e-9, 1.5
# A surface splined through thousands of knots takes about a panel for each.
_MAX_PANELS = 2**14


class UnresolvedRays(ValueError):
    """The rays leaving a plane are not a smooth family: some are lost."""


class PanelTable:
    """Smooth functions of u on [0, top], as Chebyshev series on bisected panels.

    ``sample(u)`` gives the functions at increasing u (M,) as columns
    (M, C), and ``tolerance`` (C,) the size of the last coefficients at which
    a panel is resolved. ``residual`` is the largest tail kept, in units of
    its tolerance. Values that are not finite, or that no refinement
    resolves, raise UnresolvedRays.
    """

    def __init__(self, sample, top, tolerance):
        k = np.arange(_NODES)
        angle = np.pi * (k + 0.5) / _NODES
        nodes = -np.cos(angle)
        # Coefficients c_j = (2 - [j = 0]) / N sum_k f(x_k) T_j(x_k).
        transform = 2 / _NODES * np.cos(np.outer(k, np.pi - angle))
        transform[0] /= 2
        tolerance = np.asarray(tolerance, dtype=float)

        edges = np.linspace(0.0, top, _FIRST_PANELS + 1)
        lo, hi = edges[:-1], edges[1:]
        before = np.full(len(lo), np.inf)
        kept, self.residual = [], 0.0

        for level in range(_MAX_ROUNDS):
            u = (lo + hi)[:, None] / 2 + (hi - lo)[:, None] / 2 * nodes
            values = sample(u.ravel()).reshape(len(lo), _NODES, -1)
            if not np.isfinite(values).all() or len(lo) > _MAX_PANELS:
                raise UnresolvedRays(
                    "the rays leaving the plane are not a smooth family: some are "
                    "lost near the edge of the fan, or the surface is rough there "
                    "(a table read beyond its last point); bound the fan with a "
                    "window, a Stop or the surface's edge"
                )
            series = np.einsum("jk,pkc->pjc", transform, values)
            tail = np.max(np.abs(series[:, -3:]).max(axis=1) / tolerance, axis=1)
            size = np.max(np.abs(values).max(axis=(0, 1)) / tolerance)
            resolved = (tail <= 1) | (
                (tail <= _PLATEAU * size) & (tail * _FALL > before)
            )
            if level == _MAX_ROUNDS - 1:
                resolved[:] = True
            kept.append((lo[resolved], hi[resolved], series[resolved]))
            self.residual = max(self.residual, float(tail[resolved].max(initial=0.0)))
            lo, hi, before = lo[~resolved], hi[~resolved], tail[~resolved]
            if not len(lo):
                break
            middle = (lo + hi) / 2
            lo, hi = np.c_[lo, middle].ravel(), np.c_[middle, hi].ravel()
            before = np.repeat(before, 2)

        lo, hi, series = (np.concatenate(part) for part in zip(*kept))
        order = np.argsort(lo)
        self.top = float(top)
        self.panels = len(lo)
        self._inner = bd.asarray(lo[order][1:])
        self._middle = bd.asarray((lo + hi)[order] / 2)
        self._half = bd.asarray((hi - lo)[order] / 2)
        self._series = bd.asarray(series[order])

    def __call__(self, u):
        """The columns (M, C) at u (M,), by Clenshaw's recurrence."""
        panel = bd.searchsorted(self._inner, u, side="right")
        x = ((u - self._middle[panel]) / self._half[panel])[:, None]
        older = newer = 0.0
        for j in range(_NODES - 1, 0, -1):
            older, newer = newer, self._series[panel, j] + 2 * x * newer - older
        return self._series[panel, 0] + x * newer - older


class MeridianRays(RefractedRays):
    """The rays that left a leg, labelled by the parameter u of their curve.

    ``previous`` is the leg's InterfaceMap and ``sample(u)`` gives columns
    t = tan(theta / 2), dt / du, the radius r on the leg's output plane,
    dr / du, the leg's own parameter, the label on the first plane of the
    family and its slope d label / du, for 0 <= u <= ``top``; ``sizes`` are
    the largest leg parameter and label. ``heading`` is the sign of the rays'
    direction along the plane's normal, ``turn`` -1 where the plane's v axis
    is opposite to the first plane's, and ``leg`` the leg they left. Beyond
    ``top``, which is also the largest r, there are no rays.
    """

    def __init__(self, leg, previous, sample, top, sizes, *, heading=1, turn=1):
        super().__init__(previous)
        own, label = sizes
        self.table = PanelTable(
            sample,
            top,
            [
                1e-14,
                1e-12 / top,
                1e-14 * top,
                1e-12,
                1e-14 * own,
                1e-14 * label,
                1e-12 * label / top,
            ],
        )
        self.leg, self.top = leg, float(top)
        self.heading, self.turn = heading, turn

    @guarded
    def __repr__(self):
        """The surface the rays left, how far they reach and the table's size."""
        return shorten(
            f"MeridianRays(from {self.previous.surface!r}, to r={number(self.top)}, "
            f"{self.table.panels} panels)"
        )

    def origin(self, u):
        """The leg's own parameter of the rays u."""
        return self.table(bd.asarray(u, dtype=float))[:, 4]

    def first(self, u):
        """(label on the family's first plane, d label / du) of the rays u."""
        columns = self.table(bd.asarray(u, dtype=float))
        return columns[:, 5], columns[:, 6]

    def at(self, radius):
        """The parameter u of the ray that crosses the plane at ``radius``."""
        if radius >= self.top:
            return self.top
        lo, hi = 0.0, self.top
        for _ in range(8):
            u = np.linspace(lo, hi, 257)
            r = to_numpy(self.table(bd.asarray(u))[:, 2])
            index = int(np.clip(np.searchsorted(r, radius), 1, 256))
            lo, hi = float(u[index - 1]), float(u[index])
        return hi

    def rays(self, labels, frame, offset):
        """As RefractedRays.rays, for labels (n, 2) of modulus u and the ray's azimuth."""
        labels = bd.asarray(labels, dtype=float)
        u = bd.linalg.norm(labels, axis=-1)
        inside = u <= self.top * (1 + 4e-16)
        away = u > 0
        radial = bd.zeros((len(u), 2))
        radial[:, 0] = 1.0
        radial[away] = labels[away] / u[away][:, None]
        u = bd.minimum(u, self.top)
        columns = self.table(u)
        t, slope, r, stretch = (columns[:, j] for j in range(4))
        # t / u and r / u, which tend to the slopes on the axis.
        near = u <= 1e-9 * self.top
        divisor = bd.where(near, 1.0, u)
        size = 1 + t * t
        sine, cosine = 2 * t / size, (1 - t * t) / size
        spread = 2 / size * bd.where(near, slope, t / divisor)
        widen = bd.where(near, stretch, r / divisor)
        bend = 2 * slope / size

        p = bd.concatenate(
            (r[:, None] * radial, bd.full((len(u), 1), self.previous.offset)), axis=-1
        )
        s = bd.concatenate(
            (sine[:, None] * radial, self.heading * cosine[:, None]), axis=-1
        )
        outer = radial[:, :, None] * radial[:, None, :]
        around = bd.eye(2) - outer
        dp, ds = bd.zeros((len(u), 3, 2)), bd.zeros((len(u), 3, 2))
        dp[:, :2] = stretch[:, None, None] * outer + widen[:, None, None] * around
        ds[:, :2] = (cosine * bend)[:, None, None] * outer
        ds[:, :2] += spread[:, None, None] * around
        ds[:, 2] = -self.heading * (sine * bend)[:, None] * radial

        p, s, dp, ds, alive = self._carry(p, s, dp, ds, frame, offset)
        return p, s, dp, ds, alive & inside


def half_angle(rays, heading):
    """(t, dt / d label) of a meridian's outgoing rays: t = tan(theta / 2)."""
    s = to_numpy(rays.transmitted)
    ds = to_numpy(rays.transmitted_derivative)[:, :, 0]
    sine, cosine = s[:, 0], heading * s[:, 2]
    t = sine / (1 + cosine)
    # d theta = cos d sin - sin d cos holds at any angle, grazing included.
    bend = cosine * ds[:, 0] - sine * heading * ds[:, 2]
    return t, bend * (1 + t * t) / 2
