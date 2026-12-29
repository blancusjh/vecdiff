"""Faces that end at an edge, and stops, on the lattice of wave transport.

A face of radius a sends out only the light that leaves it: the currents of
its surface trace end at the edge, and the edge diffracts as they do
(Kirchhoff's assumption). The material's rim itself scatters nothing.
"""

from vecdiff._backend import bd, ifft2, jv
from vecdiff._printing import number
from vecdiff.fourier.cartesian import frequency_grid
from vecdiff.surfaces.surface import GraphSurface

# The width, in wavelengths, of the ring over which a face is continued.
_TAIL = 10.0


def disc_weights(plane, radius):
    """Quadrature weights (v, u) of the disc of ``radius`` about the frame's origin.

    They are the disc, low-passed to the lattice's own band: summed over the
    lattice they integrate over the disc exactly every periodic function that
    band holds, where a mask of ones and zeros would err by its staircase.
    They ripple about 1 inside and 0 outside. None where the disc holds the
    whole lattice, which is then not cut.
    """
    farthest = bd.hypot(bd.max(bd.abs(plane.u)), bd.max(bd.abs(plane.v)))
    if radius >= float(farthest):
        return None
    du, dv = plane.spacing
    half = min(len(plane.u) * float(du), len(plane.v) * float(dv)) / 2
    if radius > half:
        raise ValueError(
            f"an edge of radius {radius:g} meets its own image in a periodic cell "
            f"of half-width {half:g}: widen the lattice"
        )
    fx, fy = frequency_grid(plane.coordinates)
    ku, kv = 2 * bd.pi * fx, 2 * bd.pi * fy
    k = bd.hypot(ku, kv)
    safe = bd.where(k > 0, k, 1.0)
    transform = bd.where(
        k > 0, 2 * bd.pi * radius * jv(1, safe * radius) / safe, bd.pi * radius**2
    )
    ny, nx = plane.shape
    # The lattice's reference sample need not be the centre of the disc.
    transform = transform * bd.exp(1j * (ku * plane.u[nx // 2] + kv * plane.v[ny // 2]))
    cell = float(plane.weights.flat[0])
    values = bd.fft.fftshift(ifft2(bd.fft.ifftshift(transform), axes=(0, 1)))
    return values.real / cell


class ContinuedFace(GraphSurface):
    """A face as it is up to its edge, and level a little way beyond it.

    Wave transport needs a height on its whole lattice. No light leaves the
    continuation, so its shape matters only through its smoothness: the
    height is that of the face at the radius a + t tanh((r - a) / t).
    """

    def __init__(self, base, edge, wavelength):
        self.base, self.edge, self.frame = base, float(edge), base.frame
        self.tail = self._tail_within(_TAIL * wavelength)

    def _parameters(self):
        return [("base", repr(self.base)), ("edge", number(self.edge))]

    def _tail_within(self, tail):
        """The widest tail, up to ``tail``, on which the face stays defined and
        no steeper than about twice its slope at the edge."""
        angle = 2 * bd.pi * bd.arange(32) / 32
        ring = bd.stack((bd.cos(angle), bd.sin(angle)), axis=-1)

        def slope(radius):
            xy = radius * ring
            if not bool(bd.all(self.base.domain(xy))):
                return bd.inf
            return float(bd.max(bd.linalg.norm(self.base.gradient(xy), axis=-1)))

        at_edge = slope(self.edge)
        if not at_edge < bd.inf:
            raise ValueError(f"the face is not defined up to its edge, {self.edge:g}")
        for _ in range(30):
            if slope(self.edge + tail) <= 2 * at_edge + 0.1:
                return tail
            tail /= 2
        return tail

    def _reached(self, xy):
        """The point of the face each point takes its height from, the ratio of
        their radii and the rate of the radius taken."""
        xy = bd.asarray(xy, dtype=float)
        r = bd.linalg.norm(xy, axis=-1)
        beyond = bd.maximum(r - self.edge, 0) / self.tail
        taken = self.edge + self.tail * bd.tanh(beyond)
        ratio = bd.where(beyond > 0, taken / bd.maximum(r, 1e-300), 1.0)
        return xy * ratio[..., None], ratio, 1 - bd.tanh(beyond) ** 2, r

    def height(self, xy):
        return self.base.height(self._reached(xy)[0])

    def gradient(self, xy):
        at, ratio, rate, r = self._reached(xy)
        slope = self.base.gradient(at)
        outward = bd.asarray(xy, dtype=float) / bd.maximum(r, 1e-300)[..., None]
        radial = bd.sum(slope * outward, axis=-1)[..., None] * outward
        return rate[..., None] * radial + ratio[..., None] * (slope - radial)
