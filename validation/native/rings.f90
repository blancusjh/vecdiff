! Fields of unit electric dipole rings of azimuthal order one (exp(i phi)).
! out(:, d, p, s): (E_rho, E_phi, E_z, Z0 H_rho, Z0 H_phi, Z0 H_z) at point p
! of ring s whose dipoles point along rho, phi, z (d = 1, 2, 3).
! E = (1 + grad grad / k^2) G p and Z0 H = grad G x p / (i k0).
! Trapezoidal sums in azimuth, folded about phi = 0; digits sets their length.
subroutine ring_fields(np, ns, rho, z, a, zs, k0, index, digits, out)
  use reference_math, only: dp, pi
  implicit none
  integer, intent(in) :: np, ns
  real(dp), intent(in) :: rho(np), z(np), a(ns), zs(ns), k0, index, digits
  complex(dp), intent(out) :: out(6, 3, np, ns)
  complex(dp), parameter :: i1 = (0, 1)
  integer :: p, s, m, half
  real(dp) :: k, d, gap2, rate, w, c, s2, st, r2, r, u, q, dx, al, b, e
  complex(dp) :: g, ga, gb, gc, t(15)

  k = k0 * index
  !$omp parallel do schedule(dynamic) &
  !$omp& private(p, m, half, d, gap2, rate, w, c, s2, st, r2, r, u, q, dx, al, b, e) &
  !$omp& private(g, ga, gb, gc, t)
  do s = 1, ns
    b = a(s)
    do p = 1, np
      e = rho(p)
      d = z(p) - zs(s)
      gap2 = (e - b)**2 + d * d
      ! The kernel's harmonics reach k min(rho, a); beyond, those of exp(ikr)/r
      ! decay by exp(-rate) each. An n-point sum integrates those below n, and
      ! the fold leaves half its nodes.
      half = 16
      if (e * b > 0) then
        rate = 2 * asinh(sqrt(gap2 / (e * b)) / 2)
        half = half + ceiling((k * min(e, b) + digits / rate) / 2)
      end if
      t = 0
      do m = 0, half
        st = sin(pi * m / (2 * half))**2
        c = 1 - 2 * st
        s2 = 4 * st * (1 - st)
        r2 = gap2 + 4 * e * b * st
        r = sqrt(r2)
        u = 1 / (k * r)
        w = 1 / (4 * pi * r * half)
        if (m == 0 .or. m == half) w = w / 2
        g = w * cmplx(cos(k * r), sin(k * r), dp)
        q = 3 * u * u - 1
        ga = g * cmplx(1 - u * u, u, dp)
        gb = g * cmplx(q, -3 * u, dp) / r2
        gc = g * cmplx(k, 1 / r, dp) / (r * k0)
        dx = e - b * c
        al = e * c - b
        t(1:3) = t(1:3) + ga * (/ c * c, s2, c /)
        t(4:11) = t(4:11) + gb * (/ dx * al * c, dx * s2, dx * c, al * s2, &
                                    s2 * c, s2, al * c, c /)
        t(12:15) = t(12:15) + gc * (/ s2, c * c, dx * c, al * c /)
      end do
      out(:, 1, p, s) = (/ t(1) + t(4), i1 * (t(2) - b * t(7)), d * t(10), &
                           -i1 * d * t(12), d * t(13), i1 * e * t(12) /)
      out(:, 2, p, s) = (/ -i1 * (t(2) + e * t(5)), t(1) + e * b * t(8), &
                           -i1 * d * e * t(9), -d * t(13), -i1 * d * t(12), t(15) /)
      out(:, 3, p, s) = (/ d * t(6), -i1 * b * d * t(9), t(3) + d * d * t(11), &
                           -i1 * b * t(12), -t(14), (0._dp, 0._dp) /)
    end do
  end do
end subroutine
