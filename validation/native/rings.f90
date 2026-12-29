! Fields of unit electric dipole rings of azimuthal orders m0..m0+nm-1 (exp(i m phi)).
! out(:, d, p, s, m): (E_rho, E_phi, E_z, Z0 H_rho, Z0 H_phi, Z0 H_z) at point p
! of ring s whose dipoles point along rho, phi, z (d = 1, 2, 3).
! E = (1 + grad grad / k^2) G p and Z0 H = grad G x p / (i k0).
! Trapezoidal sums in azimuth, folded about phi = 0; digits sets their length.
! Order -m follows from m by the mirror y -> -y (revolution.py).
subroutine ring_fields(np, ns, nm, m0, rho, z, a, zs, k0, index, digits, out)
  use reference_math, only: dp, pi
  implicit none
  integer, intent(in) :: np, ns, nm, m0
  real(dp), intent(in) :: rho(np), z(np), a(ns), zs(ns), k0, index, digits
  complex(dp), intent(out) :: out(6, 3, np, ns, nm)
  complex(dp), parameter :: i1 = (0, 1)
  integer :: p, s, l, m, j, half
  real(dp) :: k, d, gap2, rate, w, c, sn, st, r2, r, u, q, dx, al, b, e
  complex(dp) :: g, ga, gb, gc, t(15)
  ! Even kernels (1:10) go with cos(m phi), odd ones (11:15) with sin(m phi).
  real(dp), allocatable :: v(:, :), cs(:), sm(:), phi(:)

  k = k0 * index
  !$omp parallel &
  !$omp& private(p, l, m, j, half, d, gap2, rate, w, c, sn, st, r2, r, u, q, dx, al, b, e) &
  !$omp& private(g, ga, gb, gc, t, v, cs, sm, phi)
  allocate(v(0:255, 30), cs(0:255), sm(0:255), phi(0:255))
  !$omp do schedule(dynamic)
  do s = 1, ns
    b = a(s)
    do p = 1, np
      e = rho(p)
      d = z(p) - zs(s)
      gap2 = (e - b)**2 + d * d
      ! The kernel's harmonics reach k min(rho, a); beyond, those of exp(ikr)/r
      ! decay by exp(-rate) each. An n-point sum integrates those below n less
      ! the order of the ring, and the fold leaves half its nodes.
      half = 16 + (m0 + nm) / 2
      if (e * b > 0) then
        rate = 2 * asinh(sqrt(gap2 / (e * b)) / 2)
        half = half + ceiling((k * min(e, b) + digits / rate) / 2)
      end if
      if (half > ubound(v, 1)) then
        deallocate(v, cs, sm, phi)
        allocate(v(0:2 * half, 30), cs(0:2 * half), sm(0:2 * half), phi(0:2 * half))
      end if
      do j = 0, half
        phi(j) = pi * j / half
        st = sin(phi(j) / 2)**2
        c = 1 - 2 * st
        sn = sin(phi(j))
        r2 = gap2 + 4 * e * b * st
        r = sqrt(r2)
        u = 1 / (k * r)
        w = 1 / (4 * pi * r * half)
        if (j == 0 .or. j == half) w = w / 2
        g = w * cmplx(cos(k * r), sin(k * r), dp)
        q = 3 * u * u - 1
        ga = g * cmplx(1 - u * u, u, dp)
        gb = g * cmplx(q, -3 * u, dp) / r2
        gc = g * cmplx(k, 1 / r, dp) / (r * k0)
        dx = e - b * c
        al = e * c - b
        t = (/ ga * c, ga, gb * dx * al, gb * al, gb * dx, gb, gb * sn * sn, &
               gc * c, gc * dx, gc * al, &
               ga * sn, gb * al * sn, gb * dx * sn, gb * sn, gc * sn /)
        v(j, 1:15) = real(t)
        v(j, 16:30) = aimag(t)
      end do
      do l = 1, nm
        m = m0 + l - 1
        cs(0:half) = cos(m * phi(0:half))
        sm(0:half) = sin(m * phi(0:half))
        do j = 1, 10
          t(j) = cmplx(sum(v(0:half, j) * cs(0:half)), &
                       sum(v(0:half, j + 15) * cs(0:half)), dp)
        end do
        do j = 11, 15
          t(j) = cmplx(sum(v(0:half, j) * sm(0:half)), &
                       sum(v(0:half, j + 15) * sm(0:half)), dp)
        end do
        out(:, 1, p, s, l) = (/ t(1) + t(3), i1 * (t(11) - b * t(12)), d * t(4), &
                                -i1 * d * t(15), d * t(8), i1 * e * t(15) /)
        out(:, 2, p, s, l) = (/ -i1 * (t(11) + e * t(13)), t(1) + e * b * t(7), &
                                -i1 * d * e * t(14), -d * t(8), -i1 * d * t(15), t(10) /)
        out(:, 3, p, s, l) = (/ d * t(5), -i1 * b * d * t(14), t(2) + d * d * t(6), &
                                -i1 * b * t(15), -t(9), (0._dp, 0._dp) /)
      end do
    end do
  end do
  !$omp end do
  deallocate(v, cs, sm, phi)
  !$omp end parallel
end subroutine
