# Native Metal Voigt profile with analytic derivatives

`kernels/optimize/voigt.metal` provides

```metal
inline float voigt(float delta, float sigma, float gamma,
                   thread float& dcenter, thread float& dsigma, thread float& dgamma);
```

It returns the **area-normalized** Voigt density `V(delta; sigma, gamma)`, the same quantity as
`scipy.special.voigt_profile(delta, sigma, gamma)`, where `delta = x - center`, `sigma` is the
Gaussian standard deviation and `gamma` is the Lorentzian half-width at half-maximum. It also
returns `dcenter = dV/dcenter = -dV/ddelta`, `dsigma = dV/dsigma` and `dgamma = dV/dgamma`. The file
is a fragment. It has no `kernel` entry point and is meant to be concatenated in front of a fit
kernel. Every helper symbol is prefixed `voigt_`/`VOIGT_`.

## Problem

`optimize.curve_fit(model="voigt")` currently evaluates the model with SciPy on the CPU (see
[ADVANCED_FITTING.md](ADVANCED_FITTING.md)), because no Metal Faddeeva function existed. The GPU
has no f64, so moving the fit on-device needs an f32 `w(z)` and its derivatives. These must stay
accurate where naive identities cancel. For example, `w' = -2 z w + 2i/sqrt(pi)` loses all
digits at large |z|, and `w + z w'` (needed for `dsigma`) goes to zero like 1/z³.

## How it works

With `s = sigma*sqrt(2)` and `z = (delta + i gamma)/s`:

- `V = Re w(z) / (s sqrt(pi))`
- `dV/ddelta = Re w'(z) / (s² sqrt(pi))`
- `dV/dgamma = -Im w'(z) / (s² sqrt(pi))`
- `dV/dsigma = -Re(w + z w') / (sigma s sqrt(pi))`. This is the heat equation
  `dV/dsigma = sigma d²V/ddelta²`, because `w'' = -2(w + z w')`.

`w(z)` for Im z ≥ 0 is computed in one of two regions:

1. **|z| < 5 and Im z < 2: Weideman (1994) rational approximation**, with N = 24 and
   L = sqrt(N/sqrt 2). The f64 truncation error is ≤ 8e-11 absolute. `w'` comes from
   differentiating the rational form analytically, `w' = i v²(4L p'(Z) v² + 4 p(Z) v + 1/sqrt(pi))`
   with `v = 1/(L - iz)`, so it has no identity cancellation. The degree-23 polynomial uses a
   **compensated complex Horner** step (error-free `fma` products plus `two_sum`). With plain f32
   Horner, the polynomial alone contributed ~1.4e-7 absolute error to `w`, because Σ|a_k| ≈ 10.
2. **Everywhere else: a 20-level Laplace continued fraction (CF)**
   `w = (i/sqrt pi)/(z - T)`, `T = ½/(z - T2)`, `T2 = 1/(z - (3/2)/(z - …))`. The derivatives are
   formed from the CF directly: `w' = -2 T w` and `w + z w' = -2 T T2 w`. Neither form cancels.
   When Im z < 1, the code adds the exponentially small term `exp(-z²)`. Without it, `Re w` on the
   real axis would be exactly 0 instead of `exp(-x²)`, which is a relative error of 1 in the
   Gaussian tail. The f64 error of `w` is ≤ 2e-9 relative over the whole CF region. The error of
   `w + z w'` is ≤ 7e-8 at the worst corner (Im z = 2, Re z ≈ 0). The CF also covers Im z ≥ 2
   inside |z| < 5. There, `w + z w'` is already small, and computing it from the Weideman form cost
   5e-6 of the profile's max |dsigma| (measured at gamma/sigma ≈ 5.6).
3. **Lorentzian limit: `sigma <= 1e-4·gamma`, including sigma = 0.** This branch returns
   `L + (sigma²/2) L''` with `dsigma = sigma L''`. The neglected terms are ≤ ~1e-8 relative. Without
   the branch, tiny sigma makes `w' ~ (s/delta)²` underflow, so `dcenter`/`dgamma` became 0. At
   sigma = 1e-30 the old output was 0; it now matches the Lorentzian. This branch is written in
   `r = delta/gamma` with a `1/r` form for |r| > 1, so huge |r| cannot overflow.

Complex division uses Smith's algorithm, so |b|² never overflows for large |z|.

### Conventions where SciPy is not followed

| input | `voigt` here | SciPy |
|---|---|---|
| `sigma < 0` | uses \|sigma\|; `dsigma` sign-flipped (even in sigma, smooth through 0) | returns −V (odd, jumps at 0) |
| `gamma < 0` | uses \|gamma\|; `dgamma` sign-flipped (even; kink at 0) | analytic continuation `Re w(x − i\|y\|)`, which is not a density and grows like `exp(y²)` |
| `sigma = gamma = 0` | `+inf` at delta = 0, else 0; all derivatives 0 | same values |

A fit should constrain or reparametrize sigma, gamma ≥ 0 (for example with softplus or exp). The
kink at gamma = 0 means a gradient optimizer should not rely on crossing 0.

## Accuracy (GPU vs SciPy/f64, M4 Pro, safe math)

The f64 reference is `scipy.special.voigt_profile` for V. For the derivatives it is
`scipy.special.wofz` with the exact identities when |z| < 8, and a 40-level f64 CF beyond that,
because the identities cancel in f64 too. The reference itself was checked against **mpmath**
(30 digits, numerical differentiation) on 300 random points: its relative error is ≤ 1e-14 (V),
2e-13 (dcenter), 3e-11 (dsigma) and 1e-12 (dgamma). The inputs fed to the reference are the
f32-rounded inputs.

Each error is `max |gpu − ref| / max |ref|`, taken per (sigma, gamma) profile. Grids use 42 values
of gamma/sigma in {0} ∪ [1e-6, 1e4] and 4,401 delta values out to ±60·(sigma+gamma) and
±1e4·(sigma+gamma). The random set is 200k points with sigma ∈ [1e-3, 1e2], gamma/sigma ∈ [1e-6, 1e4]
and delta ~ N(0, 5(sigma+gamma)).

| set | V | dcenter | dsigma | dgamma |
|---|---|---|---|---|
| grid, sigma = 1 | 5.3e-7 | 8.5e-7 | 9.4e-7 | 8.4e-7 |
| grid, sigma = 1e-4 | 5.8e-7 | 8.0e-7 | 6.9e-7 | 8.9e-7 |
| grid, sigma = 3e3 | 5.4e-7 | 8.4e-7 | 6.7e-7 | 8.5e-7 |
| random 200k | 4.7e-7 | 8.2e-7 | 4.0e-7 | 6.3e-7 |
| GPU vs mpmath, 300 random points | 1.4e-7 | 4.2e-7 | 1.6e-7 | 1.0e-7 |

For scale, f32 eps is 6e-8, so these errors are about 2–15 ulp of the profile maximum.

At the region boundaries:

- **Lorentzian switch (sigma = 1e-4·gamma, tested with the neighbouring f32 values):** all four
  outputs are within 3.1e-7 relative of the reference.
- **Just outside |z| = 5:** relative error ≤ 2.3e-6 for V, dcenter and dsigma, and 1.2e-5 for
  dgamma.
- **Just inside |z| = 5 on the real axis:** the relative error is large because of the tail floor
  described below.

Throughput is ~0.5 G evaluations/s, including all four outputs and divergent branches on random
inputs: 16.7M points in ~32–36 ms of GPU time.

### Limits (measured)

- **Absolute accuracy, not relative, in the near-Gaussian tails.** Inside the Weideman region,
  `Re w` comes from cancelling O(0.1) terms. The error floor is therefore ~3–4e-8 × peak (about
  1 ulp of the peak), whatever the local value. As a result, the relative error of V is
  - ≤ 1.4e-6 where V ≥ 0.1·peak,
  - ≤ 4.7e-5 where V ≥ 1e-3·peak,
  - ~2e-2 where V ≥ 1e-6·peak,
  - meaningless (O(1–100)) where V < 1e-9·peak, for |z| < 5 near the real axis (gamma ≲ sigma).

  For |z| ≥ 5 (CF + exp term), the relative accuracy is ~2e-6 again. This is fine for ordinary
  or Poisson-weighted least squares. It is **not** suitable for fitting log(V) far into the wings
  of a Gaussian-dominated peak.
- **Range:** `delta/s` and `gamma/s` must be finite in f32. When sigma ≲ 1e-38·|delta| and
  sigma > 1e-4·gamma, intermediates over/underflow. In practice this only happens for pure
  Gaussians (gamma ≈ 0) evaluated absurdly far out, where V underflows to 0 anyway.
- **The derivative errors in the table are relative to the profile's largest derivative.**
  `dsigma` for Lorentz-dominated profiles (gamma ≫ sigma) is tiny, O(sigma/gamma³). Its relative
  error there is larger than its error relative to its maximum.
- Requires **safe math**. `two_sum` and the compensated Horner step are algebraically zero under
  fast-math reassociation, so with fast math the accuracy would silently fall back to plain Horner
  (~1.4e-7 more absolute error in w).

## Refuted or rejected alternatives

- **The Laplace CF everywhere / below |z| = 5.** At |z| ≥ 4 near the real axis, even 24 levels
  leave a 2.6e-4 relative error in Re w, and at |z| ≥ 3 the error is O(1). The CF does converge for
  Im z ≥ 2, which is why that region uses it.
- **`w' = -2zw + 2i/sqrt(pi)` and `w + z w'` from w.** These cancel catastrophically for large
  |z|; the f64 reference showed 100% error in `dsigma` at gamma/sigma = 1e4. The code uses the
  CF-native forms instead.
- **Weideman N = 16 / 20.** The f64 truncation errors are 1.2e-7 and 3.3e-9 absolute. N = 16 is at
  the f32 noise level, so N = 24 (8e-11) was chosen for headroom at a negligible cost.

## Reproduce

The standalone Swift harness compiles the embedded helper with safe math. The Python
check compares values and derivatives with SciPy and mpmath. Omit `--throughput`
to skip the large timing allocation. For end-to-end fitting see [advanced fitting](ADVANCED_FITTING.md).

```bash
uv run --no-project --with numpy --with scipy --with mpmath benchmarks/validation/check_voigt_profile.py --throughput
```
