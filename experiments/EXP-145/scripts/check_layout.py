"""CPU reference for the compact odd outer stages and both block-row layouts."""

import json

import numpy as np


def fft_axis(x, axis, inverse):
    if inverse:
        return np.fft.ifft(x, axis=axis) * x.shape[axis]
    return np.fft.fft(x, axis=axis)


def block_row(x, col, row, inverse=False):
    # Column FFT, twiddle at (frequency, column), row FFT, natural-order output.
    tiles = x.reshape(*x.shape[:-1], col, row)
    y = fft_axis(tiles, -2, inverse)
    phase = np.multiply.outer(np.arange(col), np.arange(row))
    sign = 1 if inverse else -1
    y *= np.exp(sign * 2j * np.pi / (col * row) * phase)
    return fft_axis(y, -1, inverse).swapaxes(-2, -1).reshape(x.shape)


def real_forward(x, first, col, row):
    l, r = first, col * row
    n, half = l * r, (l + 1) // 2
    data = x.reshape(l, r).T
    packed = data[::2].astype(complex)
    packed[:r // 2] += 1j * data[1::2]
    z = np.fft.fft(packed, axis=1)
    peer = z[:, (-np.arange(half)) % l].conj()
    h = np.empty((half, r), dtype=complex)
    h[:, ::2] = ((z[:, :half] + peer) / 2).T
    h[:, 1::2] = ((z[:r // 2, :half] - peer[:r // 2]) / (2j)).T
    h *= np.exp((-2j * np.pi / n) * np.multiply.outer(np.arange(half), np.arange(r)))
    y = block_row(h, col, row)
    k = np.arange(half)[:, None] + l * np.arange(r)
    out = np.empty((n + 1) // 2, dtype=complex)
    out[k[:, :r // 2 + 1]] = y[:, :r // 2 + 1]
    out[n - k[1:, r // 2 + 1:]] = y[1:, r // 2 + 1:].conj()
    return out


def real_inverse(s, first, col, row):
    l, r = col * row, first
    n, half = l * r, (l + 1) // 2
    k = np.arange(half)[:, None] + l * np.arange(r)
    y = s[np.minimum(k, n - k)].copy()
    y[:, r // 2 + 1:] = y[:, r // 2 + 1:].conj()
    h = fft_axis(y, -1, True)
    h *= np.exp((2j * np.pi / n) * np.multiply.outer(np.arange(half), np.arange(r)))
    a = h[:, ::2].T
    b = np.zeros_like(a)
    b[:r // 2] = h[:, 1::2].T
    z = np.empty(((r + 1) // 2, l), dtype=complex)
    z[:, :half] = a + 1j * b
    z[:, half:] = a[:, 1:][:, ::-1].conj() + 1j * b[:, 1:][:, ::-1].conj()
    values = block_row(z, col, row, inverse=True)
    out = np.empty((l, r))
    out[:, ::2] = values.real.T
    out[:, 1::2] = values[:r // 2].imag.T
    return out.ravel()


def error(observed, expected):
    value = float(np.max(np.abs(observed - expected)) / np.max(np.abs(expected)))
    assert value < 1e-12, value
    return value


def main():
    rng = np.random.default_rng(145)
    n = 4204629
    x = rng.standard_normal(n)
    s = rng.standard_normal((n + 1) // 2) + 1j * rng.standard_normal((n + 1) // 2)
    s[0] = s[0].real
    result = {"d2z_4204629": error(real_forward(x, 1573, 33, 81), np.fft.rfft(x)),
              "z2d_4204629": error(real_inverse(s, 1573, 33, 81), np.fft.irfft(s, n=n) * n)}
    for col, row in [(52, 63), (84, 49), (121, 32)]:
        shape = (7, col * row)
        data = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        for inverse in (False, True):
            name = f"complex_row_{col}x{row}_{'back' if inverse else 'fwd'}"
            result[name] = error(block_row(data, col, row, inverse), fft_axis(data, -1, inverse))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
