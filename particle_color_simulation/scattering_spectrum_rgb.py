"""
scattering_spectrum_rgb
========================

This module provides utilities for decomposing a one–dimensional scattering
spectrum into Gaussian peaks and converting those peaks into perceived
colour values in the sRGB colour space.  It was written to address a
reviewer's request for a simulated colour/brightness trend from finite–
difference time–domain (FDTD) simulations.  The underlying idea is to
approximate each scattering feature by a Gaussian function and then map
that function to a perceived colour using a simple wavelength–to–RGB
mapping.  While a full treatment of colour science would involve
convolution with the CIE 1931 colour–matching functions and a proper
illuminant spectrum, the approach implemented here is sufficient for
illustrating trends and assigning intuitive colours to peaks.

Key features of the module include:

* **Peak detection and fitting.**  Uses `scipy.signal.find_peaks` to
  locate prominent features and `scipy.optimize.curve_fit` to fit
  Gaussian functions.  Fitted parameters include amplitude, central
  wavelength and full width at half maximum (FWHM).
* **Wavelength–to–RGB conversion.**  Implements an approximate mapping
  from wavelength to RGB values based on the empirical formulas by
  Dan Bruton (see e.g. "Colour Science for the Masses") which model
  the human visual response.  This mapping is applied across the
  visible range to integrate the colour contribution of a Gaussian
  peak.
* **Brightness estimation.**  Brightness is reported both as the
  integrated area under each Gaussian and as the relative luminance of
  the resulting RGB colour (computed with the Rec. 709 coefficients
  0.2126, 0.7152, 0.0722).

Example usage:

>>> import numpy as np
>>> from scattering_spectrum_rgb import fit_gaussian_peaks, gaussian_to_rgb
>>> # Generate synthetic scattering data with two peaks
>>> wl = np.linspace(380, 780, 801)
>>> intensities = (np.exp(-0.5*((wl-450)/20)**2) +
...               0.5*np.exp(-0.5*((wl-600)/30)**2))
>>> peaks, params = fit_gaussian_peaks(wl, intensities, n_peaks=2)
>>> for p in params:
...     colour, brightness = gaussian_to_rgb(p.amplitude, p.center, p.sigma)
...     print(p.center, colour, brightness)

The functions in this module are designed to be flexible: you can
specify how many peaks to fit, tweak the sensitivity of the peak
finder and feed in your own spectra.  See the documentation of
individual functions for details.

Note: This script depends on `numpy` and `scipy`.  Make sure those
libraries are available in your environment.  The wavelength–to–RGB
conversion implemented here uses an approximate formula; for
publication–quality colour rendering you should consult the CIE
standard observer functions and transform via XYZ to sRGB.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional

try:
    from scipy.optimize import curve_fit
    from scipy.signal import find_peaks
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "scipy is required for peak detection and fitting; install scipy before use"
    ) from e


@dataclass
class GaussianPeak:
    """Data class describing a fitted Gaussian peak.

    Attributes
    ----------
    amplitude : float
        The peak amplitude.
    center : float
        The central wavelength (in nanometres).
    sigma : float
        The standard deviation of the Gaussian (in nanometres).
    fwhm : float
        The full width at half maximum, derived from ``sigma``.
    start_idx : int
        Index in the original wavelength array where the peak was detected.
    end_idx : int
        Index in the original wavelength array where the peak was detected.
    """

    amplitude: float
    center: float
    sigma: float
    fwhm: float
    start_idx: int
    end_idx: int

    def to_dict(self) -> dict:
        """Return a dictionary representation suitable for JSON or tabular output."""
        return asdict(self)


def gaussian(x: np.ndarray, amplitude: float, center: float, sigma: float) -> np.ndarray:
    """Return a Gaussian function evaluated at ``x``.

    Parameters
    ----------
    x : ndarray
        Independent variable (wavelengths).
    amplitude : float
        Amplitude of the Gaussian.
    center : float
        Center of the Gaussian.
    sigma : float
        Standard deviation of the Gaussian.

    Returns
    -------
    ndarray
        Gaussian evaluated at ``x``.
    """
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def fit_gaussian_peak(
    x: np.ndarray, y: np.ndarray, peak_idx: int, window: int = 20
) -> GaussianPeak:
    """Fit a single Gaussian to a region around a detected peak.

    This helper is called by :func:`fit_gaussian_peaks` and fits a
    Gaussian to the data in a window centred on the detected peak
    index.  The width of the window can be adjusted; too small a
    window will miss the tails of broad peaks, while too wide a
    window risks including neighbouring features.

    Parameters
    ----------
    x : ndarray
        Wavelength array.
    y : ndarray
        Intensity array.
    peak_idx : int
        Index of the detected peak in ``y``.
    window : int, optional
        Half-width of the fitting window (default 20).  The
        fitting range is ``peak_idx - window`` to ``peak_idx + window``.

    Returns
    -------
    GaussianPeak
        Fitted Gaussian parameters.
    """
    n = len(x)
    i0 = max(0, peak_idx - window)
    i1 = min(n, peak_idx + window + 1)
    xs = x[i0:i1]
    ys = y[i0:i1]
    # Initial guesses: amplitude from max intensity, center at max location,
    # sigma estimated from width at half max if possible; use a rough guess
    amp0 = ys.max()
    cen0 = x[peak_idx]
    # Roughly estimate sigma by dividing window by 3 (arbitrary but robust)
    sig0 = (x[i1 - 1] - x[i0]) / 6.0 if i1 > i0 else 10.0
    try:
        popt, _pcov = curve_fit(gaussian, xs, ys, p0=[amp0, cen0, sig0])
    except Exception:
        # If the fit fails, fall back to estimates
        popt = [amp0, cen0, sig0]
    amplitude, center, sigma = popt
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * abs(sigma)
    return GaussianPeak(amplitude=amplitude, center=center, sigma=abs(sigma), fwhm=fwhm,
                        start_idx=i0, end_idx=i1 - 1)


def fit_gaussian_peaks(
    wavelengths: np.ndarray,
    intensities: np.ndarray,
    n_peaks: Optional[int] = None,
    prominence: Optional[float] = None,
    width: Optional[int] = None,
    distance: Optional[int] = None,
    window: int = 20,
) -> Tuple[np.ndarray, List[GaussianPeak]]:
    """Detect and fit Gaussian peaks in a scattering spectrum.

    This function first locates peaks using :func:`scipy.signal.find_peaks`
    with optional constraints on prominence, width and peak separation.  It
    then fits each detected peak with a Gaussian using
    :func:`fit_gaussian_peak`.  If ``n_peaks`` is provided the peaks are
    sorted by descending prominence and only the largest ``n_peaks`` are
    retained.

    Parameters
    ----------
    wavelengths : ndarray
        Array of wavelengths in nanometres.
    intensities : ndarray
        Corresponding array of intensity values.
    n_peaks : int, optional
        Number of peaks to fit.  If ``None`` all detected peaks are
        fitted.
    prominence : float, optional
        Minimum prominence of peaks.  Prominence helps filter out
        noise.  See the documentation of
        :func:`scipy.signal.find_peaks` for details.
    width : float or int or sequence, optional
        Required width of peaks in samples.  Passed directly to
        :func:`scipy.signal.find_peaks`.
    distance : int, optional
        Minimum horizontal distance (in samples) between neighbouring
        peaks.  Larger values enforce well separated peaks.
    window : int, optional
        Half-width of the fitting window around each peak (default 20).

    Returns
    -------
    peaks : ndarray
        Indices of the detected peaks in the input arrays.
    fitted_params : list of GaussianPeak
        List of fitted Gaussian parameters.
    """
    # Ensure numpy arrays
    x = np.asarray(wavelengths)
    y = np.asarray(intensities)
    # Peak detection
    peak_indices, _properties = find_peaks(y, prominence=prominence, width=width, distance=distance)
    # If a maximum number of peaks is requested, sort by prominence and truncate
    if n_peaks is not None and len(peak_indices) > n_peaks:
        prominences = _properties.get('prominences', y[peak_indices])
        idx_sorted = np.argsort(prominences)[::-1]  # descending
        peak_indices = peak_indices[idx_sorted[:n_peaks]]
    # Fit peaks
    peaks = []
    params: List[GaussianPeak] = []
    for pidx in peak_indices:
        gp = fit_gaussian_peak(x, y, pidx, window=window)
        peaks.append(pidx)
        params.append(gp)
    return np.array(peaks, dtype=int), params


def wavelength_to_rgb(wavelength: float) -> Tuple[float, float, float]:
    """Convert a wavelength in nm to an approximate RGB colour.

    This helper implements the empirical mapping popularised by Dan
    Bruton ("Javascript: Wavelength to Colour"), which approximates
    human perception of individual wavelengths.  It covers the
    visible range from about 380 nm to 780 nm.  Values outside this
    range return black.

    The returned values are in the range [0, 1] prior to any gamma
    correction.  You may apply gamma correction or convert to 8‑bit
    integers as needed.

    Parameters
    ----------
    wavelength : float
        Wavelength in nanometres.

    Returns
    -------
    r, g, b : tuple of float
        RGB components in the range [0, 1].
    """
    gamma = 0.8
    if wavelength < 380 or wavelength > 780:
        return 0.0, 0.0, 0.0
    if wavelength < 440:
        attenuation = 0.3 + 0.7 * (wavelength - 380) / (440 - 380)
        r = (-(wavelength - 440) / (440 - 380)) * attenuation
        g = 0.0
        b = 1.0 * attenuation
    elif wavelength < 490:
        r = 0.0
        g = (wavelength - 440) / (490 - 440)
        b = 1.0
    elif wavelength < 510:
        r = 0.0
        g = 1.0
        b = -(wavelength - 510) / (510 - 490)
    elif wavelength < 580:
        r = (wavelength - 510) / (580 - 510)
        g = 1.0
        b = 0.0
    elif wavelength < 645:
        r = 1.0
        g = -(wavelength - 645) / (645 - 580)
        b = 0.0
    else:
        r = 1.0
        g = 0.0
        b = 0.0
    # Apply gamma correction
    r = r ** gamma if r > 0 else 0.0
    g = g ** gamma if g > 0 else 0.0
    b = b ** gamma if b > 0 else 0.0
    return r, g, b


def gaussian_to_rgb(
    amplitude: float,
    center: float,
    sigma: float,
    wavelength_range: Tuple[int, int] = (380, 780),
    step: float = 1.0,
) -> Tuple[Tuple[int, int, int], float]:
    """Compute the RGB colour and brightness for a Gaussian peak.

    The Gaussian is sampled across the specified wavelength range and the
    contributions of each wavelength to red, green and blue channels
    are accumulated using :func:`wavelength_to_rgb`.  The resulting
    colour is normalised so that the maximum channel equals 255.  A
    brightness metric is returned alongside, defined as the relative
    luminance (Y) of the colour multiplied by the integrated intensity
    of the Gaussian.  The relative luminance is computed with the
    Rec. 709 coefficients: ``Y = 0.2126*R + 0.7152*G + 0.0722*B``.

    Parameters
    ----------
    amplitude : float
        Gaussian amplitude.
    center : float
        Central wavelength (nm).
    sigma : float
        Standard deviation (nm).
    wavelength_range : tuple of int, optional
        (min, max) wavelength bounds for the integration (default
        (380, 780)).
    step : float, optional
        Wavelength sampling step (nm).

    Returns
    -------
    colour : tuple of int
        sRGB colour as (R, G, B) in the range [0, 255].
    brightness : float
        Brightness metric proportional to the Gaussian area and the
        perceived luminance.
    """
    wl_min, wl_max = wavelength_range
    wavelengths = np.arange(wl_min, wl_max + step, step)
    intensities = gaussian(wavelengths, amplitude, center, sigma)
    # Accumulate RGB contributions
    total_r = 0.0
    total_g = 0.0
    total_b = 0.0
    for wl, inten in zip(wavelengths, intensities):
        r, g, b = wavelength_to_rgb(wl)
        total_r += r * inten
        total_g += g * inten
        total_b += b * inten
    total = total_r + total_g + total_b
    # If the peak has negligible area (e.g. fit failure), return black
    if total <= 0.0:
        return (0, 0, 0), 0.0
    # Normalise RGB vector so that the maximum channel equals 255
    max_channel = max(total_r, total_g, total_b)
    if max_channel == 0:
        rgb_norm = (0.0, 0.0, 0.0)
    else:
        rgb_norm = (total_r / max_channel, total_g / max_channel, total_b / max_channel)
    rgb_255 = tuple(int(max(0, min(1.0, c)) * 255) for c in rgb_norm)
    # Compute relative luminance
    rel_lum = 0.2126 * rgb_norm[0] + 0.7152 * rgb_norm[1] + 0.0722 * rgb_norm[2]
    # Brightness metric: area under Gaussian times relative luminance
    area = float(amplitude * sigma * np.sqrt(2 * np.pi))
    brightness = area * rel_lum
    return rgb_255, brightness


def spectrum_to_peaks_and_colours(
    wavelengths: np.ndarray,
    intensities: np.ndarray,
    n_peaks: Optional[int] = None,
    **kwargs,
) -> List[dict]:
    """Convenience wrapper to detect peaks and convert them to colours.

    This function calls :func:`fit_gaussian_peaks` and then
    :func:`gaussian_to_rgb` for each fitted peak.  It returns a list of
    dictionaries containing the peak parameters, the sRGB colour and
    the brightness metric.  Any additional keyword arguments are
    forwarded to :func:`fit_gaussian_peaks`.

    Parameters
    ----------
    wavelengths : ndarray
        Wavelength array in nanometres.
    intensities : ndarray
        Intensity array.
    n_peaks : int, optional
        Maximum number of peaks to detect.
    **kwargs
        Additional parameters for peak finding such as ``prominence``,
        ``width``, ``distance`` and ``window``.

    Returns
    -------
    list of dict
        List of results for each peak.  Each dictionary has keys
        ``peak_index``, ``amplitude``, ``center``, ``sigma``, ``fwhm``,
        ``colour`` and ``brightness``.
    """
    peaks, params = fit_gaussian_peaks(wavelengths, intensities, n_peaks=n_peaks, **kwargs)
    results = []
    for idx, gp in zip(peaks, params):
        colour, brightness = gaussian_to_rgb(gp.amplitude, gp.center, gp.sigma)
        result = gp.to_dict()
        result.update({
            'peak_index': int(idx),
            'colour': colour,
            'brightness': brightness,
        })
        results.append(result)
    return results


def demo(size_values: List[float]) -> None:
    """Demonstrate the colour/brightness trend for synthetic scattering spectra.

    This helper generates synthetic spectra for a list of ``size_values``.
    Each spectrum is composed of three Gaussian peaks whose positions
    shift slightly with size to mimic Mie scattering resonances.  The
    heights of the peaks are scaled by the square of the size to
    emulate increased scattering cross–section with particle size.  The
    resulting colours and brightnesses are printed and can be plotted
    externally.

    Parameters
    ----------
    size_values : list of float
        List of particle sizes (arbitrary units).
    """
    import matplotlib.pyplot as plt
    colours: List[Tuple[int, int, int]] = []
    brightnesses: List[float] = []
    for size in size_values:
        wl = np.linspace(380, 780, 801)
        # Synthetic peaks: central wavelengths shift with size
        centres = [450 + 0.2*size, 550 + 0.1*size, 650 - 0.15*size]
        sigmas = [15 + 0.05*size, 20 + 0.05*size, 25 + 0.05*size]
        amps = [1.0, 0.6, 0.4]
        spectrum = np.zeros_like(wl)
        for a, c, s in zip(amps, centres, sigmas):
            spectrum += a * gaussian(wl, 1.0, c, s)
        # Scale by size squared to simulate brightness increase
        spectrum *= (size ** 2)
        results = spectrum_to_peaks_and_colours(wl, spectrum, n_peaks=3, prominence=0.1)
        # Aggregate brightness by summing
        total_brightness = sum(res['brightness'] for res in results)
        # Compute average colour by weighted averaging of each peak's colour
        if total_brightness > 0:
            r_sum = sum(res['colour'][0] * res['brightness'] for res in results)
            g_sum = sum(res['colour'][1] * res['brightness'] for res in results)
            b_sum = sum(res['colour'][2] * res['brightness'] for res in results)
            r_avg = int(r_sum / total_brightness)
            g_avg = int(g_sum / total_brightness)
            b_avg = int(b_sum / total_brightness)
        else:
            r_avg = g_avg = b_avg = 0
        colours.append((r_avg, g_avg, b_avg))
        brightnesses.append(total_brightness)
        print(f"Size {size}: colour {(r_avg, g_avg, b_avg)}, brightness {total_brightness:.2f}")
    # Plot brightness vs size using the computed colours
    fig, ax = plt.subplots()
    for s, b, col in zip(size_values, brightnesses, colours):
        ax.scatter([s], [b], color=np.array(col)/255.0, s=80)
    ax.set_xlabel('Particle size (arbitrary units)')
    ax.set_ylabel('Simulated brightness (arbitrary units)')
    ax.set_title('Colour and brightness trend for synthetic spectra')
    plt.show()


if __name__ == '__main__':  # pragma: no cover
    # If run as a script, perform a demo with example sizes
    demo([10, 20, 30, 40, 50])