"""Numerical inputs shared by the public solvers and sparse backends."""

from numbers import Integral, Real

import numpy as np

from .errors import ConfigurationError


def finite_real(value, name):
    """Return a finite real scalar, without parsing text or discarding phase."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ConfigurationError(f"{name} must be a finite real scalar.")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ConfigurationError(f"{name} must be a finite real scalar.") from exc
    if not np.isfinite(result):
        raise ConfigurationError(f"{name} must be a finite real scalar.")
    return result


def positive_real(value, name):
    """Return a finite, strictly positive real scalar."""
    result = finite_real(value, name)
    if result <= 0:
        raise ConfigurationError(f"{name} must be finite and positive.")
    return result


def positive_integer(value, name, minimum=1):
    """Return an exact integer at least minimum; integral floats are accepted."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ConfigurationError(f"{name} must be an integer of at least {minimum}.")
    if isinstance(value, Integral):
        result = int(value)
    else:
        numeric = finite_real(value, name)
        if not numeric.is_integer():
            raise ConfigurationError(f"{name} must be an integer of at least {minimum}.")
        result = int(numeric)
    if result < minimum:
        raise ConfigurationError(f"{name} must be an integer of at least {minimum}.")
    return result


def check_guess(guess, name="guess"):
    if guess is None:
        return None
    if isinstance(guess, (bool, np.bool_)) or np.asarray(guess).dtype.kind not in "iufc" or np.ndim(guess):
        raise ConfigurationError(f"{name} must be a finite number or None.")
    try:
        value = complex(guess)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be a finite number or None.") from exc
    if not np.isfinite(value):
        raise ConfigurationError(f"{name} must be a finite number or None.")
    return value


def check_tol(tol):
    tol = finite_real(tol, "eigensolver_tolerance")
    if tol < 0:
        raise ConfigurationError("tol must be finite and nonnegative.")
    return float(tol)


def check_polarization(polarization, allowed):
    if isinstance(polarization, str):
        polarization = polarization.upper() if polarization.upper() in ("TE", "TM") else polarization.lower()
    if not isinstance(polarization, str) or polarization not in allowed:
        raise ConfigurationError(f"polarization must be one of {allowed}; received {polarization!r}.")
    return polarization


def frequency_points(frequencies):
    raw = np.asarray(frequencies)
    if raw.dtype.kind not in "iuf" or raw.ndim != 1 or not raw.size:
        raise ConfigurationError("frequencies must be a nonempty real vector in Hz.")
    values = raw.astype(float)
    if not np.isfinite(values).all() or min(values) <= 0 or np.any(np.diff(values) <= 0):
        raise ConfigurationError("Sweep frequencies must be positive and strictly increasing.")
    return values


def refinement_controls(max_refinements, adaptive_tolerance):
    if isinstance(max_refinements, bool) or not isinstance(max_refinements, Integral) or max_refinements < 0:
        raise ConfigurationError("max_refinements must be a nonnegative integer.")
    positive_real(adaptive_tolerance, "adaptive_tolerance")
