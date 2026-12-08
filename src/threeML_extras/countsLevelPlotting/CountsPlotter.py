"""
counts_plotter.py

Core class for counts-level spectrum data.
3ML-independent. Fill methods added in a second step.
"""

from __future__ import annotations
import numpy as np

# ── optional 3ML ──────────────────────────────────────────────────────────────
try:
    import astromodels  # noqa: F401
    import threeML      # noqa: F401
    HAS_3ML = True
except ImportError:
    HAS_3ML = False


# ── unit conversion ───────────────────────────────────────────────────────────

ENERGY_UNITS = {"eV": 1.0, "keV": 1e3, "MeV": 1e6, "GeV": 1e9}


# ── helpers ───────────────────────────────────────────────────────────────────

def _require(value, name: str):
    if value is None:
        raise AttributeError(
            f"'{name}' has not been set. Call the appropriate fill method first."
        )
    return value

def _check_length(arr: np.ndarray, expected: int, name: str):
    if len(arr) != expected:
        raise ValueError(
            f"'{name}' has length {len(arr)}, expected {expected}."
        )


# ── component container ───────────────────────────────────────────────────────

class _RateComponent:
    """
    Internal container for one spectral component.

    Primary quantity is rebinned_counts [#].
    All other representations (rate, spectral_rate) are derived on readout.
    Uncertainty bounds are stored as absolute count bounds (lo, hi).

    Attributes
    ----------
    counts             : original un-rebinned counts, or None
    rebinned_counts    : rebinned counts [#]  — PRIMARY
    rebinned_counts_lo : lower bound on rebinned counts [#]
    rebinned_counts_hi : upper bound on rebinned counts [#]
    input_type         : what was originally provided —
                         "counts" | "rate" | "spectral_rate"
    """
    def __init__(self):
        self.counts:             np.ndarray | None = None
        self.rebinned_counts:    np.ndarray | None = None
        self.rebinned_counts_lo: np.ndarray | None = None
        self.rebinned_counts_hi: np.ndarray | None = None
        self.input_type:         str = "counts"
        self.area_ratio:         float = 1.0
        self.exposure:           float | None = None  # None → falls back to CountsPlotter._exposure

    def is_filled(self) -> bool:
        return (
            self.rebinned_counts    is not None and
            self.rebinned_counts_lo is not None and
            self.rebinned_counts_hi is not None
        )

    def _eff_exposure(self, fallback: float) -> float:
        return self.exposure if self.exposure is not None else fallback

    def uncertainty_lo(self) -> np.ndarray:
        """Positive delta downward [raw counts]."""
        _require(self.rebinned_counts,    "rebinned_counts")
        _require(self.rebinned_counts_lo, "rebinned_counts_lo")
        return self.rebinned_counts - self.rebinned_counts_lo

    def uncertainty_hi(self) -> np.ndarray:
        """Positive delta upward [raw counts]."""
        _require(self.rebinned_counts,    "rebinned_counts")
        _require(self.rebinned_counts_hi, "rebinned_counts_hi")
        return self.rebinned_counts_hi - self.rebinned_counts

    def uncertainty(self) -> tuple[np.ndarray, np.ndarray]:
        return self.uncertainty_lo(), self.uncertainty_hi()


# ── residuals container ───────────────────────────────────────────────────────

class _Residuals:
    """
    Internal container for residuals.
    Stored in counts space; scale on readout as needed.

    Attributes
    ----------
    value          : ON - OFF - model  [counts]
    sigma          : signed significance  (dimensionless)
    uncertainty_lo : combined lower uncertainty [counts] (positive delta)
    uncertainty_hi : combined upper uncertainty [counts] (positive delta)
    """

    def __init__(self):
        self.value:          np.ndarray | None = None
        self.sigma:          np.ndarray | None = None
        self.uncertainty_lo: np.ndarray | None = None
        self.uncertainty_hi: np.ndarray | None = None

    def is_filled(self) -> bool:
        return self.sigma is not None


# ── main class ────────────────────────────────────────────────────────────────

class CountsPlotter:
    """
    Holds all arrays needed to produce a counts-level spectrum plot
    for a single detector.

    Primary internal quantity is rebinned counts [#].
    Rate and spectral rate are derived on readout.

    Usage
    -----
        spec = CountsPlotter("Chandra", exposure=1e4, has_background=True)
        spec.set_energy_from_edges(edges_eV, rebinner=r)
        spec.set_observed_from_counts(counts, rebinner=r)
        spec.set_uncertainty_poisson("observed")
        spec.set_background_from_counts(bkg_counts, rebinner=r)
        spec.set_uncertainty_poisson("background")
        spec.set_model_from_counts(model_counts)
        spec.set_uncertainty_gaussian("model")
        spec.compute_bkg_plus_model()
        spec.compute_residuals()
    """

    _COMPONENTS = ("observed", "background", "model", "bkg_model")

    def __init__(
        self,
        detector: str,
        exposure: float,
        has_background: bool = True,
    ):
        self._detector       = str(detector)
        self._exposure       = float(exposure)
        self._has_background = bool(has_background)

        # ── energy ──
        self._edges:          np.ndarray | None = None
        self._rebinned_edges: np.ndarray | None = None
        self._log_bins:       bool               = True

        # ── components ──
        self._observed:   _RateComponent = _RateComponent()
        self._background: _RateComponent = _RateComponent()
        self._model:      _RateComponent = _RateComponent()
        self._bkg_model:  _RateComponent = _RateComponent()

        # ── residuals ──
        self._residuals: _Residuals = _Residuals()

    # ═════════════════════════════════════════════════════════════════════════
    # Meta
    # ═════════════════════════════════════════════════════════════════════════

    @property
    def detector(self) -> str:
        return self._detector

    @property
    def exposure(self) -> float:
        return self._exposure

    @property
    def has_background(self) -> bool:
        return self._has_background

    # ═════════════════════════════════════════════════════════════════════════
    # Energy
    # ═════════════════════════════════════════════════════════════════════════

    @property
    def edges(self) -> np.ndarray:
        """Original bin edges [eV], length N+1."""
        return _require(self._edges, "edges")

    @property
    def rebinned_edges(self) -> np.ndarray:
        """Rebinned bin edges [eV], length M+1."""
        return _require(self._rebinned_edges, "rebinned_edges")

    @property
    def lo(self) -> np.ndarray:
        return self.edges[:-1]

    @property
    def hi(self) -> np.ndarray:
        return self.edges[1:]

    @property
    def rebinned_lo(self) -> np.ndarray:
        return self.rebinned_edges[:-1]

    @property
    def rebinned_hi(self) -> np.ndarray:
        return self.rebinned_edges[1:]

    @property
    def widths(self) -> np.ndarray:
        """Original bin widths [eV]."""
        return self.hi - self.lo

    @property
    def rebinned_widths(self) -> np.ndarray:
        """Rebinned bin widths [eV]."""
        return self.rebinned_hi - self.rebinned_lo

    @property
    def centers(self) -> np.ndarray:
        """Original bin centers [eV]."""
        if self._log_bins:
            return np.sqrt(self.lo * self.hi)
        return 0.5 * (self.lo + self.hi)

    @property
    def rebinned_centers(self) -> np.ndarray:
        """Rebinned bin centers [eV]."""
        if self._log_bins:
            return np.sqrt(self.rebinned_lo * self.rebinned_hi)
        return 0.5 * (self.rebinned_lo + self.rebinned_hi)

    @property
    def n_bins(self) -> int:
        return len(self.edges) - 1

    @property
    def n_rebinned_bins(self) -> int:
        return len(self.rebinned_edges) - 1

    def get_edges(self, rebinned: bool = True) -> np.ndarray:
        return self.rebinned_edges if rebinned else self.edges

    def get_lo(self, rebinned: bool = True) -> np.ndarray:
        return self.rebinned_lo if rebinned else self.lo

    def get_hi(self, rebinned: bool = True) -> np.ndarray:
        return self.rebinned_hi if rebinned else self.hi

    def get_centers(self, rebinned: bool = True) -> np.ndarray:
        return self.rebinned_centers if rebinned else self.centers

    def get_widths(self, rebinned: bool = True, unit: str = "eV") -> np.ndarray:
        """Bin widths in requested energy unit."""
        self._check_unit(unit)
        w = self.rebinned_widths if rebinned else self.widths
        return w / ENERGY_UNITS[unit]

    # ═════════════════════════════════════════════════════════════════════════
    # Component properties — counts
    # ═════════════════════════════════════════════════════════════════════════

    @property
    def observed_counts(self) -> np.ndarray:
        """Original un-rebinned observed counts."""
        return _require(self._observed.counts, "observed.counts")

    @property
    def observed_rebinned_counts(self) -> np.ndarray:
        return _require(self._observed.rebinned_counts, "observed.rebinned_counts")

    @property
    def background_rebinned_counts(self) -> np.ndarray:
        return _require(self._background.rebinned_counts, "background.rebinned_counts")

    @property
    def model_rebinned_counts(self) -> np.ndarray:
        return _require(self._model.rebinned_counts, "model.rebinned_counts")

    @property
    def bkg_model_rebinned_counts(self) -> np.ndarray:
        return _require(self._bkg_model.rebinned_counts, "bkg_model.rebinned_counts")

    # ═════════════════════════════════════════════════════════════════════════
    # Component properties — rate [# / s]  (derived)
    # ═════════════════════════════════════════════════════════════════════════


    # ── private helpers ───────────────────────────────────────────────────────

    def _comp_rate(self, comp: _RateComponent) -> np.ndarray:
        exp = comp._eff_exposure(self._exposure)
        return _require(comp.rebinned_counts, "rebinned_counts") * comp.area_ratio / exp

    def _comp_rate_lo(self, comp: _RateComponent) -> np.ndarray:
        exp = comp._eff_exposure(self._exposure)
        return _require(comp.rebinned_counts_lo, "rebinned_counts_lo") * comp.area_ratio / exp

    def _comp_rate_hi(self, comp: _RateComponent) -> np.ndarray:
        exp = comp._eff_exposure(self._exposure)
        return _require(comp.rebinned_counts_hi, "rebinned_counts_hi") * comp.area_ratio / exp

    # ── rate properties ───────────────────────────────────────────────────────

    @property
    def observed_rate(self) -> np.ndarray:
        return self._comp_rate(self._observed)

    @property
    def observed_rate_lo(self) -> np.ndarray:
        return self._comp_rate_lo(self._observed)

    @property
    def observed_rate_hi(self) -> np.ndarray:
        return self._comp_rate_hi(self._observed)

    @property
    def background_rate(self) -> np.ndarray:
        return self._comp_rate(self._background)

    @property
    def background_rate_lo(self) -> np.ndarray:
        return self._comp_rate_lo(self._background)

    @property
    def background_rate_hi(self) -> np.ndarray:
        return self._comp_rate_hi(self._background)

    @property
    def model_rate(self) -> np.ndarray:
        return self._comp_rate(self._model)

    @property
    def model_rate_lo(self) -> np.ndarray:
        return self._comp_rate_lo(self._model)

    @property
    def model_rate_hi(self) -> np.ndarray:
        return self._comp_rate_hi(self._model)

    @property
    def bkg_model_rate(self) -> np.ndarray:
        return self._comp_rate(self._bkg_model)

    @property
    def bkg_model_rate_lo(self) -> np.ndarray:
        return self._comp_rate_lo(self._bkg_model)

    @property
    def bkg_model_rate_hi(self) -> np.ndarray:
        return self._comp_rate_hi(self._bkg_model)

    
    # ═════════════════════════════════════════════════════════════════════════
    # Component properties — spectral rate [# / s / eV]  (derived)
    # ═════════════════════════════════════════════════════════════════════════

    @property
    def observed_spectral_rate(self) -> np.ndarray:
        return self.observed_rate / self.rebinned_widths

    @property
    def observed_spectral_rate_lo(self) -> np.ndarray:
        return self.observed_rate_lo / self.rebinned_widths

    @property
    def observed_spectral_rate_hi(self) -> np.ndarray:
        return self.observed_rate_hi / self.rebinned_widths

    @property
    def background_spectral_rate(self) -> np.ndarray:
        return self.background_rate / self.rebinned_widths

    @property
    def background_spectral_rate_lo(self) -> np.ndarray:
        return self.background_rate_lo / self.rebinned_widths

    @property
    def background_spectral_rate_hi(self) -> np.ndarray:
        return self.background_rate_hi / self.rebinned_widths

    @property
    def model_spectral_rate(self) -> np.ndarray:
        return self.model_rate / self.rebinned_widths

    @property
    def model_spectral_rate_lo(self) -> np.ndarray:
        return self.model_rate_lo / self.rebinned_widths

    @property
    def model_spectral_rate_hi(self) -> np.ndarray:
        return self.model_rate_hi / self.rebinned_widths

    @property
    def bkg_model_spectral_rate(self) -> np.ndarray:
        return self.bkg_model_rate / self.rebinned_widths

    @property
    def bkg_model_spectral_rate_lo(self) -> np.ndarray:
        return self.bkg_model_rate_lo / self.rebinned_widths

    @property
    def bkg_model_spectral_rate_hi(self) -> np.ndarray:
        return self.bkg_model_rate_hi / self.rebinned_widths

    # ═════════════════════════════════════════════════════════════════════════
    # Residuals
    # ═════════════════════════════════════════════════════════════════════════

    @property
    def residuals(self) -> np.ndarray:
        return _require(self._residuals.value, "residuals.value")

    @property
    def significance(self) -> np.ndarray:
        return _require(self._residuals.sigma, "residuals.sigma")

    @property
    def residuals_uncertainty_lo(self) -> np.ndarray:
        return _require(self._residuals.uncertainty_lo, "residuals.uncertainty_lo")

    @property
    def residuals_uncertainty_hi(self) -> np.ndarray:
        return _require(self._residuals.uncertainty_hi, "residuals.uncertainty_hi")

    # ═════════════════════════════════════════════════════════════════════════
    # get() interface
    # ═════════════════════════════════════════════════════════════════════════

    def get_counts(
        self,
        component: str = "observed",
        rebinned: bool = True,
    ) -> np.ndarray:
        """[#]"""
        self._check_component(component)
        comp = getattr(self, f"_{component}")
        if rebinned:
            return _require(comp.rebinned_counts, f"{component}.rebinned_counts")
        return _require(comp.counts, f"{component}.counts")

    def get_rate(self, component: str = "observed") -> np.ndarray:
        """[# / s]"""
        self._check_component(component)
        return _require(
            getattr(self, f"_{component}").rebinned_counts,
            f"{component}.rebinned_counts"
        ) / self._exposure

    def get_spectral_rate(
        self,
        component: str = "observed",
        unit: str = "keV",
    ) -> np.ndarray:
        """[# / s / unit]"""
        self._check_component(component)
        self._check_unit(unit)
        return self.get_rate(component) / self.rebinned_widths * ENERGY_UNITS[unit]

    def get_uncertainty(
        self,
        component: str = "observed",
        side: str = "both",
        quantity: str = "counts",
        unit: str = "keV",
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        self._check_component(component)
        self._check_unit(unit)
        comp: _RateComponent = getattr(self, f"_{component}")
        exp = comp._eff_exposure(self._exposure)

        lo_raw, hi_raw = comp.uncertainty()   # raw counts deltas

        if quantity == "counts":
            lo, hi = lo_raw * comp.area_ratio, hi_raw * comp.area_ratio
        elif quantity == "rate":
            lo = lo_raw * comp.area_ratio / exp
            hi = hi_raw * comp.area_ratio / exp
        elif quantity == "spectral_rate":
            scale = comp.area_ratio / exp / self.rebinned_widths * ENERGY_UNITS[unit]
            lo, hi = lo_raw * scale, hi_raw * scale
        else:
            raise ValueError(
                f"quantity must be 'counts', 'rate', or 'spectral_rate', got '{quantity}'."
            )

        if side == "lo":   return lo
        elif side == "hi": return hi
        elif side == "both": return lo, hi
        else: raise ValueError(f"side must be 'lo', 'hi', or 'both', got '{side}'.")

    
    # ═════════════════════════════════════════════════════════════════════════
    # Uncertainty setters
    # ═════════════════════════════════════════════════════════════════════════

    def set_uncertainty_poisson(
        self,
        component: str = "observed",
        nsigma: float = 1.0,
    ):
        """Asymmetric Poisson bounds on already-stored rebinned counts."""
        from .statistics_utils import poisson_uncertainty
        self._check_component(component)
        comp = getattr(self, f"_{component}")
        _require(comp.rebinned_counts, f"{component}.rebinned_counts")
        lo, hi = poisson_uncertainty(comp.rebinned_counts, nsigma=nsigma)
        comp.rebinned_counts_lo = lo
        comp.rebinned_counts_hi = hi

    def set_uncertainty_gaussian(
        self,
        component: str = "observed",
        nsigma: float = 1.0,
    ):
        """Gaussian sqrt(N) bounds on already-stored rebinned counts."""
        self._check_component(component)
        comp = getattr(self, f"_{component}")
        _require(comp.rebinned_counts, f"{component}.rebinned_counts")
        sigma = np.sqrt(comp.rebinned_counts)
        comp.rebinned_counts_lo = comp.rebinned_counts - nsigma * sigma
        comp.rebinned_counts_hi = comp.rebinned_counts + nsigma * sigma

    # ═════════════════════════════════════════════════════════════════════════
    # Fill methods — energy
    # ═════════════════════════════════════════════════════════════════════════

    def set_energy_from_edges(
        self,
        edges: np.ndarray,
        rebinner=None,
        log: bool = True,
        unit: str = "eV",
    ):
        self._check_unit(unit)
        edges = np.asarray(edges, dtype=float) * ENERGY_UNITS[unit]
        self._log_bins = log
        self._edges = edges
        if rebinner is not None:
            lo, hi = rebinner.get_new_start_and_stop(edges[:-1], edges[1:])
            self._rebinned_edges = np.append(lo, hi[-1])
        else:
            self._rebinned_edges = edges.copy()

    def set_energy_from_lo_hi(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        rebinner=None,
        log: bool = True,
        unit: str = "keV",
    ):
        """
        For instruments that provide separate lo/hi edge arrays (e.g. NuSTAR).
        Converts to eV internally.
        """
        self._check_unit(unit)
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        edges = np.append(lo, hi[-1]) * ENERGY_UNITS[unit]  # → eV
        self.set_energy_from_edges(edges, rebinner=rebinner, log=log)


    # ═════════════════════════════════════════════════════════════════════════
    # Fill methods — components
    # ═════════════════════════════════════════════════════════════════════════

    def _fill_component_from_counts(
        self,
        comp: _RateComponent,
        counts: np.ndarray,
        rebinner,
        area_ratio: float,
        exposure: float | None,
        uncertainty_lo: np.ndarray | None,
        uncertainty_hi: np.ndarray | None,
    ):
        counts = np.asarray(counts, dtype=float)
        self._check_original_length(counts, "counts")
        if rebinner is not None:
            (r_counts,) = rebinner.rebin(counts)
        else:
            r_counts = counts.copy()
        comp.counts          = counts
        comp.rebinned_counts = r_counts
        comp.area_ratio      = area_ratio
        comp.exposure        = exposure   # None → falls back to self._exposure
        comp.input_type      = "counts"
        if uncertainty_lo is not None and uncertainty_hi is not None:
            uncertainty_lo = np.asarray(uncertainty_lo, dtype=float)
            uncertainty_hi = np.asarray(uncertainty_hi, dtype=float)
            comp.rebinned_counts_lo = r_counts - uncertainty_lo
            comp.rebinned_counts_hi = r_counts + uncertainty_hi

    def _fill_component_from_rate(
        self,
        comp: _RateComponent,
        rate: np.ndarray,
        uncertainty_lo: np.ndarray,
        uncertainty_hi: np.ndarray,
        area_ratio: float,
        exposure: float | None,
    ):
        rate           = np.asarray(rate,           dtype=float)
        uncertainty_lo = np.asarray(uncertainty_lo, dtype=float)
        uncertainty_hi = np.asarray(uncertainty_hi, dtype=float)
        self._check_rebinned_length(rate,           "rate")
        self._check_rebinned_length(uncertainty_lo, "uncertainty_lo")
        self._check_rebinned_length(uncertainty_hi, "uncertainty_hi")
        eff_exp = exposure if exposure is not None else self._exposure
        # convert rate → raw counts (undo area_ratio and exposure)
        comp.rebinned_counts    = rate                       * eff_exp / area_ratio
        comp.rebinned_counts_lo = (rate - uncertainty_lo)   * eff_exp / area_ratio
        comp.rebinned_counts_hi = (rate + uncertainty_hi)   * eff_exp / area_ratio
        comp.area_ratio         = area_ratio
        comp.exposure           = exposure
        comp.input_type         = "rate"

    def set_observed_from_counts(
        self,
        counts: np.ndarray,
        rebinner=None,
        area_ratio: float = 1.0,
        exposure: float | None = None,
        uncertainty_lo: np.ndarray | None = None,
        uncertainty_hi: np.ndarray | None = None,
    ):
        self._fill_component_from_counts(
            self._observed, counts, rebinner, area_ratio, exposure,
            uncertainty_lo, uncertainty_hi
        )

    def set_observed_from_rate(
        self,
        rate: np.ndarray,
        uncertainty_lo: np.ndarray,
        uncertainty_hi: np.ndarray,
        area_ratio: float = 1.0,
        exposure: float | None = None,
    ):
        self._fill_component_from_rate(
            self._observed, rate, uncertainty_lo, uncertainty_hi,
            area_ratio, exposure
        )

    def set_background_from_counts(
        self,
        counts: np.ndarray,
        rebinner=None,
        area_ratio: float = 1.0,
        exposure: float | None = None,
        uncertainty_lo: np.ndarray | None = None,
        uncertainty_hi: np.ndarray | None = None,
    ):
        self._fill_component_from_counts(
            self._background, counts, rebinner, area_ratio, exposure,
            uncertainty_lo, uncertainty_hi
        )

    def set_background_from_rate(
        self,
        rate: np.ndarray,
        uncertainty_lo: np.ndarray,
        uncertainty_hi: np.ndarray,
        area_ratio: float = 1.0,
        exposure: float | None = None,
    ):
        self._fill_component_from_rate(
            self._background, rate, uncertainty_lo, uncertainty_hi,
            area_ratio, exposure
        )

    def set_model_from_counts(
        self,
        counts: np.ndarray,
        rebinner=None,
        area_ratio: float = 1.0,
        exposure: float | None = None,
        uncertainty_lo: np.ndarray | None = None,
        uncertainty_hi: np.ndarray | None = None,
    ):
        self._fill_component_from_counts(
            self._model, counts, rebinner, area_ratio, exposure,
            uncertainty_lo, uncertainty_hi
        )

    def set_model_from_rate(
        self,
        rate: np.ndarray,
        uncertainty_lo: np.ndarray,
        uncertainty_hi: np.ndarray,
        area_ratio: float = 1.0,
        exposure: float | None = None,
    ):
        self._fill_component_from_rate(
            self._model, rate, uncertainty_lo, uncertainty_hi,
            area_ratio, exposure
        )

    # ═════════════════════════════════════════════════════════════════════════
    # Derived — compute_*
    # ═════════════════════════════════════════════════════════════════════════
    
    def compute_bkg_plus_model(self):
        _require(self._background.rebinned_counts, "background.rebinned_counts")
        _require(self._model.rebinned_counts,      "model.rebinned_counts")

        b_rate  = self._comp_rate(self._background)
        m_rate  = self._comp_rate(self._model)
        total   = b_rate + m_rate

        # uncertainties in rate space
        b_exp   = self._background._eff_exposure(self._exposure)
        m_exp   = self._model._eff_exposure(self._exposure)
        sig_lo  = np.sqrt(
            (self._background.uncertainty_lo() * self._background.area_ratio / b_exp)**2 +
            (self._model.uncertainty_lo()      * self._model.area_ratio      / m_exp)**2
        )
        sig_hi  = np.sqrt(
            (self._background.uncertainty_hi() * self._background.area_ratio / b_exp)**2 +
            (self._model.uncertainty_hi()      * self._model.area_ratio      / m_exp)**2
        )
        self._bkg_model.rebinned_counts    = total * self._exposure
        self._bkg_model.rebinned_counts_lo = (total - sig_lo) * self._exposure
        self._bkg_model.rebinned_counts_hi = (total + sig_hi) * self._exposure
        self._bkg_model.area_ratio         = 1.0
        self._bkg_model.exposure           = self._exposure

    def compute_residuals(self):
        _require(self._observed.rebinned_counts, "observed.rebinned_counts")
        _require(self._model.rebinned_counts,    "model.rebinned_counts")

        R_on  = self._comp_rate(self._observed)
        R_mod = self._comp_rate(self._model)
        R_off = self._comp_rate(self._background) if self._has_background else np.zeros_like(R_on)

        value = R_on - R_off - R_mod

        def _rate_unc_lo(comp, zero=False):
            if zero:
                return np.zeros_like(R_on)
            exp = comp._eff_exposure(self._exposure)
            return comp.uncertainty_lo() * comp.area_ratio / exp

        def _rate_unc_hi(comp, zero=False):
            if zero:
                return np.zeros_like(R_on)
            exp = comp._eff_exposure(self._exposure)
            return comp.uncertainty_hi() * comp.area_ratio / exp

        unc_lo = np.sqrt(
            _rate_unc_lo(self._observed)**2 +
            _rate_unc_lo(self._background, zero=not self._has_background)**2 +
            _rate_unc_lo(self._model)**2
        )
        unc_hi = np.sqrt(
            _rate_unc_hi(self._observed)**2 +
            _rate_unc_hi(self._background, zero=not self._has_background)**2 +
            _rate_unc_hi(self._model)**2
        )

        sym_sig = lambda comp, zero=False: np.maximum(
            _rate_unc_lo(comp, zero), _rate_unc_hi(comp, zero)
        )
        combined_sig = np.sqrt(
            sym_sig(self._observed)**2 +
            sym_sig(self._background, zero=not self._has_background)**2 +
            sym_sig(self._model)**2
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            sigma = np.where(combined_sig > 0, value / combined_sig, 0.0)

        self._residuals.value          = value
        self._residuals.sigma          = sigma
        self._residuals.uncertainty_lo = unc_lo
        self._residuals.uncertainty_hi = unc_hi

    # ═════════════════════════════════════════════════════════════════════════
    # Internal helpers
    # ═════════════════════════════════════════════════════════════════════════

    def _check_component(self, component: str):
        if component not in self._COMPONENTS:
            raise ValueError(
                f"component must be one of {self._COMPONENTS}, got '{component}'."
            )

    def _check_unit(self, unit: str):
        if unit not in ENERGY_UNITS:
            raise ValueError(
                f"unit must be one of {list(ENERGY_UNITS)}, got '{unit}'."
            )

    def _check_rebinned_length(self, arr: np.ndarray, name: str):
        _check_length(arr, self.n_rebinned_bins, name)

    def _check_original_length(self, arr: np.ndarray, name: str):
        _check_length(arr, self.n_bins, name)

    # ═════════════════════════════════════════════════════════════════════════
    # Convenience
    # ═════════════════════════════════════════════════════════════════════════

    def __repr__(self) -> str:
        filled = []
        if self._edges is not None:
            filled.append(f"energy({self.n_bins}→{self.n_rebinned_bins} bins)")
        for name in ("observed", "background", "model", "bkg_model"):
            if getattr(self, f"_{name}").is_filled():
                filled.append(name)
        if self._residuals.is_filled():
            filled.append("residuals")
        return (
            f"CountsPlotter(detector='{self._detector}', "
            f"exposure={self._exposure:.3g}s, "
            f"filled=[{', '.join(filled)}])"
        )



    def add_to_axes(
        self,
        axd,
        axr,
        show_background: bool = True,
        legend: bool = True,
        legloc=None,
        log_energies: bool = True,
        energy_unit: str = "keV",
        quantity: str = "spectral_rate",
        ulim_scaling: float = 0.5,
        ulim_alpha: float = 1,
        energy_range: list = None
    ):
        """
        Plot the spectrum and residuals.

        Parameters
        ----------
        axd           : matplotlib Axes for the spectrum
        axr           : matplotlib Axes for the residuals
        show_background : whether to plot the background component
        legend        : whether to draw a legend
        legloc        : legend location string or None
        log_energies  : log x-axis if True
        energy_unit   : 'keV' or 'eV'
        quantity      : 'spectral_rate' | 'rate' | 'counts'
        """
        import matplotlib.pyplot as plt

        # ── colors ────────────────────────────────────────────────────────────────
        data_col      = "k"
        bkg_col       = "grey"
        model_col     = "sienna"
        bkg_model_col = "tab:red"
        res_col       = "darkgreen"

        # ── energy arrays ─────────────────────────────────────────────────────────
        scale = ENERGY_UNITS[energy_unit]
        rE     = self.rebinned_centers / scale
        remin  = self.rebinned_lo      / scale
        remax  = self.rebinned_hi      / scale
        redges = self.rebinned_edges   / scale

        if energy_range is not None:
            energy_mask = (remin >= energy_range[0])*(remax <= energy_range[1])

        # ── helpers ───────────────────────────────────────────────────────────────
        def _vals(component):
            if quantity == "spectral_rate":
                return self.get_spectral_rate(component, unit=energy_unit)
            elif quantity == "rate":
                return self.get_rate(component)
            else:
                return self.get_counts(component)

        def _unc(component, side="both"):
            return self.get_uncertainty(
                component, side=side, quantity=quantity, unit=energy_unit)

        # ── data arrays ───────────────────────────────────────────────────────────
        rR_on              = _vals("observed")
        unc_lo_on, unc_hi_on = _unc("observed")

        rR_mod             = _vals("model")
        mod_lo             = _unc("model",     side="lo")
        mod_hi             = _unc("model",     side="hi")


        if show_background:
            rR_off               = _vals("background")
            unc_lo_off, unc_hi_off = _unc("background")
            rR_bkgmod            = _vals("bkg_model")
            bkm_lo               = _unc("bkg_model", side="lo")
            bkm_hi               = _unc("bkg_model", side="hi")

        if energy_range is not None:
            rR_on      = rR_on[energy_mask]
            unc_lo_on  = unc_lo_on[energy_mask]
            unc_hi_on  = unc_hi_on[energy_mask]
            rR_mod     = rR_mod[energy_mask]
            mod_lo     = mod_lo[energy_mask]
            mod_hi     = mod_hi[energy_mask]
            rE         = rE[energy_mask]
            remin      = remin[energy_mask]
            remax      = remax[energy_mask]
            redges     = np.append(remin, remax[-1])

            if show_background:
                rR_off     = rR_off[energy_mask]
                unc_lo_off = unc_lo_off[energy_mask]
                unc_hi_off = unc_hi_off[energy_mask]
                rR_bkgmod  = rR_bkgmod[energy_mask]
                bkm_lo     = bkm_lo[energy_mask]
                bkm_hi     = bkm_hi[energy_mask]
            

        # ── plot ON ───────────────────────────────────────────────────────────────
        uplims = (rR_on - unc_lo_on) <= 0
        pltON = axd.errorbar(
            rE[~uplims], rR_on[~uplims],
            yerr=[unc_lo_on[~uplims], unc_hi_on[~uplims]],
            capsize=3, ls="", marker="_", zorder=10, color=data_col,
        )
        if uplims.any():
            axd.errorbar(
                rE[uplims], unc_hi_on[uplims],
                yerr=unc_hi_on[uplims].max() * ulim_scaling, alpha=ulim_scaling,
                uplims=True, ls="", marker="_", zorder=10, color=data_col,
            )

        # ── plot OFF ──────────────────────────────────────────────────────────────
        if show_background:
            plbkgfill = axd.stairs(
                rR_off, redges, fill=True, alpha=0.4, color=bkg_col)
            plbkgstair = axd.stairs(
                rR_off, redges, fill=False, alpha=1.0, color=bkg_col)
            uplims_off = (rR_off - unc_lo_off) <= 0
            plbkgerr = axd.errorbar(
                rE[~uplims_off], rR_off[~uplims_off],
                yerr=[unc_lo_off[~uplims_off], unc_hi_off[~uplims_off]],
                capsize=2, ls="", marker=".", zorder=10, color=bkg_col,
            )
            if uplims_off.any():
                axd.errorbar(
                    rE[uplims_off], unc_hi_off[uplims_off],
                    yerr=unc_hi_off[uplims_off].max() *ulim_scaling, alpha=ulim_scaling,
                    uplims=True, ls="", marker="_", zorder=10, color=bkg_col,
                )

        # ── plot model + bkg+model bands ──────────────────────────────────────────
        # for i in range(self.n_rebinned_bins):
        #     if show_background:
        #         axd.fill_between(
        #             [remin[i], remax[i]],
        #             (rR_bkgmod - bkm_lo)[i] * np.ones(2),
        #             (rR_bkgmod + bkm_hi)[i] * np.ones(2),
        #             color=bkg_model_col, alpha=0.4, zorder=8,
        #         )
        #     axd.fill_between(
        #         [remin[i], remax[i]],
        #         (rR_mod - mod_lo)[i] * np.ones(2),
        #         (rR_mod + mod_hi)[i] * np.ones(2),
        #         color=model_col, alpha=0.4, zorder=8, hatch=r"//",
        #     )
        # ── model band ────────────────────────────────────────────────────────────
        # repeat each value twice to get step-like edges
        x_step    = np.repeat(redges, 2)[1:-1]          # [e0, e1, e1, e2, e2, e3 ...]
        mod_lo_step = np.repeat(rR_mod - mod_lo, 2)
        mod_hi_step = np.repeat(rR_mod + mod_hi, 2)

        plmodfill = axd.fill_between(
            x_step, mod_lo_step, mod_hi_step,
            color=model_col, alpha=0.4, zorder=8, hatch=r"//")

        if show_background:
            bkm_lo_step = np.repeat(rR_bkgmod - bkm_lo, 2)
            bkm_hi_step = np.repeat(rR_bkgmod + bkm_hi, 2)
            plbkgmodfill = axd.fill_between(
                x_step, bkm_lo_step, bkm_hi_step,
                color=bkg_model_col, alpha=0.4, zorder=8)

        plmodline = axd.stairs(
            rR_mod, redges, color=model_col, zorder=12, label="expected model")
        if show_background:
            plbkgmodline = axd.stairs(
                rR_bkgmod, redges, color=bkg_model_col, zorder=12,
                label="background + expected model")

        # ── legend ────────────────────────────────────────────────────────────────
        if legend:
            proxy_mod = axd.fill_between(
                [], [], [], color=model_col, alpha=0.4, hatch=r"//")
            if show_background:
                proxy_bkm = axd.fill_between(
                    [], [], [], color=bkg_model_col, alpha=0.4)
                axd.legend(
                    [pltON,
                    (plbkgfill, plbkgstair, plbkgerr),
                    (proxy_mod, plmodline),
                    (proxy_bkm, plbkgmodline)],
                    ["observed", "background", "expected", "bkg + expected"],
                    framealpha=1, loc=legloc,
                ).set_zorder(30)
            else:
                axd.legend(
                    [pltON, (proxy_mod, plmodline)],
                    ["observed", "expected"],
                    framealpha=1, loc=legloc,
                ).set_zorder(30)

        # ── residuals ─────────────────────────────────────────────────────────────
        if energy_range is not None:
            sig = self.significance[energy_mask]
        else:
            sig = self.significance

        axr.axhline(0, color="k")
        for level in np.arange(-10, 10.5):
            axr.axhline(level, color="grey", ls="-", alpha=0.3, lw=0.5)
        for level in [-3, -1, 1, 3]:
            axr.axhline(level, color="k", ls=":")
        axr.stairs(sig, redges, fill=True,  alpha=0.4, color=res_col, zorder=15)
        axr.stairs(sig, redges, fill=False, alpha=1.0, color=res_col, zorder=16)

        # ── axes formatting ───────────────────────────────────────────────────────
        xscale = "linear" if not log_energies else "log"
        axd.set_xscale(xscale)
        axr.set_xscale(xscale)
        axr.set_xlim(*axd.get_xlim())
        axd.set_yscale("log")
        axr.set_yticks([-3, -2, -1, 0, 1, 2, 3])
        axr.set_yticklabels(["-3", "", "-1", "0", "1", "", "3"])
        # axd.set_xticklabels([])
        axr.set_xlabel(f"energy [{energy_unit}]")
        if quantity=="counts":
            axd.set_ylabel("counts")
        elif quantity=="rate":
            axd.set_ylabel("counts rate [1/s]")
        elif quantity=="spectral_rate":
            axd.set_ylabel(f"spectral counts rate [1/({energy_unit} s)]")
        
        axd.grid()
        axr.grid(alpha=0.3)

        return axd, axr

    def add_residuals_to_ax(self, ax, Emin_eV=0, Emax_eV=1e100, color_points="tab:green", color_ULs="k"):

        sig  = self.significance
        E    = self.rebinned_centers
        zero = self.get_counts("observed") == 0
        m    = (E >= Emin_eV) & (E <= Emax_eV)
        positive = self.significance > 0

        ax.errorbar(E[m & ~zero], sig[m & ~zero], yerr=1, fmt=".", color=color_points, lw=0.7)
        ax.plot(E[m & zero & positive], sig[m & zero & positive], "v", mfc="none", color=color_ULs, ms=3, alpha=0.3)
        ax.plot(E[m & zero & ~positive], sig[m & zero & ~positive], "^", mfc="none", color=color_ULs, ms=3, alpha=0.3)
        return ax
