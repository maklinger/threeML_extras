import numpy as np
from scipy.special import factorial
from numba import njit
from astromodels.core.parameter import Parameter
from threeML.plugins.OGIPLike import OGIPLike
import time

from threeML.io.logging import setup_logger
log = setup_logger(__name__)

class OGIPPileupLike(OGIPLike):

    def __init__(
        self,
        name,
        observation,
        background=None,
        response=None,
        arf_file=None,
        alpha=0.5,
        f=0.95,
        n_regions=1,
        g0=1.0,
        nterms=30,
        ftime=None,
        fracexpo=None,
        verbose=True,
        internal_grid_num_points=4096,
        internal_grid_E_min_keV=0,
        internal_grid_E_max_keV=15,
    ):
        super().__init__(
            name=name,
            observation=observation,
            background=background,
            response=response,
            arf_file=arf_file,
            verbose=verbose,
        )

        rsp = self._response
        if rsp.arf is None:
            raise RuntimeError(f"[{name}] No ARF loaded. OGIPLikePileup requires a separate ARF file.")

        mc = rsp.monte_carlo_energies
        self._arf_energ_lo = mc[:-1]
        self._arf_energ_hi = mc[1:]
        self._specresp     = rsp.arf.astype(float)
        self._rmf          = rsp.rmf.astype(float)

        self._ftime    = float(ftime)    if ftime    is not None else self._read_ftime_from_header()
        self._fracexpo = float(fracexpo) if fracexpo is not None else self._read_fracexpo_from_header()
        self._g0        = float(g0)
        self._n_regions = int(n_regions)
        self._nterms    = int(nterms)

        self._alpha_par = Parameter(
            f"alpha_{name}", alpha,
            min_value=0.0, max_value=1.0, delta=0.05, free=True,
            desc=f"JDPileup grade-migration parameter for {name}",
        )
        self._f_par = Parameter(
            f"f_{name}", f,
            min_value=0.0, max_value=1.0, delta=0.01, free=False,
            desc=f"JDPileup PSF fraction for {name}",
        )

        self._nuisance_parameters[self._alpha_par.name] = self._alpha_par
        self._nuisance_parameters[self._f_par.name]     = self._f_par


        self.NUM_POINTS = internal_grid_num_points # 4096 — hard-coded in C
        self.E_MIN      = internal_grid_E_min_keV
        self.E_MAX      = internal_grid_E_max_keV # keV — hard-coded in C
        self.e_int_lo = np.linspace(self.E_MIN, self.E_MAX, self.NUM_POINTS+1)[:-1]   # 4096 uniform bins
        self.e_int_hi = np.linspace(self.E_MIN, self.E_MAX, self.NUM_POINTS+1)[1:]
        self.e_int_mid = 0.5 * (self.e_int_lo + self.e_int_hi)
        self.dE_int = self.e_int_hi - self.e_int_lo               # uniform, ~3.66e-3 keV

        self._last_pileup_fractions = None
        self._last_integral_ae      = None
        self._last_num_terms        = None
        self._differential_flux     = None

        if verbose:
            log.info(f"[{name}] OGIPLikePileup ready: ftime={self._ftime:.4f} s, "
                    f"fracexpo={self._fracexpo:.4f}, alpha={alpha} (free), f={f} (frozen)")

            
    def _read_ftime_from_header(self):
        try:
            import astropy.io.fits as fits
            with fits.open(self._observed_spectrum._file_name) as f:
                hdr = f["SPECTRUM"].header
                
                val = hdr.get("EXPTIME", None)
                if val is not None:
                    log.info(f"[{self._name}] ftime={float(val):.5f} s (source: EXPTIME)")
                    return float(val)
                
                val = hdr.get("TIMEDEL", None)
                if val is not None:
                    corrected = float(val) - 0.04104
                    log.warning(
                        f"[{self._name}] EXPTIME not found, using TIMEDEL - 0.04104 s "
                        f"(subtracting charge transfer time): {corrected:.5f} s"
                    )
                    return corrected

        except Exception as e:
            log.warning(f"[{self._name}] Could not read PHA header ({e}), defaulting to 3.2 s")

        log.warning(f"[{self._name}] EXPTIME/TIMEDEL not found, defaulting to 3.2 s")
        return 3.2

    def _read_fracexpo_from_header(self):
        try:
            import astropy.io.fits as fits
            arf_file = self._response._arf_file   # ← correct attribute
            with fits.open(str(arf_file)) as f:
                val = f["SPECRESP"].header.get("FRACEXPO", None)
            if val is not None:
                log.info(f"[{self._name}] fracexpo={float(val):.5f} (source: FRACEXPO from ARF)")
                return float(val)
        except Exception as e:
            log.warning(f"[{self._name}] Could not read ARF header ({e}), defaulting fracexpo=1.0")
        return 1.0


    def set_model(self, likelihood_model):
        super().set_model(likelihood_model)
        # self._differential_flux, _ = self._get_diff_flux_and_integral(
        #     self._like_model,
        #     integrate_method=self._model_integrate_method,
        # )

    def _evaluate_model(self, precalc_fluxes=None):
        
        # self.t = {}
        
        # Standard 3ML folding for the unpiled fraction
        # t0 = time.perf_counter()
        unpiled_counts_rate = super()._evaluate_model(precalc_fluxes) * (1.0 - self._f_par.value)
        # self.t['super._evaluate_model'] = time.perf_counter() - t0

        # piled part
        Etrue = (self._response.monte_carlo_energies[1:] + self._response.monte_carlo_energies[:-1]) / 2
        # t0 = time.perf_counter()
        diff_flux_Eint = np.zeros_like(self.e_int_mid)
        source_name = getattr(self, "_source_name", None)
        for i in range(self._like_model.get_number_of_point_sources()):
            src = self._like_model.point_sources[
                list(self._like_model.point_sources.keys())[i]
            ]
            if source_name is None or src.name == source_name:
                # differential flux [photons/cm²/s/keV] at each midpoint
                # diff_flux_Etrue += self._like_model.get_point_source_fluxes(i, Etrue)
                diff_flux_Eint += self._like_model.get_point_source_fluxes(i, self.e_int_mid)
        # self.t['flux_eval'] = time.perf_counter() - t0
        # on Etrue grid because arf is given on Etrue grid

        q = self._ftime / self._n_regions * self._f_par.value * diff_flux_Eint * self.dE_int
        q *= np.exp(np.interp(
            np.log(self.e_int_mid), np.log(Etrue), np.log(self._response.arf+1e-100), 
            left=-300, right=-300
            ))
            # self.e_int_mid, Etrue, np.log(self._response.arf+1e-100)))


        n = len(q)
        mu = np.sum(q)
        self.mu = mu
        # self.t['q_and_mu'] = time.perf_counter() - t0

        if mu == 0:
            # no counts
            dispersed_rate_per_channel = np.zeros_like(unpiled_counts_rate)
            print(np.sum(q))

        else:
            
            # Zero-pad for linear convolution
            # t0 = time.perf_counter()
            q_pad = np.zeros(2 * n)
            q_pad[:n] = q
            Q_hat = np.fft.rfft(q_pad)                         # (M,)
            # self.t['fft'] = time.perf_counter() - t0

            # Build matrix of powers: Q_mat[p-1, :] = Q_hat^p
            # t0 = time.perf_counter()
            p_idx = np.arange(1, self._nterms + 1)                # (P,)
            Q_mat = np.cumprod(
                np.tile(Q_hat[None, :], (self._nterms, 1)), axis=0
            )                                                   # (P, M)

            # Weights: alpha^(p-1) / p!
            weights = (self._alpha_par.value ** (p_idx - 1)) / factorial(p_idx)  # (P,)
            self.pileup_matrix = weights[:, None] * Q_mat
            Q_sum = (self.pileup_matrix).sum(axis=0)      # (M,)
            # self.t['cumprod_sum'] = time.perf_counter() - t0

            # Back to real space
            # t0 = time.perf_counter()
            piled_counts = np.fft.irfft(Q_sum)[:n]
            piled_counts = np.maximum(piled_counts, 0.0)

            # Prefactor
            piled_counts *= np.exp(-mu / self._g0) * self._n_regions #* self.fracexpo # not in eq. A4?
            self.piled_counts_rate = piled_counts / self._ftime
            # self.t['ifft_prefactor'] = time.perf_counter() - t0

            # for each E_true bin, sum all E_int bins that fall inside it
            # np.searchsorted gives the E_true bin index for each E_int midpoint
            # t0 = time.perf_counter()
            bin_idx = np.searchsorted(self._response.monte_carlo_energies[1:], self.e_int_mid)  # shape (n_Eint,)
            bin_idx = np.clip(bin_idx, 0, len(Etrue) - 1)  # clip to valid range
            piled_etrue = np.bincount(bin_idx, weights=self.piled_counts_rate,
                                    minlength=len(Etrue))              # shape (n_Etrue,)
            # self.t['rebin'] = time.perf_counter() - t0
            
            # Apply energy dispersion
            # t0 = time.perf_counter()
            dispersed_rate_per_channel = np.dot(self._response.rmf, piled_etrue)
            # self.t['rmf_convolve'] = time.perf_counter() - t0
            
        return unpiled_counts_rate + dispersed_rate_per_channel


    @property
    def alpha(self):
        return self._alpha_par

    @property
    def f(self):
        return self._f_par

    def freeze_alpha(self, value=None):
        if value is not None:
            self._alpha_par.value = value
        self._alpha_par.free = False

    def free_alpha(self):
        self._alpha_par.free = True

    def freeze_f(self, value=None):
        if value is not None:
            self._f_par.value = value
        self._f_par.free = False

    def free_f(self):
        self._f_par.free = True


    def _output(self):
        import pandas as pd
        base = super()._output()
        info = {
            "pileup alpha":     self._alpha_par.value,
            "pileup f":         self._f_par.value,
            "pileup ftime":     self._ftime,
            "pileup fracexpo":  self._fracexpo,
            "pileup g0":        self._g0,
            "pileup n_regions": self._n_regions,
        }
        return pd.concat([base, pd.Series(info)])




