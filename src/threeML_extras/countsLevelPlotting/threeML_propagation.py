import numpy as np
from threeML.random_variates import RandomVariates
from tqdm import trange




class ParameterSampler:
    """
    Draw posterior samples once, then iterate over them.
    The working_model is modified in-place at each step.

    Parameters
    ----------
    working_model : astromodels model
        Modified in-place during iteration.
    optimized_model : astromodels model
        Source of best-fit values and free parameter list.
    variates : dict
        Mapping par.path -> array of posterior samples.
    Nprop : int
        Number of samples to draw.
    relevant_params : set of str or None
        Parameter names (keys of free_parameters) to vary.
        All others are frozen at best-fit. None means vary all.
    datalist : 3ML Datalist 
    nuisance : dict
        Contains nuisance parameters to be updated, e.g.:
        nuisance = {
            "cons_miri":        "miri",          # dataset keys in datalist
            "cons_core_21075":  "core_21075",
            "alpha_core_21075": "core_21075",
        }
    best_fit : dict
        The best fit values, e.g.: ar.get_data_frame()["value"].to_dict()
    """

    def __init__(self, working_model, optimized_model, variates, Nprop, cuts=[],
                 relevant_params=None, datalist=None, nuisance=None, best_fit=None):
        self.working_model   = working_model
        self.optimized_model = optimized_model
        self.Nprop           = Nprop
        self.relevant_params = relevant_params  # None = vary all

        # ── init: set working_model to best-fit ──────────────────────────────
        for name, par in optimized_model.free_parameters.items():
            working_model.parameters[par.path].value = \
                optimized_model.parameters[par.path].value

        # ── draw random variates once ─────────────────────────────────────────

        # optional: list of (path, min, max) tuples
        # cuts = [
        #     ("core.spectrum.main.composite.alpha", -1.8, -1.5),
        #     ("core.spectrum.main.composite.K",      0.1,  0.5),
        # ]

        # build boolean mask over all posterior samples
        self.n_samples = next(iter(variates.values())).shape[0]
        self.mask = np.ones(self.n_samples, dtype=bool)
        self.cuts = cuts

        for path, lo, hi in cuts:
            v = variates[path]
            self.mask &= (v >= lo) & (v <= hi)

        valid_idx = np.where(self.mask)[0]
        if len(valid_idx) == 0:
            raise ValueError("No posterior samples survive the cuts.")

        # draw from surviving indices only
        if len(valid_idx) >= Nprop:
            # no replacement needed, subsample without replacement
            self.idx = np.random.choice(valid_idx, size=Nprop, replace=False)
        else:
            print(f"Only {len(valid_idx)} survivors; using all of them.")
            self.idx = valid_idx  # use every surviving sample exactly once
        
        self.Nprop = len(self.idx)

        self.rvs = {
            name: variates[par.path][self.idx]
            for name, par in optimized_model.free_parameters.items()
            if par.path in variates
        }

        # ── nuisance parameters living on plugins ─────────────────────────
        # nuisance = {"cons_core_21075": "core_21075", "alpha_core_21075": "core_21075", ...}
        self.nuisance = {}
        for pname, ds in (nuisance or {}).items():
            if pname in optimized_model.free_parameters:
                continue                      # already handled via the model
            try:
                self.nuisance[pname] = datalist[ds].nuisance_parameters[pname]
            except KeyError:
                raise KeyError(f"{pname!r} not in datalist[{ds!r}].nuisance_parameters: "
                               f"{list(datalist[ds].nuisance_parameters)}")

        self.nuis_best = {p: (best_fit[p] if best_fit is not None else self.nuisance[p].value)
                          for p in self.nuisance}
        # same indices as the model parameters, so correlations are preserved
        self.nuis_rvs = {p: np.asarray(variates[p])[self.idx] for p in self.nuisance}
        self.reset_nuisance()


    def reset_nuisance(self):
        for p, par in self.nuisance.items():
            par.value = self.nuis_best[p]

    def __iter__(self):
        """Iterate over samples, yielding (index, working_model) each step. Set nuisance parameters."""
        for i in range(self.Nprop):
            for name, par in self.working_model.free_parameters.items():
                if self.relevant_params is None or name in self.relevant_params:
                    if name in self.rvs:
                        self.working_model.parameters[par.path].value = self.rvs[name][i]
            for p, par in self.nuisance.items():
                if self.relevant_params is None or p in self.relevant_params:
                    par.value = self.nuis_rvs[p][i]
            yield i, self.working_model

    def __len__(self):
        return self.Nprop


def samples_to_band(samples, method="equal_tail_interval"):
    samples = np.array(samples)
    rvmodels   = [RandomVariates(samples[:, i]) for i in range(samples.shape[1])]
    if method=="equal_tail_interval":
        intervals  = np.array([rv.equal_tail_interval() for rv in rvmodels])
    elif method=="highest_posterior_density_interval":
        intervals  = np.array([rv.highest_posterior_density_interval() for rv in rvmodels])   
    else:
        print(f"method {method} not known! Use either equal_tail_interval or highest_posterior_density_interval")
    return intervals[:, 0], intervals[:, 1]


def synch_model(model, reference_model, verbose=False):
    # set parameters to optimal fit model values
    for path, par in reference_model.parameters.items():
        if path not in model.parameters:
            continue
        target = model.parameters[path]
        if hasattr(target, "is_linked") and target.is_linked:
            continue
        model.parameters[path].value = par.value
        if verbose:
            print(f"set parameter {path} to {par.value}")
    return model




def sample_model_band(
    data,
    optimized_model,
    working_model,
    variates: dict,
    rebinner = None,
    Nprop: int = 300,
    det_name: str | None = None,
    energies_for_flux = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample the model uncertainty band from sampling variates.

    Parameters
    ----------
    data             : 3ML DispersionLike plugin, after set_model(optimized_model)
    optimized_model  : the MLE / posterior mean model
    working_model    : the model object used during sampling
    variates         : dict of {par.path: samples_array} from sampling
    rebinner         : Rebinner instance for energy rebinning
    Nprop            : number of samples to draw
    det_name         : detector name string for eff. area correction matching
    nsigma           : interval width in sigma for equal_tail_interval
    energies_for_flux: also propagate SED band at these energies

    Returns
    -------
    model_counts_rate    : best-fit rebinned counts rate [#/s]
    counts_rate_lo       : lower bound [#/s]
    counts_rate_hi       : upper bound [#/s]
    eflux                : if energies_for_flux is not None, give the SED [keV/cm²s]
    eflux_lo             : lower bound [keV/cm²s]
    eflux_hi             : upper bound [keV/cm²s]
    """
    
    # ── best-fit counts ──
    data.set_model(optimized_model)
    if rebinner is not None:
        (model_counts_rate,) = rebinner.rebin(data.expected_model_rate)
    else:
        model_counts_rate = data.expected_model_rate
    if energies_for_flux is not None:
        eflux = energies_for_flux**2 * optimized_model.get_total_flux(energies_for_flux)
    # ── draw samples ──
    rvs = {
        name: np.random.choice(variates[par.path], size=Nprop)
        for name, par in optimized_model.free_parameters.items()
    }

    data.set_model(working_model)
    samples = []
    eflux_samples = []
    for i in trange(Nprop):
        for name, par in working_model.free_parameters.items():
            data._like_model.parameters[par.path].value = rvs[name][i]
            if name == f"cons_{det_name}":
                data.fix_effective_area_correction(rvs[name][i])
        with np.errstate(all="ignore"):
            if rebinner is not None:
                (s,) = rebinner.rebin(data.expected_model_rate)
            else:
                s = data.expected_model_rate
            samples.append(s)

            if energies_for_flux is not None:
                eflux_samples.append(
                    energies_for_flux**2 * working_model.get_total_flux(energies_for_flux))


    samples = np.array(samples)   # (Nprop, N_rebinned_bins)
    eflux_samples = np.array(eflux_samples)

    rvmodels   = [RandomVariates(samples[:, i]) for i in range(samples.shape[1])]
    intervals  = np.array([rv.equal_tail_interval() for rv in rvmodels])
    counts_rate_lo  = intervals[:, 0]
    counts_rate_hi  = intervals[:, 1]

    if energies_for_flux is None:
        return model_counts_rate, counts_rate_lo, counts_rate_hi
    else:
        rvmodels_eflux   = [RandomVariates(eflux_samples[:, i]) for i in range(eflux_samples.shape[1])]
        intervals_eflux  = np.array([rv.equal_tail_interval() for rv in rvmodels_eflux])
        eflux_lo  = intervals_eflux[:, 0]
        eflux_hi  = intervals_eflux[:, 1]
        return model_counts_rate, counts_rate_lo, counts_rate_hi, eflux, eflux_lo, eflux_hi


def sample_SED_band(
    energies,
    optimized_model,
    working_model,
    variates: dict,
    Nprop: int = 300,
    source: str | None = None,
    functions: list | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample the model uncertainty band from sampling variates.

    Parameters
    ----------
    data             : 3ML DispersionLike plugin, after set_model(optimized_model)
    optimized_model  : the MLE / posterior mean model
    working_model    : the model object used during sampling
    variates         : dict of {par.path: samples_array} from sampling
    rebinner         : Rebinner instance for energy rebinning
    Nprop            : number of samples to draw
    det_name         : detector name string for eff. area correction matching
    nsigma           : interval width in sigma for equal_tail_interval
    energies_for_flux: also propagate SED band at these energies

    Returns
    -------
    model_counts_rate    : best-fit rebinned counts rate [#/s]
    counts_rate_lo       : lower bound [#/s]
    counts_rate_hi       : upper bound [#/s]
    eflux                : if energies_for_flux is not None, give the SED [keV/cm²s]
    eflux_lo             : lower bound [keV/cm²s]
    eflux_hi             : upper bound [keV/cm²s]
    """
    
    # ── best-fit ──
    eflux = energies**2 * optimized_model.get_total_flux(energies)
    # ── draw samples ──
    rvs = {
        name: np.random.choice(variates[par.path], size=Nprop)
        for name, par in optimized_model.free_parameters.items()
    }
    print("here1")
    eflux_samples = []
    for i in trange(Nprop):
        for name, par in working_model.free_parameters.items():
            working_model.parameters[par.path].value = rvs[name][i]
        with np.errstate(all="ignore"):
                eflux_samples.append(
                    energies**2 * working_model.get_total_flux(energies))

    eflux_samples = np.array(eflux_samples)

    rvmodels_eflux   = [RandomVariates(eflux_samples[:, i]) for i in range(eflux_samples.shape[1])]
    intervals_eflux  = np.array([rv.equal_tail_interval() for rv in rvmodels_eflux])
    eflux_lo  = intervals_eflux[:, 0]
    eflux_hi  = intervals_eflux[:, 1]
    return eflux, eflux_lo, eflux_hi


def variatesFromAR(ar):
    variates = {}
    for name, par in ar._free_parameters.items():
        variates[name] = ar.get_variates(par.path)
    return variates

def propagate_uncertainty(
    energies,
    optimized_model,
    working_model,
    variates,
    Nprop=1000,
    source_name=None,
    component_indices=None,
):
    """
    Propagate parameter uncertainties via posterior samples.

    Parameters
    ----------
    source_name : str or None
        If given, restrict to this point source only.
    component_indices : list[int] or None
        If given, evaluate only these indices from
        source.spectrum.main.composite.functions.
        Ignored if source_name is None.
        Index is 0-based.
    """

    def _eval_source_components(model, source_name, component_indices, energies):
        """Sum flux over selected component functions of one source."""
        funcs = model.point_sources[source_name].spectrum.main.composite.functions
        total = None
        for idx in component_indices:
            f = funcs[idx](energies)
            total = f if total is None else total + f
        return energies**2 * total

    def _eval_full(model, energies):
        return energies**2 * model.get_total_flux(energies)

    # ── decide evaluator ──────────────────────────────────────────────────────
    use_components = source_name is not None and component_indices is not None

    if use_components:
        eval_fn = lambda m: _eval_source_components(
            m, source_name, component_indices, energies
        )
    else:
        eval_fn = lambda m: _eval_full(m, energies)

    # ── best-fit ──────────────────────────────────────────────────────────────
    eflux = eval_fn(optimized_model)

    # ── build variate lookup ──────────────────────────────────────────────────
    # variates keys look like  "src.spectrum.main.composite.K_2"
    # free_parameters keys look like "src.spectrum.main.composite.K_2"
    # They should match directly; just guard against missing keys.
    rvs = {
        name: np.random.choice(variates[par.path], size=Nprop)
        for name, par in optimized_model.free_parameters.items()
        if par.path in variates
    }

    # ── filter to relevant parameters only ───────────────────────────────────
    # When using component_indices, only parameters whose suffix index maps to
    # one of the selected components need to vary; others stay at best-fit.
    if use_components:
        funcs = optimized_model.point_sources[source_name].spectrum.main.composite.functions
        n_funcs = len(funcs)

        # astromodels suffixes: component 0 → no suffix, component k → "_k+1"
        # e.g. index 0 → "", index 1 → "_2", index 2 → "_3"
        def _suffix(idx):
            return "" if idx == 0 else f"_{idx + 1}"

        allowed_suffixes = {_suffix(i) for i in component_indices}

        def _param_belongs(path):
            # path: "src.spectrum.main.composite.ParamName_2"
            # strip the parameter leaf name and check its suffix
            leaf = path.split(".")[-1]          # e.g. "K_2" or "alpha"
            # find the numeric suffix if present
            import re
            m = re.search(r"(_\d+)$", leaf)
            suffix = m.group(1) if m else ""
            return suffix in allowed_suffixes

        relevant_rvs = {k: v for k, v in rvs.items() if _param_belongs(k)}
        frozen_rvs   = {k: v for k, v in rvs.items() if k not in relevant_rvs}
    else:
        relevant_rvs = rvs
        frozen_rvs   = {}

    # ── sample loop ───────────────────────────────────────────────────────────
    eflux_samples = []
    for i in trange(Nprop):
        for name, par in working_model.free_parameters.items():
            if name in relevant_rvs:
                working_model.parameters[par.path].value = relevant_rvs[name][i]
            elif name in frozen_rvs:
                # keep at best-fit (already set, but be explicit on first pass)
                working_model.parameters[par.path].value = optimized_model.parameters[par.path].value

        with np.errstate(all="ignore"):
            eflux_samples.append(eval_fn(working_model))

    eflux_samples = np.array(eflux_samples)          # (Nprop, len(energies))

    rvmodels   = [RandomVariates(eflux_samples[:, i]) for i in range(eflux_samples.shape[1])]
    intervals  = np.array([rv.equal_tail_interval() for rv in rvmodels])

    return eflux, intervals[:, 0], intervals[:, 1]