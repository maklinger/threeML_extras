import numpy as np



class NotEnoughData(RuntimeError):
    pass


class Rebinner:
    """
    Rebins vectors keeping a minimum summed value per bin,
    respecting a boolean mask. Masked bins are excluded from
    accumulation and close any open bin early.

    Interface matches threeML.utils.binner.Rebinner:
      - rebin(*vectors)          -> list of rebinned arrays
      - rebin_errors(*vectors)   -> list of rebinned error arrays (quadrature)
      - get_new_start_and_stop(emin, emax) -> (remin, remax)
      - n_bins                   -> int
      - grouping                 -> array (for OGIP PHA compatibility)
    """

    def __init__(self, vector_to_rebin_on, min_value_per_bin, mask=None):
        vector_to_rebin_on = np.asarray(vector_to_rebin_on, dtype=float)

        total = np.sum(vector_to_rebin_on)
        if total < min_value_per_bin:
            raise NotEnoughData(
                f"Vector total is {total}, cannot rebin at "
                f"{min_value_per_bin} per bin"
            )

        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            assert mask.shape[0] == len(vector_to_rebin_on), (
                "The provided mask must have the same number of "
                "elements as the vector to rebin on"
            )
        else:
            mask = np.ones_like(vector_to_rebin_on, dtype=bool)

        self._mask = mask

        # Build starts/stops (stop is exclusive, like 3ML)
        starts = []
        stops = []
        grouping = np.zeros_like(vector_to_rebin_on)

        n = 0.0
        bin_open = False
        n_grouped_bins = 0

        for index, b in enumerate(vector_to_rebin_on):
            if not mask[index]:
                # masked bin: close any open bin early
                if bin_open:
                    stops.append(index)
                    n = 0.0
                    bin_open = False
                    if n_grouped_bins > 1:
                        grouping[index - n_grouped_bins + 1: index] = -1
                        grouping[index] = 1
                    n_grouped_bins = 0
                # else: do nothing
            else:
                if not bin_open:
                    bin_open = True
                    starts.append(index)
                    n = 0.0

                n += b
                n_grouped_bins += 1

                if n >= min_value_per_bin:
                    stops.append(index + 1)   # exclusive stop, matches 3ML
                    n = 0.0
                    bin_open = False
                    if n_grouped_bins > 1:
                        grouping[index - n_grouped_bins + 1: index] = -1
                        grouping[index] = 1
                    n_grouped_bins = 0

        # close any trailing open bin (partial, kept as-is — matches 3ML)
        if bin_open:
            stops.append(len(vector_to_rebin_on))

        assert len(starts) == len(stops), (
            "Bug: starts and stops are not equal in number"
        )

        self._starts = np.array(starts, dtype=int)
        self._stops = np.array(stops, dtype=int)
        self._grouping = grouping
        self._min_value_per_bin = min_value_per_bin
        self._n_bins = len(starts)

    @property
    def n_bins(self):
        return self._n_bins

    @property
    def grouping(self):
        return self._grouping

    def rebin(self, *vectors):
        """Sum each vector over rebinned groups. Returns list of arrays."""
        rebinned = []
        for vector in vectors:
            vector = np.asarray(vector)
            assert len(vector) == len(self._mask), (
                "Vector to rebin must have the same length as the "
                "original vector"
            )
            rebinned.append(np.array([
                vector[s:e].sum()
                for s, e in zip(self._starts, self._stops)
            ]))
        return rebinned

    def rebin_uncertainties(self, *vectors):
        """Rebin uncertainties by summing in quadrature. Returns list of arrays."""
        rebinned = []
        for vector in vectors:
            vector = np.asarray(vector)
            assert len(vector) == len(self._mask), (
                "Vector to rebin must have the same length as the "
                "original vector"
            )
            rebinned.append(np.array([
                np.sqrt(np.sum(vector[s:e] ** 2))
                for s, e in zip(self._starts, self._stops)
            ]))
        return rebinned

    def get_new_start_and_stop(self, old_start, old_stop):
        """Return rebinned energy edges from original per-bin lo/hi arrays."""
        old_start = np.asarray(old_start)
        old_stop = np.asarray(old_stop)
        assert len(old_start) == len(self._mask)
        assert len(old_stop) == len(self._mask)

        new_start = np.array([old_start[s] for s in self._starts])
        new_stop = np.array([old_stop[e - 1] for e in self._stops])  # e is exclusive
        return new_start, new_stop

