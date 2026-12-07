import pandas as pd
import numpy as np
from ..sparse_utils.sparse_Container import Container


class LongitudinalModel:
    """
    Sparse matrix-native LongitudinalModel operating directly on a `Container`
    (with `product_features`, `event_outcomes`, and `case_dates`) instead of
    re-converting a DataFrame at every timestamp.
    """

    VALID_MODES = {"individual", "contingency"}

    def __init__(
        self,
        data_container: Container,
        time_unit: str,
        case_dates: pd.Series | np.ndarray | list | None = None,
    ):
        if not isinstance(data_container, Container):
            raise TypeError("data_container must be a `Container` instance.")

        if getattr(data_container, "type", None) != "individual" or not hasattr(data_container, "product_features"):
            raise ValueError(
                "LongitudinalModel requires a `Container` built in 'individual' mode "
                "(holding row-level `product_features` and `event_outcomes`)."
            )

        raw_dates = case_dates if case_dates is not None else getattr(data_container, "case_dates", None)
        if raw_dates is None:
            raise ValueError(
                "Case dates must be provided via `case_dates=` or attached to `data_container.case_dates`."
            )

        dates = pd.to_datetime(raw_dates, errors="coerce")
        if len(dates) != data_container.N:
            raise ValueError(
                f"Length of case_dates ({len(dates)}) must match data_container.N ({data_container.N})."
            )

        # Keep only cases with valid timestamps
        valid_mask = ~pd.isna(dates)
        valid_dates = pd.DatetimeIndex(dates[valid_mask])
        sf_valid = data_container.get_sparse_features()[valid_mask]
        so_valid = data_container.get_sparse_outcomes()[valid_mask]

        # Sorting is mandatory and essential for .searchsorted() binary search
        sort_order = np.argsort(valid_dates.to_numpy())
        self.dates = valid_dates[sort_order]
        self.sf = sf_valid[sort_order]
        self.so = so_valid[sort_order]

        self.product_names = np.asarray(data_container.product_names)
        self.ae_names = np.asarray(data_container.ae_names)
        self.time_unit = time_unit
        self.results = []

        self._build_date_bins()

    def _build_date_bins(self):
        """Compute resampled period end-timestamps aligned with `self.dates`."""
        df_dates = pd.DataFrame({
            "date": self.dates,
            "row_idx": np.arange(len(self.dates), dtype=np.int64),
        })
        resampled = df_dates.resample(self.time_unit, on="date")
        self.timestamps = list(resampled.groups.keys())
        self.group_indices = resampled.indices
        
    def _build_sub_container(self, row_selector, mode: str = "individual") -> Container:
        """
        Slice `self.sf` and `self.so` (via an integer cumulative end index or an
        array of disjoint row indices) and assemble a clean sub-Container.
        """
        if mode not in self.VALID_MODES:
            raise ValueError(f"Provided `mode` must be in {self.VALID_MODES}")

        if isinstance(row_selector, (int, float, np.integer)):
            end_idx = int(row_selector)
            if end_idx <= 0:
                raise ValueError("Empty cumulative slice.")
            sf_slice = self.sf[:end_idx]
            so_slice = self.so[:end_idx]
            n_cases = end_idx
        else:
            idx_arr = np.asarray(row_selector, dtype=np.int64)
            if idx_arr.size == 0:
                raise ValueError("Empty disjoint slice.")
            sf_slice = self.sf[idx_arr]
            so_slice = self.so[idx_arr]
            n_cases = int(idx_arr.size)

        # Restrict to products and AEs active in this time window
        prod_active = np.asarray(sf_slice.sum(axis=0)).ravel() > 0
        ae_active = np.asarray(so_slice.sum(axis=0)).ravel() > 0

        if not np.any(prod_active) or not np.any(ae_active):
            raise ValueError("No active product-event pairs in this time slice.")

        sf_sub = sf_slice[:, prod_active]
        so_sub = so_slice[:, ae_active]
        prod_names_sub = self.product_names[prod_active]
        ae_names_sub = self.ae_names[ae_active]

        contingency = (sf_sub.astype(np.float64).T @ so_sub.astype(np.float64)).tocoo()
        contingency.eliminate_zeros()

        sub_container = Container(params=False)
        sub_container.contingency = contingency
        sub_container.product_names = prod_names_sub
        sub_container.ae_names = ae_names_sub
        sub_container.product_index = prod_names_sub
        sub_container.ae_index = ae_names_sub

        if mode == "individual":
            sub_container.type = "individual"
            sub_container.product_features = sf_sub.astype(np.float32)
            sub_container.event_outcomes = so_sub.astype(np.float32)
            sub_container.N = n_cases
        else:
            sub_container.type = "contingency"
            sub_container.N = float(contingency.data.sum())

        return sub_container

    def _execute_slice_task(
        self,
        timestamp,
        row_selector,
        model,
        include_gaps: bool,
        mode: str,
        **kwargs,
    ):
        try:
            sub_container = self._build_sub_container(row_selector, mode=mode)
            if sub_container.contingency.nnz == 0:
                return (timestamp, None) if include_gaps else None
            da_results = model(sub_container, **kwargs)
            return (timestamp, da_results)
        except (ValueError, IndexError, ZeroDivisionError):
            return (timestamp, None) if include_gaps else None

    def _filter_timestamps(self, start_date=None, end_date=None):
        ts_list = self.timestamps
        if start_date is not None:
            start_ts = pd.to_datetime(start_date)
            ts_list = [ts for ts in ts_list if ts >= start_ts]
        if end_date is not None:
            end_ts = pd.to_datetime(end_date)
            ts_list = [ts for ts in ts_list if ts <= end_ts]
        return ts_list

    def run_disjoint(
        self,
        model,
        include_gaps: bool = True,
        mode: str = "individual",
        start_date=None,
        end_date=None,
        **kwargs,
    ):
        """Sequential disjoint version: evaluates independent time bins over [start_date, end_date]."""
        timestamps = self._filter_timestamps(start_date=start_date, end_date=end_date)

        raw_results = []
        for ts in timestamps:
            row_idx = self.group_indices.get(ts, np.array([], dtype=np.int64))
            res = self._execute_slice_task(
                ts,
                row_idx,
                model,
                include_gaps,
                mode,
                **kwargs,
            )
            raw_results.append(res)

        self.results = [res for res in raw_results if res is not None]
        return self.results

    def run(
        self,
        model,
        include_gaps: bool = True,
        mode: str = "individual",
        start_date=None,
        end_date=None,
        **kwargs,
    ):
        """Sequential cumulative version: evaluates expanding windows over [start_date, end_date]."""
        timestamps = self._filter_timestamps(start_date=start_date, end_date=end_date)

        # Binary search for cumulative right-hand boundaries on sorted self.dates
        end_indices = self.dates.searchsorted(timestamps, side="right")

        raw_results = []
        for ts, end_idx in zip(timestamps, end_indices):
            res = self._execute_slice_task(
                ts,
                end_idx,
                model,
                include_gaps,
                mode,
                **kwargs,
            )
            raw_results.append(res)

        self.results = [res for res in raw_results if res is not None]
        return self.results

    def regroup_dates(self, time_unit: str):
        """Change resampling frequency (e.g., 'YE', 'QE', 'ME') without re-sorting matrices."""
        self.time_unit = time_unit
        self._build_date_bins()
        self.results = []
