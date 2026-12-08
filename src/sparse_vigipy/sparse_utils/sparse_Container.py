import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import issparse, csr_matrix


def _extract_active_substances(value):
    """Extract and normalize active substances strictly matching fast_profiles.py."""
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    low = text.casefold()
    if low == "not reported" or low.startswith("not available") or low.startswith("[truncated"):
        return []
    left = text.find("[")
    right = text.find("]", left + 1)
    if left != -1 and right != -1 and right > left + 1:
        substances = [x.strip() for x in text[left + 1:right].split(",") if x.strip()]
    else:
        base = text.split(" (", 1)[0].strip()
        substances = [x.strip() for x in base.split(",") if x.strip()] if base else []

    invalid = {"", "N/A", "NOT AVAILABLE", "NOT REPORTED", "UNKNOWN"}
    return [
        " ".join(name.upper().split())
        for name in substances
        if " ".join(name.upper().split()) not in invalid
    ]


class Container:
    def __init__(self, params=False):
        if params:
            self.param = dict()

    @classmethod
    def _build_from_clean_pairs(
        cls,
        pop_ids: pd.Index,
        prod_df: pd.DataFrame,   # columns: ["id", "prod"]
        reac_df: pd.DataFrame,   # columns: ["id", "reac"]
        mode: str = "individual",
    ) -> "Container":
        """Shared internal sparse builder for 'individual' (unique case) and 'contingency' (co-occurrence) modes."""
        if mode not in {"individual", "contingency"}:
            raise ValueError("mode must be 'individual' or 'contingency'")


        pop_set = set(pop_ids)
        prod_df = prod_df[prod_df["id"].isin(pop_set)].drop_duplicates(["id", "prod"])
        reac_df = reac_df[reac_df["id"].isin(pop_set)].drop_duplicates(["id", "reac"])

        if prod_df.empty or reac_df.empty:
            raise ValueError("No valid data remaining after filtering on population IDs.")

        s_rows = pop_ids.get_indexer(prod_df["id"])
        s_codes, product_names = pd.factorize(prod_df["prod"], sort=True)

        r_rows = pop_ids.get_indexer(reac_df["id"])
        r_codes, ae_names = pd.factorize(reac_df["reac"], sort=True)

        N_cases = len(pop_ids)
        sf = sparse.csr_matrix(
            (np.ones(len(s_rows), dtype=np.float64), (s_rows, s_codes)),
            shape=(N_cases, len(product_names)),
        )
        so = sparse.csr_matrix(
            (np.ones(len(r_rows), dtype=np.float64), (r_rows, r_codes)),
            shape=(N_cases, len(ae_names)),
        )

        # Matrix multiplication: counts exact number of cases sharing each (product, reaction) pair
        contingency = (sf.T @ so).tocoo()
        contingency.eliminate_zeros()

        prod_arr = product_names.to_numpy()
        ae_arr = ae_names.to_numpy()

        container = cls(params=False)
        container.contingency = contingency
        container.product_names = prod_arr
        container.ae_names = ae_arr
        container.product_index = prod_arr
        container.ae_index = ae_arr

        if mode == "individual":
            # UNIQUE CASE view: ror/prr/bcpnn/gps read sf and so for report-level margins and N = N_cases
            container.type = "individual"
            container.product_features = sf.astype(np.float32)
            container.event_outcomes = so.astype(np.float32)
            container.N = int(N_cases)
        else:
            # CO-OCCURRENCE view: omit product_features/event_outcomes -> margins = sums of contingency
            container.type = "contingency"
            container.N = float(contingency.data.sum())

        return container

    # =========================================================================
    # GENERIC METHOD (EUDRAVIGILANCE / RAW PARQUET TABLES)
    # =========================================================================

    @classmethod
    def from_raw_tables(
        cls,
        icsr_df: pd.DataFrame,
        suspects_df: pd.DataFrame,
        reactions_df: pd.DataFrame,
    ) -> "Container":
        """Build a sparse Container 100% aligned with fast_profiles.py and signal_methods.py."""
        pop_ids = pd.Index(icsr_df["safety_report_id"].dropna().unique())
        N = len(pop_ids)
        pop_set = set(pop_ids)

        sub_rows = []
        for row in suspects_df[["safety_report_id", "drug"]].itertuples(index=False):
            if row.safety_report_id in pop_set:
                for sub in _extract_active_substances(row.drug):
                    sub_rows.append((row.safety_report_id, sub))

        if sub_rows:
            sub_df = pd.DataFrame(sub_rows, columns=["id", "substance"]).drop_duplicates(["id", "substance"])
            s_rows = pop_ids.get_indexer(sub_df["id"])
            s_codes, product_names = pd.factorize(sub_df["substance"], sort=True)
            sf = sparse.csr_matrix(
                (np.ones(len(s_rows), dtype=np.float32), (s_rows, s_codes)),
                shape=(N, len(product_names)),
            )
        else:
            product_names = pd.Index([])
            sf = sparse.csr_matrix((N, 0), dtype=np.float32)

        pts = reactions_df["reaction_pt"].astype("string").str.strip()
        valid_rx = pts.notna() & (pts != "") & reactions_df["safety_report_id"].isin(pop_set)

        rx_df = pd.DataFrame({
            "id": reactions_df.loc[valid_rx, "safety_report_id"].to_numpy(),
            "pt": pts.loc[valid_rx].to_numpy(),
        }).drop_duplicates(["id", "pt"])

        if not rx_df.empty:
            r_rows = pop_ids.get_indexer(rx_df["id"])
            r_codes, ae_names = pd.factorize(rx_df["pt"], sort=True)
            so = sparse.csr_matrix(
                (np.ones(len(r_rows), dtype=np.float32), (r_rows, r_codes)),
                shape=(N, len(ae_names)),
            )
        else:
            ae_names = pd.Index([])
            so = sparse.csr_matrix((N, 0), dtype=np.float32)

        contingency = (sf.astype(np.float64).T @ so.astype(np.float64)).tocoo()
        contingency.eliminate_zeros()

        container = cls(params=False)
        container.type = "individual"
        container.product_features = sf
        container.event_outcomes = so
        container.contingency = contingency

        prod_arr = product_names.to_numpy()
        ae_arr = ae_names.to_numpy()
        container.product_names = prod_arr
        container.ae_names = ae_arr
        container.product_index = prod_arr
        container.ae_index = ae_arr
        container.N = N
        return container

    # =========================================================================
    # FAERS METHODS (DEMO, DRUG, REAC)
    # =========================================================================

    @staticmethod
    def _prepare_faers_tables(
        demo_df: pd.DataFrame,
        drug_df: pd.DataFrame,
        reac_df: pd.DataFrame,
        deleted_ids: set | list | None = None,
        roles: tuple[str, ...] = ("PS", "SS"),
        split_combinations: bool = True,
    ) -> tuple[pd.Index, pd.DataFrame, pd.DataFrame]:
        # 1. Deduplicate at the patient level (caseid) -> keep latest primaryid
        demo = demo_df.sort_values("primaryid").drop_duplicates(subset=["caseid"], keep="last")
        if deleted_ids is not None:
            demo = demo[~demo["caseid"].isin(set(deleted_ids))]
        pop_ids = pd.Index(demo["primaryid"].dropna().unique())

        # 2. Filter and normalize suspect active substances
        drugs = drug_df[drug_df["role_cod"].isin(roles)].copy()
        raw_sub = drugs["prod_ai"].fillna(drugs["drugname"]).astype("string")
        if split_combinations:
            raw_sub = raw_sub.str.replace(r"[/;]", ",", regex=True)

        rows = []
        invalid = {"", "N/A", "NOT AVAILABLE", "NOT REPORTED", "UNKNOWN", "NAN", "NONE"}
        for pid, val in zip(drugs["primaryid"], raw_sub):
            if pd.isna(val):
                continue
            for item in str(val).split(","):
                clean = " ".join(item.strip().upper().split())
                if clean and clean not in invalid:
                    rows.append((pid, clean))
        prod_df = pd.DataFrame(rows, columns=["id", "prod"])

        # 3. Extract MedDRA Preferred Terms (PT)
        pts = reac_df["pt"].astype("string").str.strip()
        ok = pts.notna() & (pts != "")
        reac_clean = pd.DataFrame({
            "id": reac_df.loc[ok, "primaryid"].to_numpy(),
            "reac": pts.loc[ok].to_numpy(),
        })
        return pop_ids, prod_df, reac_clean

    @classmethod
    def from_faers_unique_case(
        cls,
        demo_df: pd.DataFrame,
        drug_df: pd.DataFrame,
        reac_df: pd.DataFrame,
        deleted_ids: set | list | None = None,
        roles: tuple[str, ...] = ("PS", "SS"),
        split_combinations: bool = True,
        date_col: str = "fda_dt",
    ) -> "Container":
        """Build a FAERS Container in UNIQUE CASE mode (1 patient = 1 case)."""
        pop_ids, prod_df, reac_clean = cls._prepare_faers_tables(
            demo_df, drug_df, reac_df, deleted_ids, roles, split_combinations
        )
        container = cls._build_from_clean_pairs(pop_ids, prod_df, reac_clean, mode="individual")

        # Attach FAERS dates (YYYYMMDD format) aligned on pop_ids (primaryid)
        if date_col in demo_df.columns:
            dates_faers = (
                demo_df.sort_values("primaryid")
                .drop_duplicates(subset=["primaryid"], keep="last")
                .set_index("primaryid")
                .reindex(pop_ids)[date_col]
            )
            # FAERS dates are stored as integers/strings YYYYMMDD -> format='%Y%m%d' avoids parsing errors
            clean_str = dates_faers.astype("string").str.strip().str.slice(0, 8)
            container.case_dates = pd.to_datetime(clean_str, format="%Y%m%d", errors="coerce").to_numpy()

        return container

    @classmethod
    def from_faers_cooccurrence(
        cls,
        demo_df: pd.DataFrame,
        drug_df: pd.DataFrame,
        reac_df: pd.DataFrame,
        deleted_ids: set | list | None = None,
        roles: tuple[str, ...] = ("PS", "SS"),
        split_combinations: bool = True,
    ) -> "Container":
        """Build a FAERS Container in CARTESIAN CO-OCCURRENCE mode (every product x event pair counts)."""
        pop_ids, prod_df, reac_clean = cls._prepare_faers_tables(
            demo_df, drug_df, reac_df, deleted_ids, roles, split_combinations
        )
        return cls._build_from_clean_pairs(pop_ids, prod_df, reac_clean, mode="contingency")

    # =========================================================================
    # VAERS METHODS (VAERSDATA, VAERSVAX, VAERSSYMPTOMS)
    # =========================================================================

    @staticmethod
    def _prepare_vaers_tables(
        data_df: pd.DataFrame,
        vax_df: pd.DataFrame,
        symptoms_df: pd.DataFrame,
        vax_col: str = "VAX_NAME",
    ) -> tuple[pd.Index, pd.DataFrame, pd.DataFrame]:
        # 1. Unique case population by VAERS_ID
        pop_ids = pd.Index(data_df["VAERS_ID"].dropna().unique())

        # 2. Administered vaccines
        vax = vax_df[vax_df[vax_col].notna()].copy()
        vax_clean = vax[vax_col].astype("string").str.strip().str.upper()
        ok_v = (vax_clean != "") & (~vax_clean.isin({"UNKNOWN", "UNK", "N/A"}))
        prod_df = pd.DataFrame({
            "id": vax.loc[ok_v, "VAERS_ID"].to_numpy(),
            "prod": vax_clean.loc[ok_v].to_numpy(),
        })

        # 3. Symptoms (reshape wide SYMPTOM1..SYMPTOM5 columns into long format)
        symp_cols = [c for c in ("SYMPTOM1", "SYMPTOM2", "SYMPTOM3", "SYMPTOM4", "SYMPTOM5") if c in symptoms_df.columns]
        melted = symptoms_df.melt(
            id_vars=["VAERS_ID"],
            value_vars=symp_cols,
            value_name="reac",
        )[["VAERS_ID", "reac"]].dropna(subset=["reac"])

        melted["reac"] = melted["reac"].astype("string").str.strip()
        melted = melted[melted["reac"] != ""].rename(columns={"VAERS_ID": "id"})

        return pop_ids, prod_df, melted

    @classmethod
    def from_vaers_unique_case(
        cls,
        data_df: pd.DataFrame,
        vax_df: pd.DataFrame,
        symptoms_df: pd.DataFrame,
        vax_col: str = "VAX_NAME",
        date_col: str = "RECVDATE",
    ) -> "Container":
        """Build a VAERS Container in UNIQUE CASE mode (1 VAERS_ID = 1 case)."""
        pop_ids, prod_df, reac_clean = cls._prepare_vaers_tables(
            data_df, vax_df, symptoms_df, vax_col=vax_col
        )
        container = cls._build_from_clean_pairs(pop_ids, prod_df, reac_clean, mode="individual")

        # Attach report dates aligned on pop_ids if date_col is present in data_df
        if date_col in data_df.columns:
            dates_vaers = (
                data_df.drop_duplicates("VAERS_ID")
                .set_index("VAERS_ID")
                .reindex(pop_ids)[date_col]
            )
            container.case_dates = pd.to_datetime(dates_vaers, errors="coerce").to_numpy()

        return container

    @classmethod
    def from_vaers_cooccurrence(
        cls,
        data_df: pd.DataFrame,
        vax_df: pd.DataFrame,
        symptoms_df: pd.DataFrame,
        vax_col: str = "VAX_NAME",
    ) -> "Container":
        """Build a VAERS Container in CARTESIAN CO-OCCURRENCE mode (every vaccine x symptom pair counts)."""
        pop_ids, prod_df, reac_clean = cls._prepare_vaers_tables(
            data_df, vax_df, symptoms_df, vax_col=vax_col
        )
        return cls._build_from_clean_pairs(pop_ids, prod_df, reac_clean, mode="contingency")

    # =========================================================================
    # SPARSE MATRIX ACCESSORS & EXPORT
    # =========================================================================

    def get_sparse_features(self):
        if not hasattr(self, "product_features"):
            raise AttributeError("Container has no 'product_features' attribute.")
        if issparse(self.product_features):
            return self.product_features.tocsr()
        if isinstance(self.product_features, pd.DataFrame) and hasattr(self.product_features, "sparse"):
            return self.product_features.sparse.to_coo().tocsr()
        return csr_matrix(self.product_features)

    def get_sparse_outcomes(self):
        if not hasattr(self, "event_outcomes"):
            raise AttributeError("Container has no 'event_outcomes' attribute.")
        if issparse(self.event_outcomes):
            return self.event_outcomes.tocsr()
        if isinstance(self.event_outcomes, pd.DataFrame) and hasattr(self.event_outcomes, "sparse"):
            return self.event_outcomes.sparse.to_coo().tocsr()
        return csr_matrix(self.event_outcomes)

    def export(self, name, index=False):
        with pd.ExcelWriter(name) as writer:
            self.signals.to_excel(writer, sheet_name="Signals", index=index)
            self.all_signals.to_excel(writer, sheet_name="all_data", index=index)

    def attach_data_table(self, margin_threshold: int = 1) -> "Container":
        """
        Populate `self.data` with the exact 5-column DataFrame structure produced
        by `sparse_data_prep.convert()`, using report-level margins in 'individual'
        mode or matrix-sum margins in 'contingency' mode.
        """
        cont_csr = (
            self.contingency.tocsr()
            if issparse(self.contingency)
            else csr_matrix(self.contingency)
        )

        # Compute marginal totals according to the Container mode
        if getattr(self, "type", None) == "individual" and hasattr(self, "product_features"):
            row_sums = np.asarray(self.get_sparse_features().sum(axis=0)).ravel()
            col_sums = np.asarray(self.get_sparse_outcomes().sum(axis=0)).ravel()
        else:
            row_sums = np.asarray(cont_csr.sum(axis=1)).ravel()
            col_sums = np.asarray(cont_csr.sum(axis=0)).ravel()

        coo = cont_csr.tocoo()
        mask = coo.data >= margin_threshold

        valid_rows = coo.row[mask]
        valid_cols = coo.col[mask]
        n11 = coo.data[mask]

        prod_names = np.asarray(self.product_names)
        ae_names = np.asarray(self.ae_names)

        self.data = pd.DataFrame({
            "product_name": prod_names[valid_rows],
            "ae_name": ae_names[valid_cols],
            "events": n11,
            "product_aes": row_sums[valid_rows],
            "count_across_brands": col_sums[valid_cols],
        })
        return self

    @staticmethod
    def _apply_grouping_and_filters(
        pop_ids: pd.Index,
        prod_df: pd.DataFrame,
        reac_df: pd.DataFrame,
        product_groups: dict[str, list[str] | str] | None = None,
        ae_groups: dict[str, list[str] | str] | None = None,
        exclude_product_patterns: list[str] | str | None = None,
        match_mode: str = "regex",
    ) -> tuple[pd.Index, pd.DataFrame, pd.DataFrame]:
        """
        Apply product groupings (e.g., {'COVID19_PFIZER_ALL': [r'COVID19.*PFIZER']})
        and/or adverse event groupings (e.g., SMQs or HLTs), as well as case-level
        exclusions to mitigate competition bias (masking).

        Parameters
        ----------
        pop_ids : pd.Index
            Unique report/case identifiers defining the study population.
        prod_df : pd.DataFrame
            Normalized product table with columns ['id', 'prod'].
        reac_df : pd.DataFrame
            Normalized reaction table with columns ['id', 'reac'].
        product_groups : dict[str, list[str] | str] | None
            Mapping of {new_group_label: pattern_or_list_of_patterns} for products.
        ae_groups : dict[str, list[str] | str] | None
            Mapping of {new_group_label: pattern_or_list_of_MedDRA_terms} for events.
        exclude_product_patterns : list[str] | str | None
            Product patterns used to exclude exposed cases from the entire analysis
            (including the comparator/reference group).
        match_mode : str
            Matching strategy: "regex" (case-insensitive) or "exact" (strict match).
        """
        if match_mode not in {"regex", "exact"}:
            raise ValueError("match_mode must be 'regex' or 'exact'")

        prod_out = prod_df.copy()
        reac_out = reac_df.copy()
        pop_out = pop_ids

        # 1. Exclude cases exposed to competing products (e.g., other COVID-19 vaccines)
        if exclude_product_patterns:
            patterns = (
                [exclude_product_patterns]
                if isinstance(exclude_product_patterns, str)
                else list(exclude_product_patterns)
            )
            if match_mode == "regex":
                rx = "|".join(patterns)
                excl_mask = prod_out["prod"].astype(str).str.contains(
                    rx, case=False, regex=True, na=False
                )
            else:
                excl_set = {p.strip().upper() for p in patterns}
                excl_mask = prod_out["prod"].astype(str).str.upper().isin(excl_set)

            excluded_ids = set(prod_out.loc[excl_mask, "id"])
            if excluded_ids:
                pop_out = pop_out[~pop_out.isin(excluded_ids)]
                prod_out = prod_out[~prod_out["id"].isin(excluded_ids)]
                reac_out = reac_out[~reac_out["id"].isin(excluded_ids)]

        # 2. Group products / vaccines under unified labels
        if product_groups:
            prod_str = prod_out["prod"].astype(str)
            for group_label, rules in product_groups.items():
                rule_list = [rules] if isinstance(rules, str) else list(rules)
                if match_mode == "regex":
                    rx = "|".join(rule_list)
                    mask = prod_str.str.contains(rx, case=False, regex=True, na=False)
                else:
                    exact_set = {r.strip().upper() for r in rule_list}
                    mask = prod_str.str.upper().isin(exact_set)
                prod_out.loc[mask, "prod"] = group_label

        # 3. Group adverse events (e.g., SMQ or HLT aggregation)
        if ae_groups:
            reac_str = reac_out["reac"].astype(str)
            for group_label, rules in ae_groups.items():
                rule_list = [rules] if isinstance(rules, str) else list(rules)
                if match_mode == "regex":
                    rx = "|".join(rule_list)
                    mask = reac_str.str.contains(rx, case=False, regex=True, na=False)
                else:
                    exact_set = {r.strip() for r in rule_list}
                    mask = reac_str.isin(exact_set)
                reac_out.loc[mask, "reac"] = group_label

        return pop_out, prod_out, reac_out

    # =========================================================================
    # GROUPED BUILDERS & POST-BUILD SPARSE PROJECTION
    # =========================================================================
    @staticmethod
    def build_grouping_matrix(
        labels: np.ndarray,
        item_to_group: dict[str, str] | None = None,
        group_to_patterns: dict[str, list[str] | str] | None = None,
        keep_unmapped: bool = True,
        match_mode: str = "regex",
    ) -> tuple[csr_matrix, np.ndarray]:
        """
        Build a sparse binary membership matrix G (n_items x n_groups) from:
          - item_to_group: ad-hoc dictionary {original_label: new_group_label}
          - group_to_patterns: rule dictionary {new_group_label: pattern_or_list}
        """
        if match_mode not in {"regex", "exact"}:
            raise ValueError("match_mode must be 'regex' or 'exact'")

        label_series = pd.Series([str(lbl) for lbl in labels])
        assigned = pd.Series(index=label_series.index, dtype="object")

        # 1. Exact lookup from user dictionary {original_label: new_group_label}
        if item_to_group:
            norm_map = {str(k).strip(): str(v).strip() for k, v in item_to_group.items()}
            assigned = label_series.map(norm_map)

        # 2. Pattern/list lookup from user dictionary {new_group_label: [patterns]}
        if group_to_patterns:
            for group_label, rules in group_to_patterns.items():
                rule_list = [rules] if isinstance(rules, str) else list(rules)
                if match_mode == "regex":
                    rx = "|".join(rule_list)
                    mask = label_series.str.contains(rx, case=False, regex=True, na=False)
                else:
                    exact_set = {r.strip().upper() for r in rule_list}
                    mask = label_series.str.strip().str.upper().isin(exact_set)
                assigned.loc[mask & assigned.isna()] = str(group_label).strip()

        # 3. Keep unmapped labels as-is or drop them
        if keep_unmapped:
            assigned = assigned.fillna(label_series)
            valid_mask = pd.Series(True, index=label_series.index)
        else:
            valid_mask = assigned.notna()

        valid_rows = np.flatnonzero(valid_mask.to_numpy())
        if len(valid_rows) == 0:
            return csr_matrix((len(labels), 0), dtype=np.float32), np.array([])

        group_codes, new_labels = pd.factorize(assigned.iloc[valid_rows], sort=True)
        G = csr_matrix(
            (np.ones(len(valid_rows), dtype=np.float32), (valid_rows, group_codes)),
            shape=(len(labels), len(new_labels)),
        )
        return G, new_labels.to_numpy()

    def group_container(
        self,
        product_map: dict[str, str] | None = None,
        product_groups: dict[str, list[str] | str] | None = None,
        ae_map: dict[str, str] | None = None,
        ae_groups: dict[str, list[str] | str] | None = None,
        keep_unmapped_products: bool = True,
        keep_unmapped_aes: bool = True,
        match_mode: str = "regex",
    ) -> "Container":
        """
        Project an existing Container onto ad-hoc user dictionaries for products
        and/or adverse events. Automatically renames product_names, ae_names,
        product_index, and ae_index with the new group labels.
        """
        from scipy.sparse import issparse, csr_matrix
        import numpy as np
    
        G_prod, new_prod_names = self.build_grouping_matrix(
            labels=self.product_names,
            item_to_group=product_map,
            group_to_patterns=product_groups,
            keep_unmapped=keep_unmapped_products,
            match_mode=match_mode,
        )
        G_ae, new_ae_names = self.build_grouping_matrix(
            labels=self.ae_names,
            item_to_group=ae_map,
            group_to_patterns=ae_groups,
            keep_unmapped=keep_unmapped_aes,
            match_mode=match_mode,
        )
    
        out = Container(params=False)
        out.product_names = new_prod_names
        out.ae_names = new_ae_names
        out.product_index = new_prod_names
        out.ae_index = new_ae_names
    
        if getattr(self, "type", None) == "individual" and hasattr(self, "product_features"):
            sf_grouped = ((self.get_sparse_features() @ G_prod) > 0).astype(np.float32)
            so_grouped = ((self.get_sparse_outcomes() @ G_ae) > 0).astype(np.float32)
    
            cont = (sf_grouped.astype(np.float64).T @ so_grouped.astype(np.float64)).tocoo()
            cont.eliminate_zeros()
    
            out.type = "individual"
            out.product_features = sf_grouped
            out.event_outcomes = so_grouped
            out.contingency = cont
            out.N = int(self.N)
        else:
            cont_csr = self.contingency.tocsr() if issparse(self.contingency) else csr_matrix(self.contingency)
            cont = (G_prod.T @ cont_csr @ G_ae).tocoo()
            cont.eliminate_zeros()
    
            out.type = "contingency"
            out.contingency = cont
            out.N = float(cont.data.sum())

        if hasattr(self, "case_dates"):
            out.case_dates = self.case_dates

        return out

    @classmethod
    def from_grouped_pairs(
        cls,
        pop_ids: pd.Index,
        prod_df: pd.DataFrame,   # columns: ["id", "prod"]
        reac_df: pd.DataFrame,   # columns: ["id", "reac"]
        mode: str = "individual",
        product_map: dict[str, str] | None = None,
        product_groups: dict[str, list[str] | str] | None = None,
        ae_map: dict[str, str] | None = None,
        ae_groups: dict[str, list[str] | str] | None = None,
        exclude_product_patterns: list[str] | str | None = None,
        match_mode: str = "regex",
    ) -> "Container":
        """
        Generic grouped builder for any source (VAERS, FAERS, EudraVigilance)
        accepting ad-hoc user dictionaries {item: group} and/or {group: patterns}.
        """
        pop_out = pop_ids
        prod_out = prod_df.copy()
        reac_out = reac_df.copy()

        # 1. Optional case-level exclusion of competing products
        if exclude_product_patterns:
            patterns = (
                [exclude_product_patterns]
                if isinstance(exclude_product_patterns, str)
                else list(exclude_product_patterns)
            )
            rx = "|".join(patterns)
            excl_mask = prod_out["prod"].astype(str).str.contains(rx, case=False, regex=True, na=False)
            excluded_ids = set(prod_out.loc[excl_mask, "id"])
            if excluded_ids:
                pop_out = pop_out[~pop_out.isin(excluded_ids)]
                prod_out = prod_out[~prod_out["id"].isin(excluded_ids)]
                reac_out = reac_out[~reac_out["id"].isin(excluded_ids)]

        # 2. Apply ad-hoc product mappings
        if product_map:
            norm_pmap = {str(k).strip().upper(): str(v).strip() for k, v in product_map.items()}
            mapped_p = prod_out["prod"].astype(str).str.strip().str.upper().map(norm_pmap)
            prod_out.loc[mapped_p.notna(), "prod"] = mapped_p.dropna()

        if product_groups:
            pop_out, prod_out, reac_out = cls._apply_grouping_and_filters(
                pop_out, prod_out, reac_out, product_groups=product_groups, match_mode=match_mode
            )

        # 3. Apply ad-hoc adverse event mappings
        if ae_map:
            norm_amap = {str(k).strip(): str(v).strip() for k, v in ae_map.items()}
            mapped_a = reac_out["reac"].astype(str).str.strip().map(norm_amap)
            reac_out.loc[mapped_a.notna(), "reac"] = mapped_a.dropna()

        if ae_groups:
            pop_out, prod_out, reac_out = cls._apply_grouping_and_filters(
                pop_out, prod_out, reac_out, ae_groups=ae_groups, match_mode=match_mode
            )

        return cls._build_from_clean_pairs(pop_out, prod_out, reac_out, mode=mode)


    @classmethod
    def from_vaers_grouped(
        cls,
        data_df: pd.DataFrame,
        vax_df: pd.DataFrame,
        symptoms_df: pd.DataFrame,
        vax_col: str = "VAX_NAME",
        mode: str = "individual",
        product_map: dict[str, str] | None = None,
        product_groups: dict[str, list[str] | str] | None = None,
        ae_map: dict[str, str] | None = None,
        ae_groups: dict[str, list[str] | str] | None = None,
        exclude_product_patterns: list[str] | str | None = None,
        match_mode: str = "regex",
        date_col: str = "RECVDATE",
    ) -> "Container":
        """Build a grouped VAERS Container directly from raw VAERS tables."""
        pop_ids, prod_df, reac_clean = cls._prepare_vaers_tables(
            data_df, vax_df, symptoms_df, vax_col=vax_col
        )
        container = cls.from_grouped_pairs(
            pop_ids=pop_ids,
            prod_df=prod_df,
            reac_df=reac_clean,
            mode=mode,
            product_map=product_map,
            product_groups=product_groups,
            ae_map=ae_map,
            ae_groups=ae_groups,
            exclude_product_patterns=exclude_product_patterns,
            match_mode=match_mode,
        )
        if mode == "individual" and date_col in data_df.columns:
            # Re-align dates on the potentially filtered population (after exclusions)
            pop_filtered = (
                pop_ids[~pop_ids.isin(set(prod_df.loc[
                    prod_df["prod"].astype(str).str.contains(
                        "|".join([exclude_product_patterns] if isinstance(exclude_product_patterns, str) else exclude_product_patterns),
                        case=False, regex=True, na=False
                    ), "id"
                ]))]
                if exclude_product_patterns else pop_ids
            )
            dates_vaers = (
                data_df.drop_duplicates("VAERS_ID")
                .set_index("VAERS_ID")
                .reindex(pop_filtered)[date_col]
            )
            container.case_dates = pd.to_datetime(dates_vaers, errors="coerce").to_numpy()
        return container

    @classmethod
    def from_faers_grouped(
        cls,
        demo_df: pd.DataFrame,
        drug_df: pd.DataFrame,
        reac_df: pd.DataFrame,
        deleted_ids: set | list | None = None,
        roles: tuple[str, ...] = ("PS", "SS"),
        split_combinations: bool = True,
        mode: str = "individual",
        product_map: dict[str, str] | None = None,
        product_groups: dict[str, list[str] | str] | None = None,
        ae_map: dict[str, str] | None = None,
        ae_groups: dict[str, list[str] | str] | None = None,
        exclude_product_patterns: list[str] | str | None = None,
        match_mode: str = "regex",
        date_col: str = "fda_dt",
    ) -> "Container":
        """Build a grouped FAERS Container directly from raw FAERS tables."""
        pop_ids, prod_df, reac_clean = cls._prepare_faers_tables(
            demo_df, drug_df, reac_df, deleted_ids, roles, split_combinations
        )
        container = cls.from_grouped_pairs(
            pop_ids=pop_ids,
            prod_df=prod_df,
            reac_df=reac_clean,
            mode=mode,
            product_map=product_map,
            product_groups=product_groups,
            ae_map=ae_map,
            ae_groups=ae_groups,
            exclude_product_patterns=exclude_product_patterns,
            match_mode=match_mode,
        )
        if mode == "individual" and date_col in demo_df.columns:
            pop_filtered = (
                pop_ids[~pop_ids.isin(set(prod_df.loc[
                    prod_df["prod"].astype(str).str.contains(
                        "|".join([exclude_product_patterns] if isinstance(exclude_product_patterns, str) else exclude_product_patterns),
                        case=False, regex=True, na=False
                    ), "id"
                ]))]
                if exclude_product_patterns else pop_ids
            )
            dates_faers = (
                demo_df.sort_values("primaryid")
                .drop_duplicates(subset=["primaryid"], keep="last")
                .set_index("primaryid")
                .reindex(pop_filtered)[date_col]
            )
            clean_str = dates_faers.astype("string").str.strip().str.slice(0, 8)
            container.case_dates = pd.to_datetime(clean_str, format="%Y%m%d", errors="coerce").to_numpy()
        return container

