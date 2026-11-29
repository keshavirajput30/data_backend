import uuid
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from typing import Dict, Any, List, Optional
from app.services.dataset_service import dataset_service
from app.services.assumption_service import assumption_service
from app.utils.data_types import classify_column

class HypothesisService:
    @staticmethod
    def generate_suggestions(dataset_id: str) -> List[Dict[str, Any]]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in df.columns if c not in num_cols and 2 <= df[c].nunique() <= 10]

        suggestions = []
        
        # 1. Two-group numerical comparison
        two_group_cols = [c for c in cat_cols if df[c].nunique() == 2]
        if two_group_cols and num_cols:
            grp_col = two_group_cols[0]
            val_col = num_cols[0]
            cats = list(df[grp_col].dropna().unique())[:2]
            suggestions.append({
                "id": str(uuid.uuid4()),
                "research_question": f"Is there a significant difference in average {val_col} between {cats[0]} and {cats[1]} in {grp_col}?",
                "h0": f"The population mean of {val_col} is equal for {cats[0]} and {cats[1]} (μ₁ = μ₂).",
                "h1": f"The population mean of {val_col} differs between {cats[0]} and {cats[1]} (μ₁ ≠ μ₂).",
                "test_type": "welch_t",
                "test_name": "Welch's Independent Samples t-test",
                "variables": {"outcome": val_col, "group": grp_col, "group_a": str(cats[0]), "group_b": str(cats[1])},
                "rationale": "Comparing means of a continuous outcome between two independent groups without assuming equal variances.",
                "assumptions_summary": ["Independent samples", "Continuous outcome", "Approximate normality of group distributions"]
            })

        # 2. Multi-group (3+) numerical comparison (ANOVA)
        multi_group_cols = [c for c in cat_cols if df[c].nunique() >= 3]
        if multi_group_cols and num_cols:
            grp_col = multi_group_cols[0]
            val_col = num_cols[0] if len(num_cols) == 1 else num_cols[1] if len(num_cols) > 1 else num_cols[0]
            suggestions.append({
                "id": str(uuid.uuid4()),
                "research_question": f"Does {grp_col} influence the level of {val_col} across all categories?",
                "h0": f"The mean {val_col} is equal across all {grp_col} groups (μ₁ = μ₂ = ... = μₖ).",
                "h1": f"At least one group in {grp_col} has a significantly different mean {val_col}.",
                "test_type": "one_way_anova",
                "test_name": "One-Way Analysis of Variance (ANOVA)",
                "variables": {"outcome": val_col, "group": grp_col},
                "rationale": f"Compares means across {df[grp_col].nunique()} distinct groups simultaneously to prevent inflation of Type I error.",
                "assumptions_summary": ["Independent observations", "Normality within groups", "Homogeneity of variance across groups"]
            })

        # 3. Correlation between two continuous variables
        if len(num_cols) >= 2:
            c1, c2 = num_cols[0], num_cols[1]
            suggestions.append({
                "id": str(uuid.uuid4()),
                "research_question": f"Is there a statistically significant linear correlation between {c1} and {c2}?",
                "h0": f"There is no correlation between {c1} and {c2} in the population (ρ = 0).",
                "h1": f"There is a non-zero correlation between {c1} and {c2} (ρ ≠ 0).",
                "test_type": "pearson_corr",
                "test_name": "Pearson Correlation Significance Test",
                "variables": {"variable_x": c1, "variable_y": c2},
                "rationale": f"Tests whether the observed linear association between {c1} and {c2} is statistically distinguishable from zero.",
                "assumptions_summary": ["Continuous metric variables", "Linear relationship", "Bivariate normality", "Absence of extreme outliers"]
            })

        # 4. Association between two categorical variables (Chi-Square)
        if len(cat_cols) >= 2:
            c1, c2 = cat_cols[0], cat_cols[1]
            suggestions.append({
                "id": str(uuid.uuid4()),
                "research_question": f"Is there an association between {c1} and {c2}?",
                "h0": f"{c1} and {c2} are independent (no association).",
                "h1": f"{c1} and {c2} are dependent (significant association exists).",
                "test_type": "chi_square",
                "test_name": "Chi-Square Test of Independence",
                "variables": {"variable_1": c1, "variable_2": c2},
                "rationale": f"Tests whether the distribution of {c2} differs systematically according to {c1}.",
                "assumptions_summary": ["Categorical variables", "Independent observations", "Expected frequency >= 5 in 80%+ of contingency cells"]
            })

        # 5. One-sample benchmark t-test
        if num_cols:
            col = num_cols[0]
            sample_mean = round(float(df[col].dropna().mean()), 2)
            benchmark = round(sample_mean * 1.05, 2)
            suggestions.append({
                "id": str(uuid.uuid4()),
                "research_question": f"Is the average {col} significantly different from the industry benchmark value of {benchmark}?",
                "h0": f"The population mean of {col} equals {benchmark} (μ = {benchmark}).",
                "h1": f"The population mean of {col} differs from {benchmark} (μ ≠ {benchmark}).",
                "test_type": "one_sample_t",
                "test_name": "One-Sample t-Test",
                "variables": {"outcome": col, "test_value": benchmark},
                "rationale": f"Compares the sample mean of {col} against a known or theoretical target value ({benchmark}).",
                "assumptions_summary": ["Continuous metric variable", "Random sample", "Approximate normality of sample distribution"]
            })

        return suggestions

    @staticmethod
    def recommend_test(dataset_id: str, variables: Dict[str, Any]) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        
        outcome_col = variables.get("outcome") or variables.get("variable_y") or variables.get("variable_1")
        group_col = variables.get("group") or variables.get("variable_x") or variables.get("variable_2")
        
        if not outcome_col:
            return {"recommended_test": "unknown", "explanation": "Please select an outcome variable."}
            
        is_outcome_num = pd.api.types.is_numeric_dtype(df[outcome_col])
        is_group_num = pd.api.types.is_numeric_dtype(df[group_col]) if group_col and group_col in df.columns else False

        if is_outcome_num and (not group_col or variables.get("test_value") is not None):
            return {
                "test_type": "one_sample_t",
                "test_name": "One-Sample t-Test",
                "explanation": f"Recommended for comparing a single continuous variable ({outcome_col}) against a reference benchmark mean.",
                "assumptions": ["Outcome is continuous", "Data points are independent", "Distribution is approximately normal"],
                "alternatives": ["Wilcoxon Signed-Rank Test (non-parametric)"]
            }

        if is_outcome_num and not is_group_num and group_col:
            n_groups = df[group_col].nunique(dropna=True)
            if n_groups == 2:
                return {
                    "test_type": "welch_t",
                    "test_name": "Welch's Independent Samples t-Test",
                    "explanation": f"Recommended for comparing means of '{outcome_col}' across 2 groups of '{group_col}'. Welch's variant is robust to unequal variances.",
                    "assumptions": ["Continuous outcome", "Independent observations between groups", "Approximate normality in each group"],
                    "alternatives": ["Student's t-test (assumes equal variances)", "Mann-Whitney U Test (non-parametric alternative)"]
                }
            elif n_groups >= 3:
                return {
                    "test_type": "one_way_anova",
                    "test_name": "One-Way ANOVA",
                    "explanation": f"Recommended for testing whether the average '{outcome_col}' differs across {n_groups} groups in '{group_col}'.",
                    "assumptions": ["Continuous outcome", "Independence of observations", "Normality within each group", "Homogeneity of variance (Levene's test)"],
                    "alternatives": ["Kruskal-Wallis Test (non-parametric for 3+ groups)"]
                }

        if is_outcome_num and is_group_num:
            return {
                "test_type": "pearson_corr",
                "test_name": "Pearson Correlation Significance Test",
                "explanation": f"Recommended for testing linear association between two continuous variables ('{outcome_col}' and '{group_col}').",
                "assumptions": ["Both variables continuous", "Linear relationship", "Bivariate normality"],
                "alternatives": ["Spearman Rank Correlation (monotonic non-linear or ordinal data)", "Linear Regression (predictive modeling)"]
            }

        if not is_outcome_num and not is_group_num:
            return {
                "test_type": "chi_square",
                "test_name": "Chi-Square Test of Independence",
                "explanation": f"Recommended for testing whether an association exists between two categorical variables ('{outcome_col}' and '{group_col}').",
                "assumptions": ["Categorical variables", "Independent observations", "Expected frequency >= 5 in majority of cells"],
                "alternatives": ["Fisher's Exact Test (recommended if expected cell counts are < 5 in a 2x2 table)"]
            }

        return {
            "test_type": "welch_t",
            "test_name": "Welch's t-Test",
            "explanation": "Standard default comparison test.",
            "assumptions": ["Independent observations"],
            "alternatives": ["Mann-Whitney U"]
        }

    @staticmethod
    def run_test(
        dataset_id: str,
        test_type: str,
        research_question: str,
        h0: str,
        h1: str,
        variables: Dict[str, Any],
        alpha: float = 0.05,
        alternative: str = "two-sided"
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        test_id = str(uuid.uuid4())

        alt_param = "two-sided" if alternative in ["two-sided", "two_sided"] else alternative

        assumptions: List[Dict[str, Any]] = []
        visualization_data: Optional[Dict[str, Any]] = None
        group_summaries: Optional[List[Dict[str, Any]]] = None

        # -------------------------------------------------------------
        # A. ONE-SAMPLE T-TEST
        # -------------------------------------------------------------
        if test_type == "one_sample_t":
            col = variables["outcome"]
            test_val = float(variables.get("test_value", 0.0))
            data = pd.to_numeric(df[col], errors="coerce").dropna().values
            n = len(data)
            
            res = stats.ttest_1samp(data, popmean=test_val, alternative=alt_param)
            t_stat = float(res.statistic)
            p_val = float(res.pvalue)
            df_val = n - 1
            sample_mean = float(np.mean(data))
            sample_std = float(np.std(data, ddof=1))
            
            # Effect size: Cohen's d = (M - μ0) / s
            cohens_d = (sample_mean - test_val) / max(sample_std, 1e-9)
            
            # 95% Confidence Interval for mean
            se = sample_std / np.sqrt(n)
            crit = stats.t.ppf(1 - alpha/2, df=df_val)
            ci = {"lower": round(sample_mean - crit * se, 4), "upper": round(sample_mean + crit * se, 4)}

            assumptions.append(assumption_service.check_normality(data, name=col))
            test_name = "One-Sample t-Test"
            sample_sizes = {"total_n": n}

            group_summaries = [{
                "group": col,
                "n": n,
                "mean": round(sample_mean, 4),
                "std": round(sample_std, 4),
                "test_value": test_val
            }]

        # -------------------------------------------------------------
        # B. TWO INDEPENDENT GROUPS (WELCH, IND T, MANN-WHITNEY)
        # -------------------------------------------------------------
        elif test_type in ["welch_t", "ind_t", "mann_whitney"]:
            val_col = variables["outcome"]
            grp_col = variables["group"]
            group_a_label = str(variables.get("group_a"))
            group_b_label = str(variables.get("group_b"))

            sub_df = df[[val_col, grp_col]].dropna()
            data_a = pd.to_numeric(sub_df[sub_df[grp_col].astype(str) == group_a_label][val_col], errors="coerce").dropna().values
            data_b = pd.to_numeric(sub_df[sub_df[grp_col].astype(str) == group_b_label][val_col], errors="coerce").dropna().values

            na, nb = len(data_a), len(data_b)
            if na < 2 or nb < 2:
                raise ValueError(f"Insufficient data in groups ({group_a_label}: n={na}, {group_b_label}: n={nb}). Minimum 2 required.")

            mean_a, mean_b = float(np.mean(data_a)), float(np.mean(data_b))
            std_a, std_b = float(np.std(data_a, ddof=1)), float(np.std(data_b, ddof=1))
            var_a, var_b = std_a ** 2, std_b ** 2

            # Pooled standard deviation & Cohen's d
            pooled_std = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / max(na + nb - 2, 1))
            cohens_d = (mean_a - mean_b) / max(pooled_std, 1e-9)
            # Hedges' g correction
            hedges_g = cohens_d * (1 - (3 / (4 * (na + nb) - 9)))

            # Assumptions
            assumptions.append(assumption_service.check_normality(data_a, name=f"{val_col} ({group_a_label})"))
            assumptions.append(assumption_service.check_normality(data_b, name=f"{val_col} ({group_b_label})"))
            assumptions.append(assumption_service.check_variance_homogeneity([data_a, data_b], [group_a_label, group_b_label]))

            if test_type == "welch_t":
                test_name = "Welch's Independent Samples t-Test (Unequal Variances)"
                res = stats.ttest_ind(data_a, data_b, equal_var=False, alternative=alt_param)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)
                # Welch–Satterthwaite degrees of freedom
                df_val = float(((var_a/na + var_b/nb)**2) / max(((var_a/na)**2)/(na-1) + ((var_b/nb)**2)/(nb-1), 1e-9))
                se_diff = np.sqrt(var_a/na + var_b/nb)
                crit = stats.t.ppf(1 - alpha/2, df=df_val)
                ci = {"lower": round((mean_a - mean_b) - crit * se_diff, 4), "upper": round((mean_a - mean_b) + crit * se_diff, 4)}

            elif test_type == "ind_t":
                test_name = "Student's Independent Samples t-Test (Equal Variances)"
                res = stats.ttest_ind(data_a, data_b, equal_var=True, alternative=alt_param)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)
                df_val = na + nb - 2
                se_diff = pooled_std * np.sqrt(1/na + 1/nb)
                crit = stats.t.ppf(1 - alpha/2, df=df_val)
                ci = {"lower": round((mean_a - mean_b) - crit * se_diff, 4), "upper": round((mean_a - mean_b) + crit * se_diff, 4)}

            elif test_type == "mann_whitney":
                test_name = "Mann-Whitney U Test (Non-Parametric)"
                res = stats.mannwhitneyu(data_a, data_b, alternative=alt_param)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)
                df_val = None
                # Rank-biserial correlation as effect size
                rank_biserial = 1 - (2 * t_stat) / (na * nb)
                cohens_d = rank_biserial  # Stored in effect size
                ci = None

            sample_sizes = {group_a_label: na, group_b_label: nb}
            group_summaries = [
                {"group": group_a_label, "n": na, "mean": round(mean_a, 4), "std": round(std_a, 4), "median": round(float(np.median(data_a)), 4)},
                {"group": group_b_label, "n": nb, "mean": round(mean_b, 4), "std": round(std_b, 4), "median": round(float(np.median(data_b)), 4)}
            ]

        # -------------------------------------------------------------
        # C. THREE OR MORE GROUPS (ONE-WAY ANOVA / KRUSKAL-WALLIS)
        # -------------------------------------------------------------
        elif test_type in ["one_way_anova", "kruskal_wallis"]:
            val_col = variables["outcome"]
            grp_col = variables["group"]
            sub_df = df[[val_col, grp_col]].dropna()
            
            groups_dict = {}
            for grp_val, grp_data in sub_df.groupby(grp_col):
                clean_arr = pd.to_numeric(grp_data[val_col], errors="coerce").dropna().values
                if len(clean_arr) >= 2:
                    groups_dict[str(grp_val)] = clean_arr

            if len(groups_dict) < 3:
                raise ValueError("ANOVA and Kruskal-Wallis require at least 3 distinct groups with >= 2 observations.")

            group_arrays = list(groups_dict.values())
            total_n = sum(len(g) for g in group_arrays)
            k = len(group_arrays)

            # Check homogeneity of variance
            assumptions.append(assumption_service.check_variance_homogeneity(group_arrays, list(groups_dict.keys())))

            if test_type == "one_way_anova":
                test_name = "One-Way Analysis of Variance (ANOVA)"
                res = stats.f_oneway(*group_arrays)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)
                df_val = f"({k - 1}, {total_n - k})"
                
                # Eta-squared = SS_between / SS_total
                grand_mean = np.mean(np.concatenate(group_arrays))
                ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in group_arrays)
                ss_total = sum(np.sum((g - grand_mean)**2) for g in group_arrays)
                eta_squared = float(ss_between / max(ss_total, 1e-9))
                cohens_d = eta_squared
                ci = None
            else:
                test_name = "Kruskal-Wallis H-Test (Non-Parametric ANOVA)"
                res = stats.kruskal(*group_arrays)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)
                df_val = k - 1
                # Epsilon-squared effect size for Kruskal-Wallis: H / ( (n^2 - 1)/(n + 1) ) = (H*(n+1))/(n^2 - 1)
                eps_sq = (t_stat * (total_n + 1)) / max(total_n**2 - 1, 1e-9)
                cohens_d = float(eps_sq)
                ci = None

            sample_sizes = {grp: len(arr) for grp, arr in groups_dict.items()}
            group_summaries = [
                {"group": grp, "n": len(arr), "mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr, ddof=1)), 4), "median": round(float(np.median(arr)), 4)}
                for grp, arr in groups_dict.items()
            ]

        # -------------------------------------------------------------
        # D. CATEGORICAL (CHI-SQUARE & FISHER'S EXACT)
        # -------------------------------------------------------------
        elif test_type in ["chi_square", "fisher_exact"]:
            c1 = variables["variable_1"]
            c2 = variables["variable_2"]
            sub_df = df[[c1, c2]].dropna()
            
            contingency = pd.crosstab(sub_df[c1], sub_df[c2])
            n_obs = int(contingency.values.sum())
            
            assumptions.append(assumption_service.check_chi_square_expected_frequencies(contingency.values))

            if test_type == "fisher_exact":
                test_name = "Fisher's Exact Test"
                if contingency.shape != (2, 2):
                    raise ValueError("Fisher's exact test in SciPy requires a 2x2 contingency table.")
                odds_ratio, p = stats.fisher_exact(contingency.values, alternative=alt_param)
                t_stat = float(odds_ratio)
                p_val = float(p)
                df_val = None
                cohens_d = float(odds_ratio)
                ci = None
            else:
                test_name = "Chi-Square Test of Independence"
                chi2_res = stats.chi2_contingency(contingency.values)
                t_stat = float(chi2_res.statistic)
                p_val = float(chi2_res.pvalue)
                df_val = int(chi2_res.dof)
                
                # Cramer's V = sqrt(chi2 / (n * min(r-1, c-1)))
                r_dim, c_dim = contingency.shape
                min_dim = min(r_dim - 1, c_dim - 1)
                cramers_v = np.sqrt(t_stat / max(n_obs * min_dim, 1e-9))
                cohens_d = float(cramers_v)
                ci = None

            sample_sizes = {"total_observations": n_obs}

        # -------------------------------------------------------------
        # E. CORRELATION SIGNIFICANCE (PEARSON & SPEARMAN)
        # -------------------------------------------------------------
        elif test_type in ["pearson_corr", "spearman_corr"]:
            c1 = variables["variable_x"]
            c2 = variables["variable_y"]
            sub_df = df[[c1, c2]].dropna()
            x = pd.to_numeric(sub_df[c1], errors="coerce").dropna().values
            y = pd.to_numeric(sub_df[c2], errors="coerce").dropna().values
            n = min(len(x), len(y))
            x, y = x[:n], y[:n]

            assumptions.append(assumption_service.check_normality(x, name=c1))
            assumptions.append(assumption_service.check_normality(y, name=c2))

            if test_type == "pearson_corr":
                test_name = "Pearson Correlation Significance Test"
                res = stats.pearsonr(x, y)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)
                df_val = n - 2
                cohens_d = t_stat
                # Fisher z-transformation for 95% CI of r
                z = np.arctanh(t_stat)
                se_z = 1 / np.sqrt(n - 3)
                crit = stats.norm.ppf(1 - alpha/2)
                ci = {"lower": round(float(np.tanh(z - crit * se_z)), 4), "upper": round(float(np.tanh(z + crit * se_z)), 4)}
            else:
                test_name = "Spearman Rank Correlation Significance Test"
                res = stats.spearmanr(x, y)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)
                df_val = n - 2
                cohens_d = t_stat
                ci = None

            sample_sizes = {"pairs_n": n}

        # -------------------------------------------------------------
        # F. LINEAR REGRESSION COEFFICIENT TEST
        # -------------------------------------------------------------
        elif test_type == "linear_regression":
            x_col = variables["variable_x"]
            y_col = variables["variable_y"]
            sub_df = df[[x_col, y_col]].dropna()
            
            x = pd.to_numeric(sub_df[x_col], errors="coerce")
            y = pd.to_numeric(sub_df[y_col], errors="coerce")
            valid = ~(x.isna() | y.isna())
            x, y = x[valid], y[valid]
            
            X_with_const = sm.add_constant(x)
            model = sm.OLS(y, X_with_const).fit()
            
            test_name = "Linear Regression Model Test"
            t_stat = float(model.tvalues.iloc[1])
            p_val = float(model.pvalues.iloc[1])
            df_val = int(model.df_resid)
            cohens_d = float(model.rsquared)  # R^2 as effect size
            
            conf_int = model.conf_int(alpha=alpha).iloc[1]
            ci = {"lower": round(float(conf_int.iloc[0]), 4), "upper": round(float(conf_int.iloc[1]), 4)}
            sample_sizes = {"n_observations": len(y)}

        else:
            raise ValueError(f"Unsupported hypothesis test type '{test_type}'")

        # -------------------------------------------------------------
        # DECISION & CONCLUSIONS
        # -------------------------------------------------------------
        reject_h0 = p_val < alpha
        decision = "Reject H0" if reject_h0 else "Fail to reject H0"

        # Determine effect size name and magnitude
        if test_type in ["welch_t", "ind_t"]:
            eff_name = "Cohen's d"
            eff_val = round(abs(cohens_d), 4)
            if eff_val < 0.2: eff_mag = "Negligible"
            elif eff_val < 0.5: eff_mag = "Small"
            elif eff_val < 0.8: eff_mag = "Medium"
            else: eff_mag = "Large"
        elif test_type == "one_way_anova":
            eff_name = "Eta-squared (η²)"
            eff_val = round(abs(cohens_d), 4)
            if eff_val < 0.01: eff_mag = "Small"
            elif eff_val < 0.06: eff_mag = "Medium"
            else: eff_mag = "Large"
        elif test_type == "chi_square":
            eff_name = "Cramer's V"
            eff_val = round(abs(cohens_d), 4)
            if eff_val < 0.1: eff_mag = "Small"
            elif eff_val < 0.3: eff_mag = "Medium"
            else: eff_mag = "Large"
        elif test_type in ["pearson_corr", "spearman_corr"]:
            eff_name = "Correlation Coefficient (r)"
            eff_val = round(cohens_d, 4)
            abs_r = abs(eff_val)
            if abs_r < 0.3: eff_mag = "Weak"
            elif abs_r < 0.7: eff_mag = "Moderate"
            else: eff_mag = "Strong"
        elif test_type == "linear_regression":
            eff_name = "R-squared (R²)"
            eff_val = round(cohens_d, 4)
            eff_mag = "Variance Explained"
        else:
            eff_name = "Effect Size"
            eff_val = round(abs(cohens_d), 4) if cohens_d is not None else None
            eff_mag = "Calculated"

        # Statistical conclusion
        p_str = f"p = {p_val:.5f}" if p_val >= 0.0001 else "p < 0.0001"
        if reject_h0:
            stat_conclusion = f"At the α = {alpha} significance level, we reject the null hypothesis (test statistic = {t_stat:.4f}, {p_str}). There is statistically significant evidence supporting the alternative hypothesis."
            plain_conclusion = f"The observed difference/relationship is real and statistically significant (it is very unlikely to have occurred by random sampling variation alone). Effect magnitude is {eff_mag.lower()}."
        else:
            stat_conclusion = f"At the α = {alpha} significance level, we fail to reject the null hypothesis (test statistic = {t_stat:.4f}, {p_str} >= {alpha}). There is insufficient evidence to conclude an effect exists."
            plain_conclusion = f"We do not find sufficient statistical evidence to claim a true difference or relationship. The observed pattern could easily be due to random chance."

        result = {
            "test_id": test_id,
            "test_type": test_type,
            "test_name": test_name,
            "research_question": research_question,
            "h0": h0,
            "h1": h1,
            "alpha": alpha,
            "test_statistic": round(t_stat, 4),
            "p_value": round(p_val, 6),
            "degrees_of_freedom": df_val,
            "sample_sizes": sample_sizes,
            "decision": decision,
            "statistical_conclusion": stat_conclusion,
            "plain_language_conclusion": plain_conclusion,
            "effect_size_name": eff_name,
            "effect_size_value": eff_val,
            "effect_size_magnitude": eff_mag,
            "confidence_interval": ci,
            "assumptions": assumptions,
            "group_summaries": group_summaries
        }

        # Store in session
        session.hypothesis_results[test_id] = result
        return result

    @staticmethod
    def adjust_multiple_testing(p_values: List[float], test_names: List[str], method: str = "bonferroni", alpha: float = 0.05) -> Dict[str, Any]:
        """
        Adjust p-values for multiple comparisons:
        Methods: 'bonferroni', 'holm', 'fdr_bh' (Benjamini-Hochberg)
        """
        method_code = "bonferroni" if method == "bonferroni" else ("holm" if method == "holm" else "fdr_bh")
        reject, pvals_corrected, _, _ = multipletests(p_values, alpha=alpha, method=method_code)
        
        results = []
        for i in range(len(p_values)):
            results.append({
                "test_name": test_names[i] if i < len(test_names) else f"Test {i+1}",
                "original_p_value": round(p_values[i], 5),
                "adjusted_p_value": round(float(pvals_corrected[i]), 5),
                "significant_before": p_values[i] < alpha,
                "significant_after": bool(reject[i]),
                "decision": "Reject H0" if reject[i] else "Fail to reject H0"
            })

        return {
            "method": method,
            "alpha": alpha,
            "results": results
        }

hypothesis_service = HypothesisService()
