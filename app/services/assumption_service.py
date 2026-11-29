import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, List

class AssumptionService:
    @staticmethod
    def check_normality(data: np.ndarray, name: str = "Variable") -> Dict[str, Any]:
        """
        Check normality assumption using Shapiro-Wilk (n <= 5000) or D'Agostino-Pearson,
        plus skewness and kurtosis diagnostics.
        """
        clean = data[~np.isnan(data)]
        n = len(clean)
        
        if n < 4:
            return {
                "name": f"Normality of {name}",
                "status": "not_assessed",
                "test_used": "Sample size too small (n < 4)",
                "statistic": None,
                "p_value": None,
                "interpretation": "Insufficient observations to assess distributional normality.",
                "recommendation": "Collect more data before relying on parametric tests."
            }
        
        skew = float(stats.skew(clean))
        kurt = float(stats.kurtosis(clean))
        
        if n <= 5000:
            stat, p = stats.shapiro(clean)
            test_name = "Shapiro-Wilk Test"
        else:
            stat, p = stats.normaltest(clean)
            test_name = "D'Agostino-Pearson Omnibus Test"
            
        p_val = round(float(p), 5)
        stat_val = round(float(stat), 4)

        # In large datasets (n > 200), p-value often rejects H0 even with minor departures.
        # So we also consider skewness (-1.5 to 1.5) and kurtosis (-2 to 2).
        if n > 200:
            if abs(skew) < 1.0 and abs(kurt) < 2.0:
                status = "passed"
                interp = f"Sample is large (n={n}) with acceptable skewness ({round(skew, 2)}) and kurtosis ({round(kurt, 2)}). Central Limit Theorem supports normality."
            elif abs(skew) < 1.5:
                status = "warning"
                interp = f"Moderate skewness ({round(skew, 2)}). Parametric t-tests remain fairly robust due to CLT (n={n})."
            else:
                status = "failed"
                interp = f"Marked skewness ({round(skew, 2)}) and kurtosis ({round(kurt, 2)}). Distribution deviates notably from normal."
        else:
            if p_val >= 0.05:
                status = "passed"
                interp = f"Data shows no statistically significant deviation from a normal distribution (p = {p_val} >= 0.05)."
            elif p_val >= 0.01:
                status = "warning"
                interp = f"Mild evidence of non-normality (p = {p_val}). Welch's t-test or non-parametric alternatives may be considered."
            else:
                status = "failed"
                interp = f"Significant deviation from normality (p = {p_val} < 0.01). Non-parametric test recommended."

        return {
            "name": f"Normality of {name}",
            "status": status,
            "test_used": test_name,
            "statistic": stat_val,
            "p_value": p_val,
            "interpretation": interp,
            "recommendation": "Use non-parametric test (e.g. Mann-Whitney U, Kruskal-Wallis) if sample is small and strongly skewed."
        }

    @staticmethod
    def check_variance_homogeneity(groups: List[np.ndarray], group_names: List[str]) -> Dict[str, Any]:
        """
        Check equality of variances across 2 or more groups using Levene's test.
        """
        clean_groups = [g[~np.isnan(g)] for g in groups if len(g[~np.isnan(g)]) >= 2]
        if len(clean_groups) < 2:
            return {
                "name": "Homogeneity of Variances",
                "status": "not_assessed",
                "test_used": "Levene's Test",
                "statistic": None,
                "p_value": None,
                "interpretation": "At least 2 groups with >= 2 observations required.",
                "recommendation": None
            }
        
        stat, p = stats.levene(*clean_groups, center="median")
        p_val = round(float(p), 5)
        stat_val = round(float(stat), 4)

        var_ratios = [float(np.var(g, ddof=1)) for g in clean_groups]
        max_var = max(var_ratios)
        min_var = max(min(var_ratios), 1e-9)
        var_ratio = round(max_var / min_var, 2)

        if p_val >= 0.05:
            status = "passed"
            interp = f"Equal variances assumption holds (Levene's statistic = {stat_val}, p = {p_val} >= 0.05, max/min variance ratio = {var_ratio})."
            rec = "Standard Student's t-test or standard ANOVA is appropriate."
        else:
            status = "failed"
            interp = f"Variances differ significantly between groups (Levene's p = {p_val} < 0.05, variance ratio = {var_ratio})."
            rec = "Use Welch's t-test or Welch ANOVA, which do not assume equal variances."

        return {
            "name": "Homogeneity of Variances",
            "status": status,
            "test_used": "Levene's Test (Brown-Forsythe median center)",
            "statistic": stat_val,
            "p_value": p_val,
            "interpretation": interp,
            "recommendation": rec
        }

    @staticmethod
    def check_chi_square_expected_frequencies(contingency_table: np.ndarray) -> Dict[str, Any]:
        """
        Check Chi-Square expected frequencies assumption (>= 80% of cells have expected frequency >= 5, all >= 1).
        """
        res = stats.chi2_contingency(contingency_table)
        expected = res.expected_freq
        
        total_cells = expected.size
        small_cells = (expected < 5).sum()
        pct_small = round((small_cells / total_cells) * 100, 1)
        min_expected = round(float(expected.min()), 2)

        if small_cells == 0:
            status = "passed"
            interp = f"All {total_cells} cells have expected counts >= 5. Minimum expected count is {min_expected}."
            rec = "Chi-Square asymptotic approximation is reliable."
        elif pct_small <= 20 and min_expected >= 1:
            status = "warning"
            interp = f"{small_cells} of {total_cells} cells ({pct_small}%) have expected count < 5. Minimum expected is {min_expected}."
            rec = "Chi-Square is acceptable, but Fisher's exact test is safer for 2x2 tables."
        else:
            status = "failed"
            interp = f"{pct_small}% of cells have expected counts < 5 (minimum = {min_expected}). Violates Cochran's criterion."
            rec = "Use Fisher's exact test (for 2x2 tables) or collapse categories."

        return {
            "name": "Expected Cell Frequencies (Cochran's Rule)",
            "status": status,
            "test_used": "Contingency Table Expected Frequencies",
            "statistic": float(min_expected),
            "p_value": None,
            "interpretation": interp,
            "recommendation": rec
        }

assumption_service = AssumptionService()
