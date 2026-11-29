import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from app.services.dataset_service import dataset_service
from app.utils.data_types import classify_column

class ModelSelectionService:
    @staticmethod
    def recommend_problem(dataset_id: str, target_column: Optional[str] = None) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        
        # Detect candidate target column if none provided
        candidate_target = target_column
        if not candidate_target:
            # Look for common target names or binary/categorical columns
            target_candidates = ["churn", "target", "label", "result", "passed", "attrition", "status", "examresult", "totalamount", "salary"]
            for c in df.columns:
                if any(t in c.lower() for t in target_candidates):
                    candidate_target = c
                    break
            if not candidate_target:
                # pick last column
                candidate_target = df.columns[-1]

        # Analyze target column
        target_series = df[candidate_target]
        unique_targets = target_series.nunique(dropna=True)
        is_numeric = pd.api.types.is_numeric_dtype(target_series)
        
        if unique_targets == 2:
            problem_type = "binary_classification"
            explanation = f"Target variable '{candidate_target}' contains 2 unique classes. Recommended for Binary Classification."
        elif not is_numeric or (unique_targets <= 15 and is_numeric and unique_targets > 2):
            problem_type = "multiclass_classification"
            explanation = f"Target variable '{candidate_target}' contains {unique_targets} discrete categories. Recommended for Multiclass Classification."
        else:
            problem_type = "regression"
            explanation = f"Target variable '{candidate_target}' is continuous with {unique_targets} distinct numeric values. Recommended for Regression."

        # Detect potential ID columns & target leakage
        id_columns = []
        leakage_columns = []
        suggested_features = []
        
        for c in df.columns:
            if c == candidate_target:
                continue
            
            c_type = classify_column(df[c])
            if c_type == "id" or ("id" in c.lower() and df[c].nunique() > 0.8 * len(df)):
                id_columns.append(c)
                continue
            
            # Check high correlation if both are numeric (potential leakage)
            if is_numeric and pd.api.types.is_numeric_dtype(df[c]):
                paired = df[[c, candidate_target]].dropna()
                if len(paired) > 10:
                    corr = abs(paired[c].corr(paired[candidate_target]))
                    if corr > 0.98:
                        leakage_columns.append(c)
                        continue

            suggested_features.append(c)

        return {
            "problem_type": problem_type,
            "recommended_target": candidate_target,
            "target_type": "continuous" if problem_type == "regression" else "discrete",
            "suggested_features": suggested_features,
            "potential_id_columns": id_columns,
            "potential_leakage_columns": leakage_columns,
            "explanation": explanation
        }

    @staticmethod
    def get_model_options(problem_type: str) -> List[Dict[str, Any]]:
        if "classification" in problem_type.lower():
            return [
                {
                    "id": "random_forest",
                    "name": "Random Forest Classifier",
                    "problem_type": "classification",
                    "strengths": "High accuracy, robust to non-linear relations, handles mixed feature types well, resistant to overfitting.",
                    "limitations": "Slightly slower training on massive datasets, less interpretable than single decision trees.",
                    "suitable_when": "General purpose classification with tabular features.",
                    "complexity": "medium",
                    "is_recommended": True
                },
                {
                    "id": "gradient_boosting",
                    "name": "Gradient Boosting Classifier",
                    "problem_type": "classification",
                    "strengths": "State-of-the-art performance on structured tabular data, sequentially minimizes errors.",
                    "limitations": "Sensitive to outliers and extreme hyperparameter tuning.",
                    "suitable_when": "Competitive tabular benchmarks where predictive power is top priority.",
                    "complexity": "high",
                    "is_recommended": False
                },
                {
                    "id": "logistic_regression",
                    "name": "Logistic Regression",
                    "problem_type": "classification",
                    "strengths": "Fast, highly interpretable odds ratios/coefficients, well-calibrated probabilities.",
                    "limitations": "Assumes linear relationship between log-odds and features.",
                    "suitable_when": "Baseline model, high interpretability required (e.g. credit, clinical).",
                    "complexity": "low",
                    "is_recommended": False
                },
                {
                    "id": "decision_tree",
                    "name": "Decision Tree Classifier",
                    "problem_type": "classification",
                    "strengths": "Completely transparent decision rules, no feature scaling needed.",
                    "limitations": "Prone to high variance and overfitting if depth is unconstrained.",
                    "suitable_when": "Simple rule-based explanation is critical.",
                    "complexity": "low",
                    "is_recommended": False
                },
                {
                    "id": "svm",
                    "name": "Support Vector Machine (SVC)",
                    "problem_type": "classification",
                    "strengths": "Effective in high-dimensional spaces, kernel tricks for non-linear boundaries.",
                    "limitations": "Computationally intensive for large sample sizes, requires scaled features.",
                    "suitable_when": "Small to medium sized datasets with clear margins.",
                    "complexity": "medium",
                    "is_recommended": False
                },
                {
                    "id": "knn",
                    "name": "K-Nearest Neighbors (KNN)",
                    "problem_type": "classification",
                    "strengths": "Non-parametric, intuitive instance-based learning.",
                    "limitations": "Slow prediction on large datasets, degrades with high dimensionality (curse of dimensionality).",
                    "suitable_when": "Low dimensional datasets with local clustering patterns.",
                    "complexity": "low",
                    "is_recommended": False
                },
                {
                    "id": "naive_bayes",
                    "name": "Gaussian Naive Bayes",
                    "problem_type": "classification",
                    "strengths": "Extremely fast, works well even with minimal training data.",
                    "limitations": "Strong independence assumption between features.",
                    "suitable_when": "Fast baseline or high-dimensional text/indicator features.",
                    "complexity": "low",
                    "is_recommended": False
                }
            ]
        elif "regression" in problem_type.lower():
            return [
                {
                    "id": "random_forest_reg",
                    "name": "Random Forest Regressor",
                    "problem_type": "regression",
                    "strengths": "Captures non-linear relationships, robust to outliers, minimal hyperparameter tuning needed.",
                    "limitations": "Cannot extrapolate outside the training feature range.",
                    "suitable_when": "Complex non-linear tabular regression.",
                    "complexity": "medium",
                    "is_recommended": True
                },
                {
                    "id": "gradient_boosting_reg",
                    "name": "Gradient Boosting Regressor",
                    "problem_type": "regression",
                    "strengths": "Often the top performer on tabular numerical prediction.",
                    "limitations": "More prone to overfitting if learning rate or tree count is poorly configured.",
                    "suitable_when": "Maximum regression accuracy desired.",
                    "complexity": "high",
                    "is_recommended": False
                },
                {
                    "id": "linear_regression",
                    "name": "Linear Regression (OLS)",
                    "problem_type": "regression",
                    "strengths": "Clear direct feature coefficients, exact analytic solution, very fast.",
                    "limitations": "Fails to capture interactions or non-linear curves without manual feature engineering.",
                    "suitable_when": "Linear trends, econometric and interpretability benchmarks.",
                    "complexity": "low",
                    "is_recommended": False
                },
                {
                    "id": "ridge",
                    "name": "Ridge Regression (L2 Regularization)",
                    "problem_type": "regression",
                    "strengths": "Mitigates multicollinearity, prevents exploding coefficients.",
                    "limitations": "Retains all features (does not do sparse feature selection).",
                    "suitable_when": "Collinear features present.",
                    "complexity": "low",
                    "is_recommended": False
                },
                {
                    "id": "lasso",
                    "name": "Lasso Regression (L1 Regularization)",
                    "problem_type": "regression",
                    "strengths": "Automatic feature selection by driving uninformative coefficients to exactly zero.",
                    "limitations": "Arbitrarily selects one feature among highly correlated groups.",
                    "suitable_when": "Sparse modeling and automated feature pruning.",
                    "complexity": "low",
                    "is_recommended": False
                },
                {
                    "id": "decision_tree_reg",
                    "name": "Decision Tree Regressor",
                    "problem_type": "regression",
                    "strengths": "Intuitive step-wise piecewise linear prediction rules.",
                    "limitations": "Step-function outputs, sensitive to variance.",
                    "suitable_when": "Quick visual tree explanation.",
                    "complexity": "low",
                    "is_recommended": False
                }
            ]
        elif "clustering" in problem_type.lower():
            return [
                {
                    "id": "kmeans",
                    "name": "K-Means Clustering",
                    "problem_type": "clustering",
                    "strengths": "Fast, scales to large datasets, clear geometric cluster centroids.",
                    "limitations": "Assumes spherical clusters, requires specifying k ahead of time.",
                    "suitable_when": "Customer segmentation, general clustering.",
                    "complexity": "low",
                    "is_recommended": True
                },
                {
                    "id": "dbscan",
                    "name": "DBSCAN (Density-Based Clustering)",
                    "problem_type": "clustering",
                    "strengths": "Discovers arbitrary non-spherical shapes, automatically identifies noise/outliers.",
                    "limitations": "Sensitive to epsilon and min_samples parameters, struggles with varying densities.",
                    "suitable_when": "Spatial data, detecting outlier clusters.",
                    "complexity": "medium",
                    "is_recommended": False
                }
            ]
        return []

model_selection_service = ModelSelectionService()
