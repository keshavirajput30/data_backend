import pytest
import io
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services.import_service import import_service
from app.services.dataset_service import dataset_service
from app.services.cleaning_service import cleaning_service
from app.services.hypothesis_service import hypothesis_service
from app.services.ml_training_service import ml_training_service
from app.services.report_service import report_service

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_load_sample_dataset():
    session = import_service.load_sample_dataset("sales_performance")
    assert session is not None
    assert session.dataset_id is not None
    
    overview = dataset_service.get_overview(session.dataset_id)
    assert overview["row_count"] == 500
    assert overview["column_count"] >= 10
    assert len(overview["columns"]) >= 10

def test_dataset_preview_pagination():
    session = import_service.load_sample_dataset("customer_churn")
    res = dataset_service.get_preview(session.dataset_id, page=1, page_size=15)
    assert res["page"] == 1
    assert len(res["rows"]) == 15
    assert res["total_rows"] == 600

def test_cleaning_imputation_and_undo():
    # Create test df with missing values
    df = pd.DataFrame({
        "A": [1.0, 2.0, np.nan, 4.0, 5.0],
        "B": ["x", "y", "x", np.nan, "y"]
    })
    session = dataset_service.get_session_or_404(
        import_service.import_dataset(df.to_csv(index=False).encode(), "test.csv").dataset_id
    )
    
    # Impute A with mean (3.0)
    res = cleaning_service.clean_missing_values(session.dataset_id, action="impute", columns=["A"], strategy="mean")
    assert res["success"] is True
    assert session.active_df["A"].isna().sum() == 0
    assert session.active_df["A"].iloc[2] == 3.0

    # Undo
    undo_res = cleaning_service.undo(session.dataset_id)
    assert undo_res["success"] is True
    assert session.active_df["A"].isna().sum() == 1

def test_cleaning_outliers():
    # Create series with clear outlier
    df = pd.DataFrame({"val": [10.0, 11.0, 12.0, 10.5, 11.2, 10.8, 100.0]})
    session = dataset_service.get_session_or_404(
        import_service.import_dataset(df.to_csv(index=False).encode(), "outlier.csv").dataset_id
    )
    res = cleaning_service.clean_outliers(session.dataset_id, column="val", method="iqr", threshold=1.5, action="cap")
    assert res["success"] is True
    # Outlier 100 should be capped
    assert session.active_df["val"].max() < 100.0

def test_welch_t_test():
    # Two groups with clear difference
    np.random.seed(42)
    g1 = np.random.normal(100, 10, 40)
    g2 = np.random.normal(120, 15, 40)
    df = pd.DataFrame({
        "Score": np.concatenate([g1, g2]),
        "Group": ["Control"] * 40 + ["Treatment"] * 40
    })
    session = import_service.import_dataset(df.to_csv(index=False).encode(), "ttest.csv")
    
    result = hypothesis_service.run_test(
        dataset_id=session.dataset_id,
        test_type="welch_t",
        research_question="Does treatment increase score?",
        h0="Control mean == Treatment mean",
        h1="Control mean != Treatment mean",
        variables={"outcome": "Score", "group": "Group", "group_a": "Control", "group_b": "Treatment"},
        alpha=0.05
    )
    assert result["decision"] == "Reject H0"
    assert result["p_value"] < 0.001
    assert result["effect_size_name"] == "Cohen's d"
    assert result["effect_size_value"] > 0.8  # Large effect

def test_one_way_anova():
    np.random.seed(42)
    g1 = np.random.normal(50, 5, 30)
    g2 = np.random.normal(60, 5, 30)
    g3 = np.random.normal(70, 5, 30)
    df = pd.DataFrame({
        "Val": np.concatenate([g1, g2, g3]),
        "Cat": ["A"]*30 + ["B"]*30 + ["C"]*30
    })
    session = import_service.import_dataset(df.to_csv(index=False).encode(), "anova.csv")
    result = hypothesis_service.run_test(
        dataset_id=session.dataset_id,
        test_type="one_way_anova",
        research_question="Difference across A, B, C?",
        h0="All means equal",
        h1="At least one mean differs",
        variables={"outcome": "Val", "group": "Cat"},
        alpha=0.05
    )
    assert result["decision"] == "Reject H0"
    assert result["p_value"] < 0.001

def test_multiple_testing_correction():
    p_vals = [0.001, 0.04, 0.045, 0.20, 0.80]
    names = ["T1", "T2", "T3", "T4", "T5"]
    res = hypothesis_service.adjust_multiple_testing(p_vals, names, method="bonferroni", alpha=0.05)
    assert len(res["results"]) == 5
    # T1 remains significant (0.001 * 5 = 0.005 < 0.05)
    assert res["results"][0]["significant_after"] is True
    # T2 with unadjusted 0.04 becomes non-significant (0.04 * 5 = 0.20 >= 0.05)
    assert res["results"][1]["significant_after"] is False

def test_machine_learning_classification():
    session = import_service.load_sample_dataset("customer_churn")
    train_config = {
        "problem_type": "classification",
        "target_column": "Churn",
        "feature_columns": ["TenureMonths", "MonthlyCharges", "ContractType", "NumSupportTickets"],
        "model_name": "random_forest",
        "test_size": 0.2,
        "random_seed": 42,
        "use_cv": True,
        "cv_folds": 3
    }
    result = ml_training_service.train_and_evaluate(session.dataset_id, train_config)
    assert result["problem_type"] == "classification"
    assert result["accuracy"] is not None
    assert result["f1_score"] is not None
    assert result["confusion_matrix"] is not None
    assert len(result["feature_importance"]) > 0

def test_machine_learning_regression():
    session = import_service.load_sample_dataset("student_performance")
    train_config = {
        "problem_type": "regression",
        "target_column": "MathScore",
        "feature_columns": ["StudyHoursPerWeek", "AttendanceRate", "TestPreparationCourse"],
        "model_name": "linear_regression",
        "test_size": 0.2,
        "random_seed": 42,
        "use_cv": True,
        "cv_folds": 3
    }
    result = ml_training_service.train_and_evaluate(session.dataset_id, train_config)
    assert result["problem_type"] == "regression"
    assert result["r2_score"] is not None
    assert result["rmse"] is not None
    assert result["residual_stats"] is not None

def test_pdf_report_generation():
    session = import_service.load_sample_dataset("sales_performance")
    pdf_bytes = report_service.generate_eda_pdf(session.dataset_id)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF")
