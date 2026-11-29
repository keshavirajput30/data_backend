from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class MLProblemRecommendation(BaseModel):
    problem_type: str  # 'binary_classification', 'multiclass_classification', 'regression', 'clustering'
    recommended_target: Optional[str] = None
    target_type: Optional[str] = None
    suggested_features: List[str]
    potential_id_columns: List[str]
    potential_leakage_columns: List[str]
    explanation: str

class MLModelOption(BaseModel):
    id: str
    name: str
    problem_type: str
    strengths: str
    limitations: str
    suitable_when: str
    complexity: str  # 'low', 'medium', 'high'
    is_recommended: bool = False

class TrainModelRequest(BaseModel):
    problem_type: str  # 'classification', 'regression', 'clustering'
    target_column: Optional[str] = None
    feature_columns: List[str]
    model_name: str  # e.g. 'random_forest', 'logistic_regression', 'linear_regression', 'gradient_boosting', 'svm', 'knn', 'kmeans'
    hyperparameters: Optional[Dict[str, Any]] = None
    test_size: float = 0.2
    random_seed: int = 42
    use_cv: bool = True
    cv_folds: int = 5
    numerical_scaler: str = "standard"  # 'standard', 'minmax', 'none'
    categorical_encoder: str = "onehot"  # 'onehot', 'ordinal'

class ModelEvaluationMetrics(BaseModel):
    model_id: str
    model_name: str
    problem_type: str
    target_column: Optional[str] = None
    training_time_seconds: float
    train_score: Optional[float] = None
    test_score: Optional[float] = None
    cv_mean_score: Optional[float] = None
    cv_std_score: Optional[float] = None
    cv_scores: List[float] = []
    
    # Classification metrics
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    roc_auc: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    class_labels: Optional[List[str]] = None
    classification_report: Optional[Dict[str, Any]] = None
    roc_curve: Optional[Dict[str, Any]] = None
    
    # Regression metrics
    mae: Optional[float] = None
    mse: Optional[float] = None
    rmse: Optional[float] = None
    r2_score: Optional[float] = None
    adjusted_r2: Optional[float] = None
    residual_stats: Optional[Dict[str, float]] = None
    residuals_plot_data: Optional[List[Dict[str, Any]]] = None
    
    # Clustering metrics
    silhouette: Optional[float] = None
    davies_bouldin: Optional[float] = None
    cluster_counts: Optional[Dict[str, int]] = None
    
    # Interpretability
    feature_importance: Optional[List[Dict[str, Any]]] = None
    predictions_preview: Optional[List[Dict[str, Any]]] = None

class ModelComparisonRequest(BaseModel):
    model_ids: List[str]
    ranking_metric: str = "f1_score"  # 'f1_score', 'accuracy', 'r2_score', 'rmse'

class ModelComparisonResponse(BaseModel):
    ranking_metric: str
    ranked_models: List[Dict[str, Any]]
