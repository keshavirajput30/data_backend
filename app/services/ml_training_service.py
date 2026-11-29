import time
import uuid
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    classification_report, roc_auc_score, roc_curve,
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, davies_bouldin_score
)
from sklearn.inspection import permutation_importance

# Classification models
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Regression models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

# Clustering models
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

from app.services.dataset_service import dataset_service
from app.utils.data_types import sanitize_dict, sanitize_value, df_to_records

class MLTrainingService:
    @staticmethod
    def _build_preprocessor(
        X_df: pd.DataFrame,
        numerical_scaler: str = "standard",
        categorical_encoder: str = "onehot"
    ) -> Tuple[ColumnTransformer, List[str], List[str]]:
        num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in X_df.columns if c not in num_cols]

        transformers = []

        # Numerical pipeline
        if num_cols:
            scaler = StandardScaler() if numerical_scaler == "standard" else (MinMaxScaler() if numerical_scaler == "minmax" else "passthrough")
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler)
            ])
            transformers.append(("num", num_pipe, num_cols))

        # Categorical pipeline
        if cat_cols:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False) if categorical_encoder == "onehot" else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder)
            ])
            transformers.append(("cat", cat_pipe, cat_cols))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        return preprocessor, num_cols, cat_cols

    @staticmethod
    def _instantiate_model(model_name: str, problem_type: str, params: Optional[Dict[str, Any]] = None, random_state: int = 42):
        params = params or {}
        
        # Classification
        if "classification" in problem_type.lower():
            if model_name in ["random_forest", "rf"]:
                return RandomForestClassifier(n_estimators=params.get("n_estimators", 100), max_depth=params.get("max_depth", None), random_state=random_state)
            elif model_name in ["gradient_boosting", "gb"]:
                return GradientBoostingClassifier(n_estimators=params.get("n_estimators", 100), learning_rate=params.get("learning_rate", 0.1), max_depth=params.get("max_depth", 3), random_state=random_state)
            elif model_name in ["logistic_regression", "lr"]:
                return LogisticRegression(C=params.get("C", 1.0), max_iter=1000, random_state=random_state)
            elif model_name in ["decision_tree", "dt"]:
                return DecisionTreeClassifier(max_depth=params.get("max_depth", None), random_state=random_state)
            elif model_name in ["svm", "svc"]:
                return SVC(probability=True, C=params.get("C", 1.0), kernel=params.get("kernel", "rbf"), random_state=random_state)
            elif model_name in ["knn"]:
                return KNeighborsClassifier(n_neighbors=params.get("n_neighbors", 5))
            elif model_name in ["naive_bayes", "nb"]:
                return GaussianNB()
            else:
                return RandomForestClassifier(n_estimators=100, random_state=random_state)

        # Regression
        elif "regression" in problem_type.lower():
            if model_name in ["random_forest_reg", "rf_reg"]:
                return RandomForestRegressor(n_estimators=params.get("n_estimators", 100), max_depth=params.get("max_depth", None), random_state=random_state)
            elif model_name in ["gradient_boosting_reg", "gb_reg"]:
                return GradientBoostingRegressor(n_estimators=params.get("n_estimators", 100), learning_rate=params.get("learning_rate", 0.1), random_state=random_state)
            elif model_name in ["linear_regression", "ols"]:
                return LinearRegression()
            elif model_name in ["ridge"]:
                return Ridge(alpha=params.get("alpha", 1.0), random_state=random_state)
            elif model_name in ["lasso"]:
                return Lasso(alpha=params.get("alpha", 1.0), random_state=random_state)
            elif model_name in ["elastic_net"]:
                return ElasticNet(alpha=params.get("alpha", 1.0), l1_ratio=params.get("l1_ratio", 0.5), random_state=random_state)
            elif model_name in ["decision_tree_reg"]:
                return DecisionTreeRegressor(max_depth=params.get("max_depth", None), random_state=random_state)
            elif model_name in ["knn_reg"]:
                return KNeighborsRegressor(n_neighbors=params.get("n_neighbors", 5))
            else:
                return RandomForestRegressor(n_estimators=100, random_state=random_state)

        # Clustering
        elif "clustering" in problem_type.lower():
            if model_name in ["kmeans"]:
                return KMeans(n_clusters=params.get("n_clusters", 3), random_state=random_state, n_init=10)
            elif model_name in ["dbscan"]:
                return DBSCAN(eps=params.get("eps", 0.5), min_samples=params.get("min_samples", 5))
            elif model_name in ["agglomerative"]:
                return AgglomerativeClustering(n_clusters=params.get("n_clusters", 3))
            else:
                return KMeans(n_clusters=3, random_state=random_state)

        raise ValueError(f"Unsupported problem type: {problem_type}")

    @staticmethod
    def train_and_evaluate(
        dataset_id: str,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()

        problem_type = config.get("problem_type", "classification")
        target_col = config.get("target_column")
        feature_cols = config.get("feature_columns", [])
        model_name = config.get("model_name", "random_forest")
        params = config.get("hyperparameters", {})
        test_size = float(config.get("test_size", 0.2))
        random_seed = int(config.get("random_seed", 42))
        use_cv = bool(config.get("use_cv", True))
        cv_folds = int(config.get("cv_folds", 5))
        scaler_type = config.get("numerical_scaler", "standard")
        encoder_type = config.get("categorical_encoder", "onehot")

        # Validate columns
        valid_features = [c for c in feature_cols if c in df.columns and c != target_col]
        if not valid_features:
            raise ValueError("At least one valid feature column must be selected.")

        model_id = str(uuid.uuid4())
        start_time = time.time()

        # -------------------------------------------------------------
        # CLUSTERING
        # -------------------------------------------------------------
        if "clustering" in problem_type.lower():
            X_df = df[valid_features]
            preprocessor, num_cols, cat_cols = MLTrainingService._build_preprocessor(X_df, scaler_type, encoder_type)
            X_trans = preprocessor.fit_transform(X_df)
            
            clusterer = MLTrainingService._instantiate_model(model_name, problem_type, params, random_seed)
            labels = clusterer.fit_predict(X_trans)
            elapsed = time.time() - start_time

            unique_labels = set(labels)
            # Silhouette requires at least 2 distinct clusters and not all noise (-1)
            valid_clusters = [l for l in unique_labels if l != -1]
            if len(valid_clusters) >= 2:
                sil_score = round(float(silhouette_score(X_trans, labels)), 4)
                db_score = round(float(davies_bouldin_score(X_trans, labels)), 4)
            else:
                sil_score = None
                db_score = None

            cluster_counts = {f"Cluster {l}": int((labels == l).sum()) for l in sorted(unique_labels)}

            result = {
                "model_id": model_id,
                "model_name": model_name,
                "problem_type": "clustering",
                "training_time_seconds": round(elapsed, 3),
                "silhouette": sil_score,
                "davies_bouldin": db_score,
                "cluster_counts": cluster_counts
            }
            session.models[model_id] = {"model": clusterer, "preprocessor": preprocessor, "config": config, "results": result}
            return result

        # -------------------------------------------------------------
        # SUPERVISED: CLASSIFICATION OR REGRESSION
        # -------------------------------------------------------------
        if not target_col or target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found.")

        # Drop rows where target is missing
        clean_df = df.dropna(subset=[target_col]).copy()
        X_df = clean_df[valid_features]
        y_series = clean_df[target_col]

        # Train/test split with stratification for classification if reasonable
        stratify_target = None
        if "classification" in problem_type.lower():
            val_counts = y_series.value_counts()
            if (val_counts >= 2).all():
                stratify_target = y_series

        X_train, X_test, y_train, y_test = train_test_split(
            X_df, y_series,
            test_size=test_size,
            random_state=random_seed,
            stratify=stratify_target
        )

        preprocessor, num_cols, cat_cols = MLTrainingService._build_preprocessor(X_train, scaler_type, encoder_type)
        base_estimator = MLTrainingService._instantiate_model(model_name, problem_type, params, random_seed)
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", base_estimator)
        ])

        # Cross-validation on training data only
        cv_scores = []
        cv_mean = None
        cv_std = None
        if use_cv and len(X_train) >= cv_folds * 2:
            scoring = "f1_weighted" if "classification" in problem_type.lower() else "r2"
            cv_obj = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed) if "classification" in problem_type.lower() else KFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
            try:
                cv_res = cross_val_score(pipeline, X_train, y_train, cv=cv_obj, scoring=scoring)
                cv_scores = [round(float(s), 4) for s in cv_res]
                cv_mean = round(float(np.mean(cv_res)), 4)
                cv_std = round(float(np.std(cv_res)), 4)
            except Exception:
                pass

        # Fit on training data ONLY
        pipeline.fit(X_train, y_train)
        elapsed = time.time() - start_time

        # Predictions on test data
        y_pred = pipeline.predict(X_test)
        
        # Test predictions preview (sample 10)
        pred_preview = []
        test_sample_idx = min(10, len(y_test))
        for i in range(test_sample_idx):
            pred_preview.append({
                "actual": sanitize_value(y_test.iloc[i]),
                "predicted": sanitize_value(y_pred[i]),
                "features": {col: sanitize_value(X_test.iloc[i][col]) for col in valid_features[:4]}
            })

        # Feature importance extraction
        feature_importance_list = []
        try:
            fitted_model = pipeline.named_steps["model"]
            fitted_prep = pipeline.named_steps["preprocessor"]
            feature_names = []
            if hasattr(fitted_prep, "get_feature_names_out"):
                feature_names = [f.split("__")[-1] for f in fitted_prep.get_feature_names_out()]
            else:
                feature_names = valid_features

            if hasattr(fitted_model, "feature_importances_"):
                raw_fi = fitted_model.feature_importances_
                for name, score in zip(feature_names, raw_fi):
                    feature_importance_list.append({"feature": name, "importance": round(float(score), 4)})
            elif hasattr(fitted_model, "coef_"):
                raw_coef = fitted_model.coef_
                # If multiclass, take mean absolute coef
                if raw_coef.ndim > 1:
                    raw_coef = np.mean(np.abs(raw_coef), axis=0)
                else:
                    raw_coef = np.abs(raw_coef)
                for name, score in zip(feature_names, raw_coef):
                    feature_importance_list.append({"feature": name, "importance": round(float(score), 4)})
            
            feature_importance_list.sort(key=lambda x: x["importance"], reverse=True)
            feature_importance_list = feature_importance_list[:15]
        except Exception:
            pass

        # -------------------------------------------------------------
        # CLASSIFICATION EVALUATION METRICS
        # -------------------------------------------------------------
        if "classification" in problem_type.lower():
            acc = round(float(accuracy_score(y_test, y_pred)), 4)
            prec = round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4)
            rec = round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4)
            f1 = round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4)
            
            # Confusion matrix
            labels_list = sorted([str(l) for l in np.unique(np.concatenate([y_test.astype(str), pd.Series(y_pred).astype(str)]))])
            cm = confusion_matrix(y_test.astype(str), pd.Series(y_pred).astype(str), labels=labels_list)
            cm_list = [[int(cell) for cell in row] for row in cm]

            # Classification report dict
            clf_rep = classification_report(y_test.astype(str), pd.Series(y_pred).astype(str), output_dict=True, zero_division=0)
            
            # ROC AUC if probabilities available
            roc_auc_val = None
            if hasattr(pipeline, "predict_proba"):
                try:
                    probs = pipeline.predict_proba(X_test)
                    if len(labels_list) == 2:
                        roc_auc_val = round(float(roc_auc_score(y_test, probs[:, 1])), 4)
                    else:
                        roc_auc_val = round(float(roc_auc_score(y_test, probs, multi_class="ovr")), 4)
                except Exception:
                    pass

            result = {
                "model_id": model_id,
                "model_name": model_name,
                "problem_type": "classification",
                "target_column": target_col,
                "training_time_seconds": round(elapsed, 3),
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "roc_auc": roc_auc_val,
                "confusion_matrix": cm_list,
                "class_labels": labels_list,
                "classification_report": sanitize_dict(clf_rep),
                "cv_scores": cv_scores,
                "cv_mean_score": cv_mean,
                "cv_std_score": cv_std,
                "feature_importance": feature_importance_list,
                "predictions_preview": pred_preview
            }

        # -------------------------------------------------------------
        # REGRESSION EVALUATION METRICS
        # -------------------------------------------------------------
        else:
            y_test_num = pd.to_numeric(y_test, errors="coerce").values
            y_pred_num = pd.to_numeric(pd.Series(y_pred), errors="coerce").values
            
            mae = round(float(mean_absolute_error(y_test_num, y_pred_num)), 4)
            mse = round(float(mean_squared_error(y_test_num, y_pred_num)), 4)
            rmse = round(float(np.sqrt(mse)), 4)
            r2 = round(float(r2_score(y_test_num, y_pred_num)), 4)
            
            # Adjusted R^2: 1 - [(1-R2)*(n-1)/(n-k-1)]
            n = len(y_test_num)
            k = len(valid_features)
            adj_r2 = round(1 - ((1 - r2) * (n - 1) / max(n - k - 1, 1)), 4)

            # Residual analysis
            residuals = y_test_num - y_pred_num
            res_stats = {
                "mean_residual": round(float(np.mean(residuals)), 4),
                "std_residual": round(float(np.std(residuals)), 4),
                "max_residual": round(float(np.max(np.abs(residuals))), 4)
            }

            res_plot = []
            for i in range(min(50, len(y_test_num))):
                res_plot.append({
                    "actual": round(float(y_test_num[i]), 2),
                    "predicted": round(float(y_pred_num[i]), 2),
                    "residual": round(float(residuals[i]), 2)
                })

            result = {
                "model_id": model_id,
                "model_name": model_name,
                "problem_type": "regression",
                "target_column": target_col,
                "training_time_seconds": round(elapsed, 3),
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "r2_score": r2,
                "adjusted_r2": adj_r2,
                "residual_stats": res_stats,
                "residuals_plot_data": res_plot,
                "cv_scores": cv_scores,
                "cv_mean_score": cv_mean,
                "cv_std_score": cv_std,
                "feature_importance": feature_importance_list,
                "predictions_preview": pred_preview
            }

        session.models[model_id] = {
            "model": pipeline,
            "config": config,
            "results": result
        }
        return result

    @staticmethod
    def compare_models(dataset_id: str, model_ids: List[str], ranking_metric: str = "f1_score") -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        models_data = []

        for mid in model_ids:
            if mid in session.models:
                res = session.models[mid]["results"]
                score = res.get(ranking_metric) or res.get("cv_mean_score") or 0.0
                models_data.append({
                    "model_id": mid,
                    "model_name": res["model_name"],
                    "problem_type": res["problem_type"],
                    "training_time": res.get("training_time_seconds", 0.0),
                    "score": round(float(score), 4) if score is not None else 0.0,
                    "cv_mean": res.get("cv_mean_score"),
                    "metrics": {
                        "accuracy": res.get("accuracy"),
                        "f1_score": res.get("f1_score"),
                        "roc_auc": res.get("roc_auc"),
                        "r2_score": res.get("r2_score"),
                        "rmse": res.get("rmse"),
                        "mae": res.get("mae")
                    }
                })

        # Sort: higher is better for f1, accuracy, roc_auc, r2; lower is better for rmse, mae
        higher_is_better = ranking_metric not in ["rmse", "mae", "mse"]
        models_data.sort(key=lambda x: x["score"], reverse=higher_is_better)

        return {
            "ranking_metric": ranking_metric,
            "ranked_models": models_data
        }

ml_training_service = MLTrainingService()
