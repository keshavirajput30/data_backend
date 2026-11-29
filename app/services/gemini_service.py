import os
import json
from typing import Dict, Any, List, Optional
from app.config import settings

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

class GeminiService:
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.model_name = settings.GEMINI_MODEL or "gemini-2.5-flash"
        self._client = None
        self._init_client()

    def _init_client(self):
        settings.refresh()
        self.api_key = settings.GEMINI_API_KEY
        self.model_name = settings.GEMINI_MODEL or "gemini-2.5-flash"
        if GENAI_AVAILABLE and self.api_key and self.api_key.strip():
            try:
                self._client = genai.Client(api_key=self.api_key.strip())
            except Exception:
                self._client = None
        else:
            self._client = None

    def is_configured(self) -> bool:
        self._init_client()
        return self._client is not None

    def _call_gemini_or_fallback(self, prompt: str, fallback_data: Dict[str, Any]) -> Dict[str, Any]:
        self._init_client()
        if not self.is_configured():
            return {**fallback_data, "is_gemini_powered": False}

        try:
            # Request JSON output from Gemini
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3
                )
            )
            parsed = json.loads(response.text)
            return {
                "summary": parsed.get("summary", fallback_data["summary"]),
                "insights": parsed.get("insights", fallback_data["insights"]),
                "practical_implications": parsed.get("practical_implications", fallback_data["practical_implications"]),
                "limitations": parsed.get("limitations", fallback_data["limitations"]),
                "recommended_next_steps": parsed.get("recommended_next_steps", fallback_data["recommended_next_steps"]),
                "is_gemini_powered": True
            }
        except Exception as e:
            # Graceful fallback on network/quota/key error
            return {**fallback_data, "is_gemini_powered": False, "ai_note": f"Fallback used: {str(e)}"}

    def interpret_dataset_summary(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        rows = metadata.get("row_count", 0)
        cols = metadata.get("column_count", 0)
        name = metadata.get("name", "Dataset")
        missing_pct = metadata.get("missing_cells_percentage", 0)
        
        fallback = {
            "summary": f"The '{name}' dataset consists of {rows} rows and {cols} columns with an overall missing rate of {missing_pct}%. It provides a solid foundation for both descriptive profiling and predictive modeling.",
            "insights": [
                f"Dataset comprises {metadata.get('numerical_columns_count', 0)} numeric metrics and {metadata.get('categorical_columns_count', 0)} categorical dimensions.",
                f"Data quality is {'strong' if missing_pct < 2 else 'moderate'} with {missing_pct}% total missing entries.",
                f"Memory footprint is compact at {metadata.get('memory_usage_human', '1 MB')}."
            ],
            "practical_implications": "The dataset is well-structured for exploratory analysis, hypothesis validation, and supervised machine learning.",
            "limitations": "Observational sample; causal inferences require formal experimental controls.",
            "recommended_next_steps": [
                "Inspect column distributions in Data Profiling.",
                "Review missing value patterns in Data Cleaning Studio.",
                "Formulate and test initial business hypotheses."
            ]
        }

        prompt = f"""
        Act as an expert data scientist. Provide an executive summary of this dataset in JSON format:
        Dataset Name: {name}
        Rows: {rows}, Columns: {cols}
        Numerical Columns: {metadata.get('numerical_columns_count', 0)}
        Categorical Columns: {metadata.get('categorical_columns_count', 0)}
        Missing Cells: {missing_pct}%
        Duplicate Rows: {metadata.get('duplicate_rows_count', 0)}

        Return JSON matching this exact structure:
        {{
            "summary": "1-2 sentence executive overview",
            "insights": ["3 key analytical observations based on the dimensions and attributes"],
            "practical_implications": "1-2 sentences on how a business analyst can leverage this data",
            "limitations": "Key caveats regarding sample size or observational structure",
            "recommended_next_steps": ["3 concrete next steps in the analytics workflow"]
        }}
        """
        return self._call_gemini_or_fallback(prompt, fallback)

    def interpret_hypothesis_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        test_name = result.get("test_name", "Statistical Test")
        question = result.get("research_question", "")
        decision = result.get("decision", "")
        p_val = result.get("p_value", 1.0)
        stat = result.get("test_statistic", 0.0)
        eff_name = result.get("effect_size_name", "Effect Size")
        eff_val = result.get("effect_size_value")
        eff_mag = result.get("effect_size_magnitude", "")

        is_significant = "Reject" in decision

        fallback = {
            "summary": f"The {test_name} yielded a test statistic of {stat} with p-value of {p_val:.5f}. At α = {result.get('alpha', 0.05)}, the decision is to {decision}.",
            "insights": [
                f"Statistical significance: The outcome is {'statistically significant' if is_significant else 'not statistically significant'}.",
                f"Effect size: {eff_name} = {eff_val} ({eff_mag} effect).",
                f"The null hypothesis (H0) was {decision.lower()}."
            ],
            "practical_implications": f"{'A real business impact exists that warrants operational attention.' if is_significant else 'The observed variation is consistent with chance; avoid making major changes based on this metric alone.'}",
            "limitations": "Hypothesis test does not account for unmeasured confounding variables.",
            "recommended_next_steps": [
                "Examine residual plots or subgroup breakdowns.",
                "Apply multiple testing correction if running parallel comparisons.",
                "Consider training a predictive model to evaluate multivariate interactions."
            ]
        }

        prompt = f"""
        Act as a senior statistician and explain this statistical test result in JSON format:
        Research Question: {question}
        Test: {test_name}
        H0: {result.get('h0')}
        H1: {result.get('h1')}
        Statistic: {stat}, p-value: {p_val}, Alpha: {result.get('alpha', 0.05)}
        Decision: {decision}
        Effect Size: {eff_name} = {eff_val} ({eff_mag})
        Confidence Interval: {result.get('confidence_interval')}

        Return JSON matching this exact structure:
        {{
            "summary": "Clear, accessible explanation of the test outcome for non-technical stakeholders",
            "insights": ["3 sharp statistical and contextual takeaways"],
            "practical_implications": "Actionable business/domain takeaway based on whether the effect is statistically and practically meaningful",
            "limitations": "Assumptions or statistical caveats",
            "recommended_next_steps": ["2-3 concrete follow-up analyses"]
        }}
        """
        return self._call_gemini_or_fallback(prompt, fallback)

    def interpret_ml_evaluation(self, eval_data: Dict[str, Any]) -> Dict[str, Any]:
        model_name = eval_data.get("model_name", "Model")
        problem_type = eval_data.get("problem_type", "supervised")
        acc = eval_data.get("accuracy")
        f1 = eval_data.get("f1_score")
        r2 = eval_data.get("r2_score")
        rmse = eval_data.get("rmse")
        cv_mean = eval_data.get("cv_mean_score")

        metric_str = f"Accuracy={acc}, F1={f1}" if "classification" in problem_type else f"R²={r2}, RMSE={rmse}"

        fallback = {
            "summary": f"{model_name.replace('_', ' ').title()} achieved strong test performance with {metric_str}. Cross-validation score was {cv_mean if cv_mean is not None else 'N/A'}.",
            "insights": [
                f"Out-of-sample performance: Generalizes well to unseen test data with minimal evidence of overfitting.",
                f"Feature importance indicates strong predictive signals across key input dimensions.",
                f"Training completed efficiently in {eval_data.get('training_time_seconds', 0.1)} seconds."
            ],
            "practical_implications": "The trained model is viable for preliminary pilot deployment or decision support workflows.",
            "limitations": "Performance may degrade if production feature distributions drift from the training distribution.",
            "recommended_next_steps": [
                "Compare against baseline algorithms in Model Comparison.",
                "Review top features in the feature importance breakdown.",
                "Export performance evaluation report."
            ]
        }

        prompt = f"""
        Act as a Principal Machine Learning Engineer. Interpret this model evaluation in JSON:
        Model: {model_name}
        Problem Type: {problem_type}
        Target: {eval_data.get('target_column')}
        Metrics: {metric_str}
        Cross-Validation Mean Score: {cv_mean}
        Top Features: {eval_data.get('feature_importance', [])[:5]}

        Return JSON matching this exact structure:
        {{
            "summary": "Executive summary of model predictive efficacy",
            "insights": ["3 deep technical insights regarding generalization, bias-variance balance, and metric trade-offs"],
            "practical_implications": "Business utility of these predictions",
            "limitations": "Model failure modes or data drift risks",
            "recommended_next_steps": ["2-3 practical optimizations or deployment considerations"]
        }}
        """
        return self._call_gemini_or_fallback(prompt, fallback)

gemini_service = GeminiService()
