from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class HypothesisSuggestion(BaseModel):
    id: str
    research_question: str
    h0: str
    h1: str
    test_type: str
    test_name: str
    variables: Dict[str, str]
    rationale: str
    assumptions_summary: List[str]

class AssumptionDiagnostic(BaseModel):
    name: str
    status: str  # 'passed', 'warning', 'failed', 'not_assessed'
    test_used: str
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    interpretation: str
    recommendation: Optional[str] = None

class RunTestRequest(BaseModel):
    test_type: str  # 'one_sample_t', 'ind_t', 'welch_t', 'mann_whitney', 'paired_t', 'wilcoxon', 'one_way_anova', 'kruskal_wallis', 'chi_square', 'fisher_exact', 'pearson_corr', 'spearman_corr', 'linear_regression'
    research_question: str
    h0: str
    h1: str
    variables: Dict[str, Any]  # e.g. {'outcome': 'TotalAmount', 'group': 'Region', 'group_a': 'North', 'group_b': 'South', 'test_value': 500}
    alpha: float = 0.05
    alternative: str = "two-sided"  # 'two-sided', 'greater', 'less'

class TestResultResponse(BaseModel):
    test_id: str
    test_type: str
    test_name: str
    research_question: str
    h0: str
    h1: str
    alpha: float
    test_statistic: float
    p_value: float
    degrees_of_freedom: Optional[Any] = None
    sample_sizes: Dict[str, int]
    decision: str  # 'Reject H0' or 'Fail to reject H0'
    statistical_conclusion: str
    plain_language_conclusion: str
    effect_size_name: Optional[str] = None
    effect_size_value: Optional[float] = None
    effect_size_magnitude: Optional[str] = None
    confidence_interval: Optional[Dict[str, float]] = None
    assumptions: List[AssumptionDiagnostic] = []
    visualization_data: Optional[Dict[str, Any]] = None
    group_summaries: Optional[List[Dict[str, Any]]] = None

class MultipleTestingRequest(BaseModel):
    p_values: List[float]
    test_names: List[str]
    method: str = "bonferroni"  # 'bonferroni', 'holm', 'fdr_bh'
    alpha: float = 0.05

class MultipleTestingResponse(BaseModel):
    method: str
    alpha: float
    results: List[Dict[str, Any]]
