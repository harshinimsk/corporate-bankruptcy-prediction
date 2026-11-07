
"""Global and per-company explanation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def global_feature_importance(model, feature_names, limit=15) -> pd.DataFrame:
    """Return feature importance or absolute coefficients."""
    estimator = model.named_steps.get("model", model)

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_)
        if values.ndim == 2:
            values = values[0]
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    return (
        pd.DataFrame({"Feature": list(feature_names), "Importance": values})
        .sort_values("Importance", ascending=False)
        .head(limit)
    )



def shap_local_explanation(model, X, row_index=0, limit=10):
    """Generate a local SHAP explanation for the selected company."""
    import numpy as np
    import pandas as pd
    import shap

    estimator = model.named_steps.get("model", model)
    imputer = model.named_steps.get("imputer")

    # Prepare data using the same imputer as the trained pipeline.
    X_ready = X.copy()

    if imputer is not None:
        X_ready = pd.DataFrame(
            imputer.transform(X_ready),
            columns=X.columns,
            index=X.index,
        )

    company = X_ready.iloc[[row_index]]

    # Logistic Regression needs a linear explainer;
    # tree models use a tree explainer.
    if hasattr(estimator, "coef_"):
        background = X_ready

        explainer = shap.LinearExplainer(
            estimator,
            background,
        )
    elif hasattr(estimator, "feature_importances_"):
        explainer = shap.TreeExplainer(estimator)
    else:
        raise ValueError(
            f"SHAP explanation is not configured for "
            f"{type(estimator).__name__}."
        )

    result = explainer(company)
    values = result.values

    # Support binary-class SHAP output formats.
    values = np.asarray(values)

    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[0, :, 1]
        else:
            values = values[0, :, 0]
    elif values.ndim == 2:
        values = values[0]
    else:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    explanation = pd.DataFrame({
        "Feature": X_ready.columns,
        "SHAP_Value": values,
        "Company_Value": X_ready.iloc[row_index].to_numpy(),
    })

    explanation["Direction"] = np.where(
        explanation["SHAP_Value"] > 0,
        "Pushes prediction toward bankruptcy",
        "Pushes prediction away from bankruptcy",
    )

    explanation = (
        explanation
        .assign(
            Absolute_SHAP=lambda df: df["SHAP_Value"].abs()
        )
        .sort_values("Absolute_SHAP", ascending=False)
        .head(limit)
        .drop(columns="Absolute_SHAP")
        .reset_index(drop=True)
    )

    return explanation
