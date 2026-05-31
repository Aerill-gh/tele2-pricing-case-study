from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    category=UserWarning,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telecom_pricing.csv"
FIGURE_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
REPORT_DIR = ROOT / "reports"
NOTEBOOK_DIR = ROOT / "notebooks"

TARGET = "churned_90d"
STANDARD_SUBSCRIBERS = 1_800_000
STANDARD_NOMINAL_PRICE = 249
PRICE_INCREASE = 29
RANDOM_STATE = 42

EXPECTED_COLUMNS = [
    "customer_id",
    "age",
    "tenure_months",
    "region",
    "plan_type",
    "monthly_price_sek",
    "avg_monthly_gb",
    "contract_type",
    "autopay",
    "got_promo_2024",
    TARGET,
]


@dataclass(frozen=True)
class FeatureConfig:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    binary: tuple[str, ...]

    @property
    def all_features(self) -> list[str]:
        return list(self.numeric + self.categorical + self.binary)


FEATURE_CONFIG = FeatureConfig(
    numeric=(
        "age",
        "tenure_months",
        "monthly_price_sek",
        "avg_monthly_gb",
        "price_vs_plan_median",
        "price_vs_standard_nominal",
        "usage_to_allowance",
        "price_x_standard",
        "price_x_monthly_contract",
        "price_x_promo",
        "price_x_new_customer",
        "price_x_standard_high_usage",
    ),
    categorical=("region", "plan_type", "contract_type", "tenure_band", "usage_band"),
    binary=(
        "autopay",
        "got_promo_2024",
        "is_standard",
        "is_monthly_contract",
        "new_customer_flag",
        "standard_high_usage_flag",
        "standard_low_usage_flag",
    ),
)

STANDARD_FEATURE_CONFIG = FeatureConfig(
    numeric=(
        "age",
        "tenure_months",
        "avg_monthly_gb",
        "standard_price_centered_10sek",
        "standard_price_x_monthly_contract",
        "standard_price_x_promo",
        "standard_price_x_new_customer",
        "standard_price_x_low_usage",
        "standard_price_x_high_usage",
    ),
    categorical=("region", "contract_type", "tenure_band", "usage_band"),
    binary=(
        "autopay",
        "got_promo_2024",
        "is_monthly_contract",
        "new_customer_flag",
        "standard_high_usage_flag",
        "standard_low_usage_flag",
    ),
)


def ensure_dirs() -> None:
    for path in [FIGURE_DIR, TABLE_DIR, REPORT_DIR, NOTEBOOK_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TABLE_DIR / f"{name}.csv", index=False)


def save_json(data: dict, name: str) -> None:
    (TABLE_DIR / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def validate_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    schema = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[col].dtype) for col in df.columns],
            "missing": [int(df[col].isna().sum()) for col in df.columns],
            "n_unique": [int(df[col].nunique(dropna=False)) for col in df.columns],
        }
    )
    expected = set(EXPECTED_COLUMNS)
    observed = set(df.columns)
    validation = pd.DataFrame(
        [
            {"check": "row_count", "value": len(df), "passed": len(df) == 20_000},
            {
                "check": "expected_columns_present",
                "value": ", ".join(sorted(expected - observed)) or "all present",
                "passed": expected.issubset(observed),
            },
            {
                "check": "no_unexpected_columns",
                "value": ", ".join(sorted(observed - expected)) or "none",
                "passed": observed.issubset(expected),
            },
            {
                "check": "customer_id_unique",
                "value": int(df["customer_id"].nunique()),
                "passed": df["customer_id"].is_unique,
            },
            {
                "check": "no_duplicate_rows",
                "value": int(df.duplicated().sum()),
                "passed": int(df.duplicated().sum()) == 0,
            },
            {
                "check": "target_binary",
                "value": ", ".join(map(str, sorted(df[TARGET].dropna().unique()))),
                "passed": set(df[TARGET].dropna().unique()) <= {0, 1},
            },
            {
                "check": "age_range_plausible",
                "value": f"{df['age'].min()} to {df['age'].max()}",
                "passed": df["age"].between(18, 100).all(),
            },
            {
                "check": "tenure_non_negative",
                "value": f"{df['tenure_months'].min()} to {df['tenure_months'].max()}",
                "passed": (df["tenure_months"] >= 0).all(),
            },
            {
                "check": "price_positive",
                "value": f"{df['monthly_price_sek'].min()} to {df['monthly_price_sek'].max()}",
                "passed": (df["monthly_price_sek"] > 0).all(),
            },
            {
                "check": "usage_non_negative",
                "value": f"{df['avg_monthly_gb'].min()} to {df['avg_monthly_gb'].max()}",
                "passed": (df["avg_monthly_gb"] >= 0).all(),
            },
        ]
    )
    target = (
        df.groupby("plan_type", observed=True)[TARGET]
        .agg(customers="size", churned="sum", churn_rate="mean")
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )
    return schema, validation, target


def add_features(
    df: pd.DataFrame,
    plan_medians: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    out = df.copy()
    if plan_medians is None:
        plan_medians = out.groupby("plan_type", observed=True)["monthly_price_sek"].median()

    allowance = {"Basic": 10.0, "Standard": 20.0, "Premium": np.nan}
    out["plan_allowance_gb"] = out["plan_type"].map(allowance)
    out["usage_to_allowance"] = (
        out["avg_monthly_gb"] / out["plan_allowance_gb"]
    ).replace([np.inf, -np.inf], np.nan)
    out["usage_to_allowance"] = out["usage_to_allowance"].fillna(0.0)

    out["price_vs_plan_median"] = out["monthly_price_sek"] - out["plan_type"].map(plan_medians)
    out["price_vs_standard_nominal"] = np.where(
        out["plan_type"].eq("Standard"),
        out["monthly_price_sek"] - STANDARD_NOMINAL_PRICE,
        0,
    )

    out["tenure_band"] = pd.cut(
        out["tenure_months"],
        bins=[-0.1, 3, 12, 36, 72, np.inf],
        labels=["0-3m", "4-12m", "13-36m", "37-72m", "73m+"],
    ).astype(str)
    out["usage_band"] = pd.cut(
        out["avg_monthly_gb"],
        bins=[-0.1, 5, 10, 20, 40, np.inf],
        labels=["0-5GB", "5-10GB", "10-20GB", "20-40GB", "40GB+"],
    ).astype(str)

    out["autopay"] = out["autopay"].astype(int)
    out["got_promo_2024"] = out["got_promo_2024"].astype(int)
    out["is_standard"] = out["plan_type"].eq("Standard").astype(int)
    out["is_monthly_contract"] = out["contract_type"].eq("monthly").astype(int)
    out["new_customer_flag"] = out["tenure_months"].le(3).astype(int)
    out["standard_high_usage_flag"] = (
        out["plan_type"].eq("Standard") & out["avg_monthly_gb"].ge(18)
    ).astype(int)
    out["standard_low_usage_flag"] = (
        out["plan_type"].eq("Standard") & out["avg_monthly_gb"].lt(5)
    ).astype(int)

    out["price_x_standard"] = out["monthly_price_sek"] * out["is_standard"]
    out["price_x_monthly_contract"] = out["monthly_price_sek"] * out["is_monthly_contract"]
    out["price_x_promo"] = out["monthly_price_sek"] * out["got_promo_2024"]
    out["price_x_new_customer"] = out["monthly_price_sek"] * out["new_customer_flag"]
    out["price_x_standard_high_usage"] = (
        out["monthly_price_sek"] * out["standard_high_usage_flag"]
    )
    out["standard_price_centered_10sek"] = (
        out["monthly_price_sek"] - STANDARD_NOMINAL_PRICE
    ) / 10.0
    out["standard_price_x_monthly_contract"] = (
        out["standard_price_centered_10sek"] * out["is_monthly_contract"]
    )
    out["standard_price_x_promo"] = (
        out["standard_price_centered_10sek"] * out["got_promo_2024"]
    )
    out["standard_price_x_new_customer"] = (
        out["standard_price_centered_10sek"] * out["new_customer_flag"]
    )
    out["standard_price_x_low_usage"] = (
        out["standard_price_centered_10sek"] * out["standard_low_usage_flag"]
    )
    out["standard_price_x_high_usage"] = (
        out["standard_price_centered_10sek"] * out["standard_high_usage_flag"]
    )
    return out, plan_medians


def churn_table(df: pd.DataFrame, group_cols: list[str], name: str) -> pd.DataFrame:
    table = (
        df.groupby(group_cols, observed=True)[TARGET]
        .agg(customers="size", churned="sum", churn_rate="mean")
        .reset_index()
    )
    save_table(table, name)
    return table


def build_eda_outputs(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    featured, _ = add_features(df)
    standard = featured[featured["plan_type"].eq("Standard")].copy()
    standard["price_band"] = pd.cut(
        standard["monthly_price_sek"],
        bins=[-np.inf, 199, 229, 249, 269, 289, np.inf],
        labels=["<=199", "200-229", "230-249", "250-269", "270-289", "290+"],
    ).astype(str)

    outputs = {
        "churn_by_plan": churn_table(featured, ["plan_type"], "churn_by_plan"),
        "standard_churn_by_price_band": churn_table(
            standard, ["price_band"], "standard_churn_by_price_band"
        ),
        "standard_churn_by_contract": churn_table(
            standard, ["contract_type"], "standard_churn_by_contract"
        ),
        "standard_churn_by_tenure": churn_table(
            standard, ["tenure_band"], "standard_churn_by_tenure"
        ),
        "standard_churn_by_usage": churn_table(
            standard, ["usage_band"], "standard_churn_by_usage"
        ),
        "standard_churn_by_promo": churn_table(
            standard, ["got_promo_2024"], "standard_churn_by_promo"
        ),
        "standard_churn_by_autopay": churn_table(
            standard, ["autopay"], "standard_churn_by_autopay"
        ),
        "standard_churn_by_price_contract": churn_table(
            standard, ["contract_type", "price_band"], "standard_churn_by_price_contract"
        ),
        "standard_churn_by_price_promo": churn_table(
            standard, ["got_promo_2024", "price_band"], "standard_churn_by_price_promo"
        ),
    }

    confounders = (
        standard.groupby(["price_band"], observed=True)
        .agg(
            customers=("customer_id", "size"),
            churn_rate=(TARGET, "mean"),
            avg_tenure=("tenure_months", "mean"),
            monthly_contract_share=("is_monthly_contract", "mean"),
            promo_share=("got_promo_2024", "mean"),
            autopay_share=("autopay", "mean"),
            avg_usage_gb=("avg_monthly_gb", "mean"),
        )
        .reset_index()
    )
    save_table(confounders, "standard_price_band_confounders")
    outputs["standard_price_band_confounders"] = confounders
    make_eda_figures(featured, standard)
    return outputs


def make_eda_figures(df: pd.DataFrame, standard: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    churn_plan = (
        df.groupby("plan_type", observed=True)[TARGET].mean().reset_index()
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=churn_plan, x="plan_type", y=TARGET, ax=ax, color="#3b82f6")
    ax.set_title("Observed 90-day churn by plan")
    ax.set_xlabel("Plan")
    ax.set_ylabel("Churn rate")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "churn_by_plan.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(
        data=df,
        x="monthly_price_sek",
        hue="plan_type",
        bins=35,
        element="step",
        stat="density",
        common_norm=False,
        ax=ax,
    )
    ax.set_title("Monthly price distribution by plan")
    ax.set_xlabel("Monthly price, SEK")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "price_distribution_by_plan.png", dpi=160)
    plt.close(fig)

    price_band = (
        standard.groupby("price_band", observed=True)[TARGET]
        .agg(churn_rate="mean", customers="size")
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.pointplot(data=price_band, x="price_band", y="churn_rate", ax=ax, color="#2563eb")
    ax.set_title("Standard churn by current price band")
    ax.set_xlabel("Current monthly price band, SEK")
    ax.set_ylabel("Observed churn rate")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "standard_churn_by_price_band.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    grouped = (
        standard.groupby(["tenure_band", "contract_type"], observed=True)[TARGET]
        .mean()
        .reset_index()
    )
    sns.barplot(data=grouped, x="tenure_band", y=TARGET, hue="contract_type", ax=ax)
    ax.set_title("Standard churn by tenure and contract")
    ax.set_xlabel("Tenure band")
    ax.set_ylabel("Observed churn rate")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "standard_churn_tenure_contract.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=standard, x="contract_type", y="monthly_price_sek", ax=ax)
    ax.set_title("Standard price varies by contract type")
    ax.set_xlabel("Contract type")
    ax.set_ylabel("Monthly price, SEK")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "standard_price_by_contract.png", dpi=160)
    plt.close(fig)

    conf = standard.groupby("price_band", observed=True).agg(
        monthly_contract_share=("is_monthly_contract", "mean"),
        promo_share=("got_promo_2024", "mean"),
        autopay_share=("autopay", "mean"),
        avg_tenure=("tenure_months", "mean"),
        avg_usage_gb=("avg_monthly_gb", "mean"),
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.heatmap(conf.T, annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_title("Standard price bands are mixed with customer traits")
    ax.set_xlabel("Current monthly price band, SEK")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "standard_price_confounders.png", dpi=160)
    plt.close(fig)


def make_preprocessor(config: FeatureConfig = FEATURE_CONFIG) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, list(config.numeric)),
            ("cat", categorical_pipe, list(config.categorical)),
            ("bin", "passthrough", list(config.binary)),
        ],
        verbose_feature_names_out=False,
    )


def build_models() -> dict[str, Pipeline | DummyClassifier]:
    preprocessor = make_preprocessor()
    return {
        "base_rate": DummyClassifier(strategy="prior"),
        "logistic_interpretable": Pipeline(
            [
                ("preprocess", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=5_000,
                        C=0.4,
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("preprocess", make_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=120,
                        learning_rate=0.05,
                        min_samples_leaf=80,
                        l2_regularization=0.1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("preprocess", make_preprocessor()),
                (
                    "model",
                    LGBMClassifier(
                        objective="binary",
                        n_estimators=140,
                        learning_rate=0.035,
                        num_leaves=15,
                        min_child_samples=160,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_alpha=0.5,
                        reg_lambda=2.0,
                        class_weight=None,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def metric_row(model_name: str, split: str, y_true: pd.Series, proba: np.ndarray) -> dict:
    return {
        "model": model_name,
        "split": split,
        "roc_auc": roc_auc_score(y_true, proba),
        "average_precision": average_precision_score(y_true, proba),
        "log_loss": log_loss(y_true, proba, labels=[0, 1]),
        "brier_score": brier_score_loss(y_true, proba),
    }


def fit_and_evaluate(df: pd.DataFrame) -> tuple[dict[str, Pipeline | DummyClassifier], pd.DataFrame, pd.DataFrame, pd.Series]:
    train_raw, valid_raw = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df[TARGET],
    )
    train, plan_medians = add_features(train_raw)
    valid, _ = add_features(valid_raw, plan_medians=plan_medians)

    X_train = train[FEATURE_CONFIG.all_features]
    y_train = train[TARGET]
    X_valid = valid[FEATURE_CONFIG.all_features]
    y_valid = valid[TARGET]

    models = build_models()
    metric_rows = []
    cv_rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "neg_log_loss": "neg_log_loss",
        "neg_brier_score": "neg_brier_score",
    }

    for name, model in models.items():
        if name != "base_rate":
            cv_result = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                return_train_score=True,
            )
            for idx in range(5):
                cv_rows.append(
                    {
                        "model": name,
                        "fold": idx + 1,
                        "train_roc_auc": cv_result["train_roc_auc"][idx],
                        "valid_roc_auc": cv_result["test_roc_auc"][idx],
                        "train_average_precision": cv_result["train_average_precision"][idx],
                        "valid_average_precision": cv_result["test_average_precision"][idx],
                        "train_log_loss": -cv_result["train_neg_log_loss"][idx],
                        "valid_log_loss": -cv_result["test_neg_log_loss"][idx],
                        "train_brier_score": -cv_result["train_neg_brier_score"][idx],
                        "valid_brier_score": -cv_result["test_neg_brier_score"][idx],
                    }
                )

        model.fit(X_train, y_train)
        train_proba = model.predict_proba(X_train)[:, 1]
        valid_proba = model.predict_proba(X_valid)[:, 1]
        metric_rows.append(metric_row(name, "train", y_train, train_proba))
        metric_rows.append(metric_row(name, "validation", y_valid, valid_proba))

    metrics = pd.DataFrame(metric_rows)
    cv_metrics = pd.DataFrame(cv_rows)
    save_table(metrics, "model_metrics")
    save_table(cv_metrics, "cross_validation_metrics")

    primary = models["logistic_interpretable"]
    valid_preds = valid[["customer_id", TARGET, "plan_type"]].copy()
    valid_preds["predicted_churn"] = primary.predict_proba(X_valid)[:, 1]
    calibration = calibration_table(valid_preds[TARGET], valid_preds["predicted_churn"])
    save_table(calibration, "calibration_logistic_validation")
    make_model_figures(primary, calibration)
    export_logistic_coefficients(primary)
    export_lightgbm_importance(models["lightgbm"])
    return models, metrics, cv_metrics, plan_medians


def fit_standard_price_response_model(df: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    standard_raw = df[df["plan_type"].eq("Standard")].copy()
    train_raw, valid_raw = train_test_split(
        standard_raw,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=standard_raw[TARGET],
    )
    train, plan_medians = add_features(train_raw)
    valid, _ = add_features(valid_raw, plan_medians=plan_medians)

    X_train = train[STANDARD_FEATURE_CONFIG.all_features]
    y_train = train[TARGET]
    X_valid = valid[STANDARD_FEATURE_CONFIG.all_features]
    y_valid = valid[TARGET]

    model = Pipeline(
        [
            ("preprocess", make_preprocessor(STANDARD_FEATURE_CONFIG)),
            (
                "model",
                LogisticRegression(
                    max_iter=5_000,
                    C=0.5,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "neg_log_loss": "neg_log_loss",
        "neg_brier_score": "neg_brier_score",
    }
    cv_result = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=True,
    )
    cv_rows = []
    for idx in range(5):
        cv_rows.append(
            {
                "model": "standard_price_response",
                "fold": idx + 1,
                "train_roc_auc": cv_result["train_roc_auc"][idx],
                "valid_roc_auc": cv_result["test_roc_auc"][idx],
                "train_average_precision": cv_result["train_average_precision"][idx],
                "valid_average_precision": cv_result["test_average_precision"][idx],
                "train_log_loss": -cv_result["train_neg_log_loss"][idx],
                "valid_log_loss": -cv_result["test_neg_log_loss"][idx],
                "train_brier_score": -cv_result["train_neg_brier_score"][idx],
                "valid_brier_score": -cv_result["test_neg_brier_score"][idx],
            }
        )

    model.fit(X_train, y_train)
    metrics = pd.DataFrame(
        [
            metric_row(
                "standard_price_response",
                "train",
                y_train,
                model.predict_proba(X_train)[:, 1],
            ),
            metric_row(
                "standard_price_response",
                "validation",
                y_valid,
                model.predict_proba(X_valid)[:, 1],
            ),
        ]
    )
    cv_metrics = pd.DataFrame(cv_rows)
    save_table(metrics, "standard_price_response_metrics")
    save_table(cv_metrics, "standard_price_response_cv_metrics")

    valid_preds = valid[["customer_id", TARGET, "monthly_price_sek"]].copy()
    valid_preds["predicted_churn"] = model.predict_proba(X_valid)[:, 1]
    valid_preds["price_band"] = pd.cut(
        valid_preds["monthly_price_sek"],
        bins=[-np.inf, 199, 229, 249, 269, 289, np.inf],
        labels=["<=199", "200-229", "230-249", "250-269", "270-289", "290+"],
    ).astype(str)
    calibration = calibration_table(valid_preds[TARGET], valid_preds["predicted_churn"])
    save_table(calibration, "standard_price_response_calibration")
    by_price_band = (
        valid_preds.groupby("price_band", observed=True)
        .agg(
            customers=("customer_id", "size"),
            predicted_churn=("predicted_churn", "mean"),
            actual_churn=(TARGET, "mean"),
        )
        .reset_index()
    )
    save_table(by_price_band, "standard_price_response_calibration_by_price_band")
    return model, metrics, cv_metrics


def standard_model_predict(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    featured, _ = add_features(df)
    return model.predict_proba(featured[STANDARD_FEATURE_CONFIG.all_features])[:, 1]


def standard_marginal_effects(df: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    standard = df[df["plan_type"].eq("Standard")].copy()
    rows = []
    segment_defs = [
        ("all_standard", standard.index == standard.index),
        ("monthly_contract", standard["contract_type"].eq("monthly")),
        ("12mo_contract", standard["contract_type"].eq("12mo")),
        ("24mo_contract", standard["contract_type"].eq("24mo")),
        ("new_customer_0_3m", standard["tenure_months"].le(3)),
        ("tenure_13m_plus", standard["tenure_months"].ge(13)),
        ("promo_2024", standard["got_promo_2024"].eq(1)),
        ("no_promo_2024", standard["got_promo_2024"].eq(0)),
        ("non_autopay", standard["autopay"].eq(0)),
        ("autopay", standard["autopay"].eq(1)),
        ("low_usage_lt5gb", standard["avg_monthly_gb"].lt(5)),
        ("high_usage_ge18gb", standard["avg_monthly_gb"].ge(18)),
    ]
    for segment, mask in segment_defs:
        subset = standard[mask].copy()
        if subset.empty:
            continue
        baseline = standard_model_predict(model, subset)
        for increase in [10, PRICE_INCREASE]:
            scenario = subset.copy()
            scenario["monthly_price_sek"] += increase
            scenario_pred = standard_model_predict(model, scenario)
            uplift = scenario_pred - baseline
            rows.append(
                {
                    "segment": segment,
                    "customers": len(subset),
                    "price_increase_sek": increase,
                    "baseline_churn": baseline.mean(),
                    "scenario_churn": scenario_pred.mean(),
                    "churn_uplift_pp": uplift.mean() * 100,
                    "additional_churners_per_100k": uplift.mean() * 100_000,
                }
            )
    table = pd.DataFrame(rows)
    save_table(table, "standard_price_response_marginal_effects")
    return table


def calibration_table(y_true: pd.Series, proba: pd.Series, bins: int = 10) -> pd.DataFrame:
    tmp = pd.DataFrame({"actual": y_true.to_numpy(), "predicted": proba.to_numpy()})
    tmp["bin"] = pd.qcut(tmp["predicted"], q=bins, duplicates="drop")
    return (
        tmp.groupby("bin", observed=True)
        .agg(customers=("actual", "size"), predicted_churn=("predicted", "mean"), actual_churn=("actual", "mean"))
        .reset_index()
        .assign(bin=lambda x: x["bin"].astype(str))
    )


def make_model_figures(primary: Pipeline, calibration: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(
        calibration["predicted_churn"],
        calibration["actual_churn"],
        marker="o",
        color="#2563eb",
        label="Validation deciles",
    )
    ax.set_title("Logistic model calibration")
    ax.set_xlabel("Predicted churn")
    ax.set_ylabel("Actual churn")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "logistic_calibration.png", dpi=160)
    plt.close(fig)


def export_logistic_coefficients(primary: Pipeline) -> pd.DataFrame:
    preprocessor = primary.named_steps["preprocess"]
    model = primary.named_steps["model"]
    names = preprocessor.get_feature_names_out()
    coefs = pd.DataFrame({"feature": names, "coefficient": model.coef_[0]})
    coefs["abs_coefficient"] = coefs["coefficient"].abs()
    coefs["odds_ratio_per_scaled_unit"] = np.exp(coefs["coefficient"])
    coefs = coefs.sort_values("abs_coefficient", ascending=False)
    save_table(coefs, "logistic_coefficients")

    top = pd.concat([coefs.head(12), coefs.tail(12)]).drop_duplicates("feature")
    fig, ax = plt.subplots(figsize=(8, 7))
    plot_df = top.sort_values("coefficient")
    colors = np.where(plot_df["coefficient"] > 0, "#dc2626", "#2563eb")
    ax.barh(plot_df["feature"], plot_df["coefficient"], color=colors)
    ax.set_title("Largest logistic churn drivers")
    ax.set_xlabel("Coefficient")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "logistic_top_coefficients.png", dpi=160)
    plt.close(fig)
    return coefs


def export_lightgbm_importance(model: Pipeline) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocess"]
    booster = model.named_steps["model"]
    names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame(
        {
            "feature": names,
            "importance_gain": booster.booster_.feature_importance(importance_type="gain"),
            "importance_split": booster.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("importance_gain", ascending=False)
    save_table(importance, "lightgbm_feature_importance")

    top = importance.head(20).sort_values("importance_gain")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top["feature"], top["importance_gain"], color="#16a34a")
    ax.set_title("LightGBM feature importance")
    ax.set_xlabel("Gain importance")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "lightgbm_feature_importance.png", dpi=160)
    plt.close(fig)
    return importance


def simulate_price_increase(
    df: pd.DataFrame,
    primary: Pipeline,
    plan_medians: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deprecated broad-model scenario path.

    The final case study uses `simulate_standard_price_increase` with the
    Standard-only price-response model. This function is kept only for
    reproducibility of earlier review iterations.
    """
    base, _ = add_features(df, plan_medians=plan_medians)
    scenario_raw = df.copy()
    scenario_raw.loc[scenario_raw["plan_type"].eq("Standard"), "monthly_price_sek"] += PRICE_INCREASE
    scenario, _ = add_features(scenario_raw, plan_medians=plan_medians)

    std_mask = df["plan_type"].eq("Standard")
    X_base = base.loc[std_mask, FEATURE_CONFIG.all_features]
    X_scenario = scenario.loc[std_mask, FEATURE_CONFIG.all_features]

    standard = df.loc[std_mask].copy()
    standard["baseline_churn_prob"] = primary.predict_proba(X_base)[:, 1]
    standard["treatment_churn_prob"] = primary.predict_proba(X_scenario)[:, 1]
    standard["churn_uplift"] = standard["treatment_churn_prob"] - standard["baseline_churn_prob"]
    standard["new_price_sek"] = standard["monthly_price_sek"] + PRICE_INCREASE

    max_observed_standard_price = df.loc[std_mask, "monthly_price_sek"].max()
    standard["scenario_above_observed_standard_max"] = (
        standard["new_price_sek"] > max_observed_standard_price
    )

    simulation = scenario_summary(standard)
    sensitivity = sensitivity_summary(standard)
    segments = segment_summary(standard)

    save_table(standard, "standard_customer_simulation")
    save_table(simulation, "price_increase_simulation")
    save_table(sensitivity, "price_increase_sensitivity")
    save_table(segments, "standard_risk_segments")
    make_simulation_figures(standard, simulation, sensitivity)
    return simulation, sensitivity, segments


def expected_revenue(price: pd.Series, churn_prob: pd.Series, horizon_months: float = 12.0) -> pd.Series:
    lost_months_if_90d_churn = max(horizon_months - 1.5, 0.0)
    return price * (horizon_months - churn_prob * lost_months_if_90d_churn)


def scenario_summary(standard: pd.DataFrame) -> pd.DataFrame:
    baseline_annual = expected_revenue(
        standard["monthly_price_sek"], standard["baseline_churn_prob"], horizon_months=12
    )
    treatment_annual = expected_revenue(
        standard["new_price_sek"], standard["treatment_churn_prob"], horizon_months=12
    )
    baseline_90d = expected_revenue(
        standard["monthly_price_sek"], standard["baseline_churn_prob"], horizon_months=3
    )
    treatment_90d = expected_revenue(
        standard["new_price_sek"], standard["treatment_churn_prob"], horizon_months=3
    )
    scale = STANDARD_SUBSCRIBERS / len(standard)
    row = {
        "standard_sample_customers": len(standard),
        "scale_to_subscribers": STANDARD_SUBSCRIBERS,
        "baseline_churn_rate_pred": standard["baseline_churn_prob"].mean(),
        "treatment_churn_rate_pred": standard["treatment_churn_prob"].mean(),
        "churn_uplift_pp": standard["churn_uplift"].mean() * 100,
        "incremental_churn_sample": standard["churn_uplift"].sum(),
        "incremental_churn_scaled": standard["churn_uplift"].sum() * scale,
        "net_90d_revenue_sample_sek": (treatment_90d - baseline_90d).sum(),
        "net_90d_revenue_scaled_sek": (treatment_90d - baseline_90d).sum() * scale,
        "net_annual_revenue_sample_sek": (treatment_annual - baseline_annual).sum(),
        "net_annual_revenue_scaled_sek": (treatment_annual - baseline_annual).sum() * scale,
        "avg_annual_revenue_lift_per_customer_sek": (treatment_annual - baseline_annual).mean(),
        "share_scenario_above_observed_standard_max": standard[
            "scenario_above_observed_standard_max"
        ].mean(),
    }
    return pd.DataFrame([row])


def sensitivity_summary(standard: pd.DataFrame) -> pd.DataFrame:
    """Deprecated compact sensitivity table used by the broad-model scenario."""
    rows = []
    for name, multiplier in [
        ("optimistic", 0.75),
        ("base", 1.0),
        ("conservative", 1.25),
    ]:
        adjusted = standard.copy()
        adjusted["adjusted_treatment_churn_prob"] = (
            adjusted["baseline_churn_prob"] + adjusted["churn_uplift"] * multiplier
        ).clip(0, 1)
        baseline = expected_revenue(
            adjusted["monthly_price_sek"], adjusted["baseline_churn_prob"], horizon_months=12
        )
        treatment = expected_revenue(
            adjusted["new_price_sek"],
            adjusted["adjusted_treatment_churn_prob"],
            horizon_months=12,
        )
        scale = STANDARD_SUBSCRIBERS / len(adjusted)
        rows.append(
            {
                "case": name,
                "churn_uplift_multiplier": multiplier,
                "churn_uplift_pp": (
                    adjusted["adjusted_treatment_churn_prob"]
                    - adjusted["baseline_churn_prob"]
                ).mean()
                * 100,
                "incremental_churn_scaled": (
                    adjusted["adjusted_treatment_churn_prob"]
                    - adjusted["baseline_churn_prob"]
                ).sum()
                * scale,
                "net_annual_revenue_scaled_sek": (treatment - baseline).sum() * scale,
                "avg_annual_revenue_lift_per_customer_sek": (treatment - baseline).mean(),
            }
        )
    return pd.DataFrame(rows)


def simulate_standard_price_increase(
    df: pd.DataFrame,
    model: Pipeline,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    standard = df[df["plan_type"].eq("Standard")].copy()
    standard["baseline_churn_prob"] = standard_model_predict(model, standard)
    scenario = standard.copy()
    scenario["monthly_price_sek"] += PRICE_INCREASE
    standard["treatment_churn_prob"] = standard_model_predict(model, scenario)
    standard["churn_uplift"] = standard["treatment_churn_prob"] - standard["baseline_churn_prob"]
    standard["new_price_sek"] = standard["monthly_price_sek"] + PRICE_INCREASE
    standard["scenario_above_observed_standard_max"] = (
        standard["new_price_sek"] > standard["monthly_price_sek"].max()
    )

    simulation = scenario_summary(standard)
    sensitivity = expanded_sensitivity_summary(standard)
    bridge = revenue_bridge(standard)
    intervals = bootstrap_simulation_intervals(standard)
    commercial_segments = commercial_segment_summary(standard)
    rollout_playbook = build_rollout_playbook(commercial_segments)

    save_table(standard, "standard_customer_simulation")
    save_table(simulation, "price_increase_simulation")
    save_table(sensitivity, "price_increase_sensitivity")
    save_table(bridge, "revenue_bridge")
    save_table(intervals, "price_increase_bootstrap_intervals")
    save_table(commercial_segments, "commercial_segments")
    save_table(rollout_playbook, "rollout_playbook")
    make_simulation_figures(standard, simulation, sensitivity)
    make_revenue_bridge_figure(bridge)
    return simulation, sensitivity, bridge, intervals, commercial_segments, rollout_playbook


def expanded_sensitivity_summary(standard: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cases = [
        ("zero_price_effect", 0.0, 12.0, 0.0, 0.0, 1.0, 1.0),
        ("optimistic_0_75x", 0.75, 12.0, 0.0, 0.0, 1.0, 1.0),
        ("base_1x", 1.0, 12.0, 0.0, 0.0, 1.0, 1.0),
        ("conservative_1_25x", 1.25, 12.0, 0.0, 0.0, 1.0, 1.0),
        ("downside_2x", 2.0, 12.0, 0.0, 0.0, 1.0, 1.0),
        ("severe_5x", 5.0, 12.0, 0.0, 0.0, 1.0, 1.0),
        ("adverse_10x", 10.0, 12.0, 0.0, 0.0, 1.0, 1.0),
        ("downgrade_credit_cost", 1.0, 12.0, 50.0, 0.0, 1.0, 1.0),
        ("retention_cost", 1.0, 12.0, 0.0, 75.0, 1.0, 1.0),
        ("eligible_80pct", 1.0, 12.0, 0.0, 0.0, 0.8, 1.0),
        ("contribution_margin_70pct", 1.0, 12.0, 0.0, 0.0, 1.0, 0.7),
        ("short_horizon_90d", 1.0, 3.0, 0.0, 0.0, 1.0, 1.0),
    ]
    for name, multiplier, horizon, credit_cost, retention_cost, realization_rate, revenue_multiplier in cases:
        adjusted = standard.copy()
        adjusted["adjusted_treatment_churn_prob"] = (
            adjusted["baseline_churn_prob"] + adjusted["churn_uplift"] * multiplier
        ).clip(0, 1)
        baseline = expected_revenue(
            adjusted["monthly_price_sek"], adjusted["baseline_churn_prob"], horizon_months=horizon
        )
        treatment = expected_revenue(
            adjusted["new_price_sek"],
            adjusted["adjusted_treatment_churn_prob"],
            horizon_months=horizon,
        )
        total_extra_cost = credit_cost * len(adjusted) + retention_cost * len(adjusted)
        scale = STANDARD_SUBSCRIBERS / len(adjusted)
        net = treatment - baseline
        scaled_net = (net.sum() * revenue_multiplier - total_extra_cost) * scale * realization_rate
        avg_net = (net.mean() * revenue_multiplier - credit_cost - retention_cost) * realization_rate
        rows.append(
            {
                "case": name,
                "churn_uplift_multiplier": multiplier,
                "horizon_months": horizon,
                "extra_cost_per_customer_sek": credit_cost + retention_cost,
                "eligible_or_realization_rate": realization_rate,
                "revenue_or_margin_multiplier": revenue_multiplier,
                "churn_uplift_pp": (
                    adjusted["adjusted_treatment_churn_prob"]
                    - adjusted["baseline_churn_prob"]
                ).mean()
                * 100,
                "incremental_churn_scaled": (
                    adjusted["adjusted_treatment_churn_prob"]
                    - adjusted["baseline_churn_prob"]
                ).sum()
                * scale
                * realization_rate,
                "net_revenue_scaled_sek": scaled_net,
                "avg_revenue_lift_per_customer_sek": avg_net,
            }
        )
    return pd.DataFrame(rows)


def revenue_bridge(standard: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in [3.0, 12.0]:
        lost_months = max(horizon - 1.5, 0.0)
        baseline = expected_revenue(
            standard["monthly_price_sek"], standard["baseline_churn_prob"], horizon
        )
        treatment = expected_revenue(
            standard["new_price_sek"], standard["treatment_churn_prob"], horizon
        )
        no_incremental_churn = expected_revenue(
            standard["new_price_sek"], standard["baseline_churn_prob"], horizon
        )
        gross_uplift = no_incremental_churn - baseline
        churn_loss = treatment - no_incremental_churn
        break_even_uplift = gross_uplift.sum() / (standard["new_price_sek"].sum() * lost_months)
        scale = STANDARD_SUBSCRIBERS / len(standard)
        full_book_list_price_opportunity_sample = PRICE_INCREASE * horizon * len(standard)
        full_book_list_price_opportunity_scaled = PRICE_INCREASE * horizon * STANDARD_SUBSCRIBERS
        baseline_churn_adjustment_sample = (
            gross_uplift.sum() - full_book_list_price_opportunity_sample
        )
        rows.append(
            {
                "horizon_months": horizon,
                "full_book_list_price_opportunity_sample_sek": full_book_list_price_opportunity_sample,
                "baseline_churn_adjustment_sample_sek": baseline_churn_adjustment_sample,
                "gross_price_uplift_sample_sek": gross_uplift.sum(),
                "incremental_churn_loss_sample_sek": churn_loss.sum(),
                "net_impact_sample_sek": (treatment - baseline).sum(),
                "full_book_list_price_opportunity_scaled_sek": full_book_list_price_opportunity_scaled,
                "baseline_churn_adjustment_scaled_sek": baseline_churn_adjustment_sample * scale,
                "gross_price_uplift_scaled_sek": gross_uplift.sum() * scale,
                "incremental_churn_loss_scaled_sek": churn_loss.sum() * scale,
                "net_impact_scaled_sek": (treatment - baseline).sum() * scale,
                "break_even_churn_uplift_pp": break_even_uplift * 100,
                "modeled_churn_uplift_pp": standard["churn_uplift"].mean() * 100,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_simulation_intervals(standard: pd.DataFrame, n_boot: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    records = []
    values = {
        "churn_uplift_pp": [],
        "incremental_churn_scaled": [],
        "net_90d_revenue_scaled_sek": [],
        "net_annual_revenue_scaled_sek": [],
    }
    n = len(standard)
    scale = STANDARD_SUBSCRIBERS / n
    for _ in range(n_boot):
        sample = standard.iloc[rng.integers(0, n, size=n)]
        annual = expected_revenue(sample["new_price_sek"], sample["treatment_churn_prob"], 12) - expected_revenue(
            sample["monthly_price_sek"], sample["baseline_churn_prob"], 12
        )
        ninety = expected_revenue(sample["new_price_sek"], sample["treatment_churn_prob"], 3) - expected_revenue(
            sample["monthly_price_sek"], sample["baseline_churn_prob"], 3
        )
        values["churn_uplift_pp"].append(sample["churn_uplift"].mean() * 100)
        values["incremental_churn_scaled"].append(sample["churn_uplift"].sum() * scale)
        values["net_90d_revenue_scaled_sek"].append(ninety.sum() * scale)
        values["net_annual_revenue_scaled_sek"].append(annual.sum() * scale)
    for metric, metric_values in values.items():
        arr = np.asarray(metric_values)
        records.append(
            {
                "metric": metric,
                "method": "customer_bootstrap_fixed_model",
                "estimate": arr.mean(),
                "p05": np.quantile(arr, 0.05),
                "p50": np.quantile(arr, 0.50),
                "p95": np.quantile(arr, 0.95),
            }
        )
    return pd.DataFrame(records)


def commercial_segment_summary(standard: pd.DataFrame) -> pd.DataFrame:
    work = standard.copy()
    conditions = [
        work["contract_type"].eq("monthly") & work["tenure_months"].le(12),
        work["avg_monthly_gb"].lt(5),
        work["got_promo_2024"].eq(1),
        work["autopay"].eq(0),
        work["contract_type"].eq("24mo") & work["tenure_months"].ge(37),
    ]
    choices = [
        "new_or_monthly_contract",
        "low_usage",
        "promo_customer",
        "non_autopay",
        "stable_24mo_tenured",
    ]
    work["commercial_segment"] = np.select(conditions, choices, default="core_standard")
    baseline = expected_revenue(work["monthly_price_sek"], work["baseline_churn_prob"], 12)
    treatment = expected_revenue(work["new_price_sek"], work["treatment_churn_prob"], 12)
    work["annual_revenue_lift"] = treatment - baseline
    scale = STANDARD_SUBSCRIBERS / len(work)
    grouped = (
        work.groupby("commercial_segment", observed=True)
        .agg(
            sample_customers=("customer_id", "size"),
            baseline_churn=("baseline_churn_prob", "mean"),
            treatment_churn=("treatment_churn_prob", "mean"),
            churn_uplift_pp=("churn_uplift", lambda x: x.mean() * 100),
            incremental_churn_sample=("churn_uplift", "sum"),
            annual_revenue_lift_sample=("annual_revenue_lift", "sum"),
        )
        .reset_index()
    )
    grouped["scaled_customers"] = grouped["sample_customers"] * scale
    grouped["incremental_churn_scaled"] = grouped["incremental_churn_sample"] * scale
    grouped["annual_revenue_lift_scaled_sek"] = grouped["annual_revenue_lift_sample"] * scale
    grouped["cost_of_excluding_scaled_sek"] = grouped["annual_revenue_lift_scaled_sek"].clip(lower=0)
    grouped["recommended_action"] = np.select(
        [
            grouped["commercial_segment"].eq("stable_24mo_tenured"),
            grouped["churn_uplift_pp"].ge(2.0),
            grouped["churn_uplift_pp"].ge(1.2),
        ],
        ["include_in_test_first", "exclude_or_test_separately", "include_with_mitigation"],
        default="include_with_monitoring",
    )
    grouped["segment_hierarchy_note"] = (
        "First-match hierarchy: new/monthly <=12m, then low usage, promo, non-autopay, "
        "stable 24mo tenured, else core Standard. Customers can have multiple risk flags; "
        "this grouping is for rollout planning, not causal segment proof."
    )
    return grouped.sort_values("annual_revenue_lift_scaled_sek", ascending=False)


def build_rollout_playbook(commercial_segments: pd.DataFrame) -> pd.DataFrame:
    playbook = {
        "stable_24mo_tenured": {
            "eligibility": "Eligible if contract/legal notice allows price change",
            "communication": "Standard price-change notice with value reminder",
            "mitigation_offer": "No proactive discount; monitor complaints",
            "owner": "Pricing + CRM",
            "primary_kpi": "Net revenue per assigned customer",
            "fallback_action": "Pause if complaints exceed guardrail",
        },
        "core_standard": {
            "eligibility": "Eligible after excluding restricted contracts and open complaints",
            "communication": "Standard notice; emphasize continued 20GB value",
            "mitigation_offer": "Reactive retention save only",
            "owner": "Pricing + Customer Base Management",
            "primary_kpi": "Net revenue and churn uplift",
            "fallback_action": "Roll out by risk tier if aggregate passes but churn concentrates",
        },
        "non_autopay": {
            "eligibility": "Eligible, but stratify and monitor separately",
            "communication": "Standard notice plus payment convenience nudge",
            "mitigation_offer": "Autopay migration incentive instead of blanket discount",
            "owner": "Billing + CRM",
            "primary_kpi": "Payment failures and churn uplift",
            "fallback_action": "Hold rollout if payment failures or contacts spike",
        },
        "promo_customer": {
            "eligibility": "Check promo terms and notice requirements before inclusion",
            "communication": "Explain end of legacy discount or value change clearly",
            "mitigation_offer": "Targeted save offer for high-risk responders",
            "owner": "Retention + Legal",
            "primary_kpi": "Complaints, credits, and churn uplift",
            "fallback_action": "Separate test if complaint guardrail fails",
        },
        "low_usage": {
            "eligibility": "Eligible only in test or mitigation path",
            "communication": "Offer plan-fit messaging and downgrade path",
            "mitigation_offer": "Downgrade option or targeted retention credit",
            "owner": "CRM + Product",
            "primary_kpi": "Downgrades, churn, and net revenue",
            "fallback_action": "Exclude from broad rollout if downgrades offset uplift",
        },
        "new_or_monthly_contract": {
            "eligibility": "Hold out from first rollout; test separately",
            "communication": "If tested, use stronger value and contract-flexibility messaging",
            "mitigation_offer": "Retention treatment or delayed increase",
            "owner": "Customer Base Management",
            "primary_kpi": "Segment churn uplift and complaints",
            "fallback_action": "Exclude or delay if segment churn exceeds guardrail",
        },
    }
    rows = []
    for _, row in commercial_segments.iterrows():
        segment = row["commercial_segment"]
        details = playbook.get(segment, {})
        rows.append(
            {
                "commercial_segment": segment,
                "recommended_action": row["recommended_action"],
                "scaled_customers": row["scaled_customers"],
                "eligibility": details.get("eligibility", "Review before rollout"),
                "communication": details.get("communication", "Standard price-change notice"),
                "mitigation_offer": details.get("mitigation_offer", "Monitor and react"),
                "owner": details.get("owner", "Pricing"),
                "primary_kpi": details.get("primary_kpi", "Net revenue per assigned customer"),
                "fallback_action": details.get("fallback_action", "Pause and review"),
            }
        )
    return pd.DataFrame(rows)


def make_revenue_bridge_figure(bridge: pd.DataFrame) -> None:
    annual = bridge[bridge["horizon_months"].eq(12.0)].iloc[0]
    vals = [
        annual["full_book_list_price_opportunity_scaled_sek"],
        annual["baseline_churn_adjustment_scaled_sek"],
        annual["gross_price_uplift_scaled_sek"],
        annual["incremental_churn_loss_scaled_sek"],
        annual["net_impact_scaled_sek"],
    ]
    labels = ["Full book", "Baseline churn", "Gross uplift", "Churn loss", "Net impact"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, vals, color=["#16a34a", "#f97316", "#16a34a", "#dc2626", "#2563eb"])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Annualized revenue bridge, scaled to 1.8M Standard customers")
    ax.set_ylabel("SEK")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x / 1_000_000:.0f}M")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "revenue_bridge_annualized.png", dpi=160)
    plt.close(fig)


def segment_summary(standard: pd.DataFrame) -> pd.DataFrame:
    featured, _ = add_features(standard)
    work = standard.copy()
    work["tenure_band"] = featured["tenure_band"].to_numpy()
    work["usage_band"] = featured["usage_band"].to_numpy()
    work["risk_tier"] = pd.qcut(
        work["baseline_churn_prob"],
        q=[0, 0.25, 0.75, 1.0],
        labels=["low", "medium", "high"],
        duplicates="drop",
    ).astype(str)
    work["uplift_tier"] = pd.qcut(
        work["churn_uplift"],
        q=[0, 0.5, 0.8, 1.0],
        labels=["low", "medium", "high"],
        duplicates="drop",
    ).astype(str)

    baseline = expected_revenue(work["monthly_price_sek"], work["baseline_churn_prob"], 12)
    treatment = expected_revenue(work["new_price_sek"], work["treatment_churn_prob"], 12)
    work["annual_revenue_lift"] = treatment - baseline

    group_cols = [
        "contract_type",
        "tenure_band",
        "usage_band",
        "got_promo_2024",
        "autopay",
        "risk_tier",
    ]
    segments = (
        work.groupby(group_cols, observed=True)
        .agg(
            customers=("customer_id", "size"),
            baseline_churn=("baseline_churn_prob", "mean"),
            treatment_churn=("treatment_churn_prob", "mean"),
            churn_uplift_pp=("churn_uplift", lambda x: x.mean() * 100),
            annual_revenue_lift_per_customer=("annual_revenue_lift", "mean"),
            annual_revenue_lift_total=("annual_revenue_lift", "sum"),
        )
        .reset_index()
    )
    segments = segments[segments["customers"] >= 50].copy()
    segments["recommended_action"] = np.select(
        [
            (segments["annual_revenue_lift_per_customer"] > 150)
            & (segments["churn_uplift_pp"] < segments["churn_uplift_pp"].median()),
            segments["annual_revenue_lift_per_customer"] > 0,
        ],
        ["include", "include_with_monitoring_or_mitigation"],
        default="test_separately_or_exclude",
    )
    return segments.sort_values(
        ["recommended_action", "annual_revenue_lift_per_customer"],
        ascending=[True, False],
    )


def make_simulation_figures(
    standard: pd.DataFrame,
    simulation: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    vals = [
        simulation.loc[0, "baseline_churn_rate_pred"],
        simulation.loc[0, "treatment_churn_rate_pred"],
    ]
    ax.bar(["Baseline", "+29 SEK"], vals, color=["#2563eb", "#dc2626"])
    ax.set_title("Predicted Standard churn under price scenario")
    ax.set_ylabel("Predicted 90-day churn")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "scenario_predicted_churn.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(
        data=sensitivity,
        x="case",
        y="net_revenue_scaled_sek",
        ax=ax,
        color="#16a34a",
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Scaled revenue impact sensitivity")
    ax.set_xlabel("")
    ax.set_ylabel("SEK")
    ax.tick_params(axis="x", rotation=35)
    ax.yaxis.set_major_formatter(lambda x, _: f"{x/1_000_000:.0f}M")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "annual_revenue_sensitivity.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    sample = standard.sample(min(len(standard), 3000), random_state=RANDOM_STATE)
    sns.scatterplot(
        data=sample,
        x="baseline_churn_prob",
        y="churn_uplift",
        hue="contract_type",
        alpha=0.45,
        ax=ax,
    )
    ax.set_title("Standard customer risk and price sensitivity")
    ax.set_xlabel("Baseline churn probability")
    ax.set_ylabel("Predicted churn uplift")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "standard_risk_vs_uplift.png", dpi=160)
    plt.close(fig)


def write_feature_dictionary() -> None:
    rows = []
    for feature in FEATURE_CONFIG.numeric:
        rows.append({"feature": feature, "type": "numeric", "reason": "model input"})
    for feature in FEATURE_CONFIG.categorical:
        rows.append({"feature": feature, "type": "categorical", "reason": "model input"})
    for feature in FEATURE_CONFIG.binary:
        rows.append({"feature": feature, "type": "binary", "reason": "model input"})
    save_table(pd.DataFrame(rows), "feature_dictionary")


def write_summary_report(
    simulation: pd.DataFrame,
    sensitivity: pd.DataFrame,
    bridge: pd.DataFrame,
    intervals: pd.DataFrame,
    commercial_segments: pd.DataFrame,
    rollout_playbook: pd.DataFrame,
    marginal_effects: pd.DataFrame,
    metrics: pd.DataFrame,
    standard_metrics: pd.DataFrame,
) -> None:
    sim = simulation.iloc[0]
    annual_bridge = bridge[bridge["horizon_months"].eq(12.0)].iloc[0]
    ninety_bridge = bridge[bridge["horizon_months"].eq(3.0)].iloc[0]
    valid_metrics = metrics[metrics["split"].eq("validation")].copy()
    logistic = valid_metrics[valid_metrics["model"].eq("logistic_interpretable")].iloc[0]
    hgb = valid_metrics[valid_metrics["model"].eq("hist_gradient_boosting")].iloc[0]
    lgbm = valid_metrics[valid_metrics["model"].eq("lightgbm")].iloc[0]
    standard_valid = standard_metrics[standard_metrics["split"].eq("validation")].iloc[0]
    interval_lookup = intervals.set_index("metric")
    churn_interval = interval_lookup.loc["churn_uplift_pp"]
    annual_interval = interval_lookup.loc["net_annual_revenue_scaled_sek"]

    sensitivity_display = sensitivity.copy()
    sensitivity_display["churn_uplift_pp"] = sensitivity_display["churn_uplift_pp"].map(
        lambda x: f"{x:.2f}"
    )
    sensitivity_display["incremental_churn_scaled"] = sensitivity_display[
        "incremental_churn_scaled"
    ].map(lambda x: f"{x:,.0f}")
    sensitivity_display["net_revenue_scaled_sek"] = sensitivity_display[
        "net_revenue_scaled_sek"
    ].map(lambda x: f"{x / 1_000_000:,.1f}M")
    sensitivity_display["avg_revenue_lift_per_customer_sek"] = sensitivity_display[
        "avg_revenue_lift_per_customer_sek"
    ].map(lambda x: f"{x:,.0f}")

    segment_display = commercial_segments[
        [
            "commercial_segment",
            "scaled_customers",
            "churn_uplift_pp",
            "incremental_churn_scaled",
            "annual_revenue_lift_scaled_sek",
            "cost_of_excluding_scaled_sek",
            "recommended_action",
        ]
    ].copy()
    segment_display["scaled_customers"] = segment_display["scaled_customers"].map(
        lambda x: f"{x:,.0f}"
    )
    segment_display["churn_uplift_pp"] = segment_display["churn_uplift_pp"].map(
        lambda x: f"{x:.2f}"
    )
    segment_display["incremental_churn_scaled"] = segment_display[
        "incremental_churn_scaled"
    ].map(lambda x: f"{x:,.0f}")
    segment_display["annual_revenue_lift_scaled_sek"] = segment_display[
        "annual_revenue_lift_scaled_sek"
    ].map(lambda x: f"{x / 1_000_000:,.1f}M")
    segment_display["cost_of_excluding_scaled_sek"] = segment_display[
        "cost_of_excluding_scaled_sek"
    ].map(lambda x: f"{x / 1_000_000:,.1f}M")
    playbook_display = rollout_playbook[
        [
            "commercial_segment",
            "recommended_action",
            "communication",
            "mitigation_offer",
            "owner",
            "primary_kpi",
            "fallback_action",
        ]
    ].copy()

    marginal_display = marginal_effects[
        marginal_effects["segment"].isin(
            [
                "all_standard",
                "monthly_contract",
                "24mo_contract",
                "low_usage_lt5gb",
                "high_usage_ge18gb",
                "non_autopay",
            ]
        )
    ].copy()
    marginal_display["baseline_churn"] = marginal_display["baseline_churn"].map(
        lambda x: f"{x:.1%}"
    )
    marginal_display["scenario_churn"] = marginal_display["scenario_churn"].map(
        lambda x: f"{x:.1%}"
    )
    marginal_display["churn_uplift_pp"] = marginal_display["churn_uplift_pp"].map(
        lambda x: f"{x:.2f}"
    )
    marginal_display["additional_churners_per_100k"] = marginal_display[
        "additional_churners_per_100k"
    ].map(lambda x: f"{x:,.0f}")

    recommendation = (
        "Test the 29 SEK increase before a broad rollout. The model says the price increase is likely "
        "to make money, but it also increases churn. Because the data is historical and observational, "
        "leadership should validate the decision with a randomized experiment before exposing the full "
        "Standard customer base."
    )
    text = f"""# Stakeholder Summary

## Recommendation

{recommendation}

## Monday-Morning Decision

- Do not broad-roll out in Q2.
- Approve a randomized pricing test with about 9.0k eligible Standard customers per arm, larger if segment-level readouts are required.
- Exclude legally or contractually restricted customers and active complaint, hardship, retention, or unresolved billing cases.
- Start with stable and core Standard segments; hold out or separately test new/monthly-contract and low-usage customers.
- Make the rollout decision after the full 90-day churn window. Roll out only if the test shows positive net revenue and no unacceptable customer damage in important groups.

## Expected Impact

- If we raise the Standard 20GB price by 29 SEK, the model estimates that 90-day churn rises from {sim['baseline_churn_rate_pred']:.1%} to {sim['treatment_churn_rate_pred']:.1%}.
- Modeled churn uplift: {sim['churn_uplift_pp']:.2f} percentage points.
- Scaled incremental churn over the 90-day window: about {sim['incremental_churn_scaled']:,.0f} customers.
- The extra revenue from customers who stay is larger than the modeled revenue lost from extra churn.
- Modeled 90-day net revenue impact at 1.8M subscribers: {ninety_bridge['net_impact_scaled_sek'] / 1_000_000:,.1f}M SEK.
- Annualized net revenue planning scenario: {annual_bridge['net_impact_scaled_sek'] / 1_000_000:,.1f}M SEK. This uses the same 90-day churn model for a 12-month planning view; it is not a measured annual result.
- Average annualized revenue lift per Standard customer: {sim['avg_annual_revenue_lift_per_customer_sek']:.0f} SEK.

## Business Sensitivity Range

{sensitivity_display.to_markdown(index=False)}

The sensitivity table is the main uncertainty view for decision-making because it includes model-specification and execution scenarios. The bootstrap below is narrower because it only resamples customer mix with the fitted model fixed.

## Revenue Bridge

- Full-book list-price opportunity, before baseline churn adjustment: {annual_bridge['full_book_list_price_opportunity_scaled_sek'] / 1_000_000:,.1f}M SEK.
- Baseline-churn adjustment: {annual_bridge['baseline_churn_adjustment_scaled_sek'] / 1_000_000:,.1f}M SEK.
- Annualized gross price uplift: {annual_bridge['gross_price_uplift_scaled_sek'] / 1_000_000:,.1f}M SEK.
- Annualized incremental churn loss: {annual_bridge['incremental_churn_loss_scaled_sek'] / 1_000_000:,.1f}M SEK.
- Annualized net impact: {annual_bridge['net_impact_scaled_sek'] / 1_000_000:,.1f}M SEK.
- Break-even churn uplift: {annual_bridge['break_even_churn_uplift_pp']:.2f} percentage points versus modeled {annual_bridge['modeled_churn_uplift_pp']:.2f} percentage points. Treat break-even as a hard stop, not the normal rollout threshold.

Assumptions: revenue is shown before VAT and margin adjustments because those inputs are unavailable. The base case assumes eligible Standard customers receive the change, churn occurs halfway through the 90-day window, and no additional downgrade, credit, competitor-response, or care-capacity cost beyond sensitivity scenarios.

## Fixed-Model Customer-Mix Interval

- Churn uplift interval: {churn_interval['p05']:.2f} to {churn_interval['p95']:.2f} percentage points.
- Annualized net impact interval: {annual_interval['p05'] / 1_000_000:,.1f}M to {annual_interval['p95'] / 1_000_000:,.1f}M SEK.

This interval captures sample/customer-mix variation only. It does not capture causal uncertainty, omitted confounding, model-specification risk, competitor response, downgrade behavior, billing execution, or customer-care effects.

## Price Response In Business Terms

{marginal_display.to_markdown(index=False)}

## Model Evidence

- Standard-only price-response validation ROC AUC: {standard_valid['roc_auc']:.3f}; average precision: {standard_valid['average_precision']:.3f}; Brier score: {standard_valid['brier_score']:.3f}.
- Broader churn-risk logistic validation ROC AUC: {logistic['roc_auc']:.3f}; average precision: {logistic['average_precision']:.3f}; Brier score: {logistic['brier_score']:.3f}.
- LightGBM validation ROC AUC: {lgbm['roc_auc']:.3f}; average precision: {lgbm['average_precision']:.3f}; Brier score: {lgbm['brier_score']:.3f}.
- Scikit-learn histogram gradient boosting validation ROC AUC: {hgb['roc_auc']:.3f}; average precision: {hgb['average_precision']:.3f}; Brier score: {hgb['brier_score']:.3f}.
- LightGBM is included as a stronger modern tabular benchmark for nonlinear churn risk. It is not used as the price-decision model unless it clearly improves validation and remains explainable. The Standard-only logistic model is still used for the price scenario because it has one centered price term and pre-specified interactions, making the price response easier to explain and audit.

## Main Caveat

Customers were not randomly assigned prices. Customers already paying different prices may differ in tenure, contract type, promo status, usage, autopay, and other traits. Even after controlling for these things, the model does not prove that price caused the churn difference. {sim['share_scenario_above_observed_standard_max']:.1%} of Standard customers would have a scenario price above the highest observed Standard price in the snapshot, so part of the simulation is extrapolative.

## Commercial Segment Actions

{segment_display.to_markdown(index=False)}

Segment hierarchy note: customers can have multiple risk flags. The mutually exclusive segment table uses a first-match hierarchy for rollout planning: new/monthly contract under 12 months, then low usage, promo, non-autopay, stable 24-month tenured, then core Standard.

## Rollout Playbook

{playbook_display.to_markdown(index=False)}

## Validation Experiment

Run a customer-level randomized test among eligible Standard 20GB customers. Assign some eligible Standard customers to the 29 SEK increase and keep a control group at the current price. Use about 9.0k customers per arm to detect a move from 7.0% to 8.1% churn with about 80% power, and increase the sample if segment-level readouts are required. Stratify by predicted churn risk, tenure, contract type, current price band, promo status, and region. Observe at least one full 90-day churn window, with early monitoring for complaints, support contacts, downgrades, payment failures, and customer satisfaction if available.

Roll out only if net revenue per assigned customer is positive with a lower confidence bound above zero, aggregate churn uplift stays below the agreed threshold, no major segment has unacceptable churn, and complaints, support contacts, downgrades, and payment failures stay within agreed limits. If the average result is positive but specific groups react badly, stop, adjust, or roll out by segment rather than broadly.
"""
    (REPORT_DIR / "stakeholder_summary.md").write_text(text, encoding="utf-8")


def write_experiment_design(bridge: pd.DataFrame) -> None:
    baseline = 0.070
    target = 0.081
    effect_size = proportion_effectsize(baseline, target)
    n_per_arm = NormalIndPower().solve_power(
        effect_size=effect_size,
        power=0.80,
        alpha=0.05,
        ratio=1.0,
        alternative="two-sided",
    )
    annual = bridge[bridge["horizon_months"].eq(12.0)].iloc[0]
    text = f"""# Experiment Design

## Decision

Test the 29 SEK Standard 20GB price increase before broad rollout. The historical model says the idea looks financially attractive, but it also increases churn. A randomized test is needed before leadership treats the uplift as causal.

## Population

- Include eligible Standard 20GB postpaid customers.
- Exclude customers where a price change is legally or contractually restricted.
- Exclude active complaint, hardship, retention, or unresolved billing cases if those flags are available.
- Run billing-cycle timing consistently so treatment and control have comparable exposure windows.

## Design

- Unit: customer.
- Allocation: 50/50 treatment versus control.
- Treatment: 29 SEK monthly price increase with the intended production communication.
- Control: current pricing and normal communication.
- Stratification: churn-risk band, tenure band, contract type, current price band, promo status, and region.
- Analysis: intent-to-treat on all assigned eligible customers.

## Sample Size

Using a two-sided 5% significance test and 80% power, detecting a churn move from 7.0% to 8.1% requires about {n_per_arm:,.0f} customers per arm. Use a larger test if leadership wants reliable segment-level readouts or complaint guardrails.

## Duration

Observe at least one full 90-day churn window after price communication. Monitor guardrails weekly during the first billing cycle.

## Primary Metrics

- 90-day churn.
- Net revenue per assigned customer.

## Guardrails

- Complaint rate.
- Support contacts.
- Downgrades or plan migrations.
- Payment failures.
- Retention credits.
- Customer satisfaction if available.

## Go/No-Go Gates

- Roll out: net revenue per assigned customer is positive and its lower confidence bound is above zero; aggregate churn uplift is no more than 2.0 percentage points; no priority segment exceeds 3.0 percentage points uplift; complaint and support-contact rates are each no more than 25% above control; downgrade or migration rate is no more than 2.0 percentage points above control; payment failures are no more than 1.0 percentage point above control.
- Segment rollout: the average economics pass, but one or more segments breach segment churn, downgrade, complaint, or support limits.
- Redesign: net revenue is positive, but communication creates confusion, care contacts spike, credits/downgrades offset material upside, or high-risk groups respond worse than expected.
- Stop: net revenue lower confidence bound is at or below zero, aggregate churn uplift exceeds 2.0 percentage points, any priority segment exceeds 3.0 percentage points, or churn reaches the hard break-even stop of {annual['break_even_churn_uplift_pp']:.2f} percentage points.

Break-even is a hard stop, not the normal rollout threshold. The commercial rollout threshold is deliberately tighter to protect customer experience and brand risk.

## Commercial Follow-Up

If the test passes, roll out first to segments with stable contracts and lower modeled churn response. Keep high-risk or low-usage customers in a separate test or mitigation path.
"""
    (REPORT_DIR / "experiment_design.md").write_text(text, encoding="utf-8")


def write_run_metadata(metrics: pd.DataFrame, cv_metrics: pd.DataFrame) -> None:
    data = {
        "data_path": str(DATA_PATH.relative_to(ROOT)),
        "target": TARGET,
        "standard_subscribers": STANDARD_SUBSCRIBERS,
        "standard_nominal_price": STANDARD_NOMINAL_PRICE,
        "price_increase": PRICE_INCREASE,
        "models": sorted(metrics["model"].unique().tolist()),
        "cv_models": sorted(cv_metrics["model"].unique().tolist()),
        "random_state": RANDOM_STATE,
    }
    save_json(data, "run_metadata")


def main() -> None:
    ensure_dirs()
    df = load_data()

    schema, validation, target = validate_data(df)
    save_table(schema, "data_schema")
    save_table(validation, "data_validation")
    save_table(target, "target_by_plan")

    build_eda_outputs(df)
    write_feature_dictionary()
    models, metrics, cv_metrics, _plan_medians = fit_and_evaluate(df)
    standard_model, standard_metrics, _standard_cv_metrics = fit_standard_price_response_model(df)
    marginal_effects = standard_marginal_effects(df, standard_model)
    simulation, sensitivity, bridge, intervals, commercial_segments, rollout_playbook = simulate_standard_price_increase(
        df, standard_model
    )
    write_summary_report(
        simulation,
        sensitivity,
        bridge,
        intervals,
        commercial_segments,
        rollout_playbook,
        marginal_effects,
        metrics,
        standard_metrics,
    )
    write_experiment_design(bridge)
    write_run_metadata(metrics, cv_metrics)


if __name__ == "__main__":
    main()
