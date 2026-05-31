from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "01_pricing_case_study.ipynb"


def code(source: str):
    return nbf.v4.new_code_cell(dedent(source).strip())


def markdown(source: str):
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def build_notebook():
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }

    nb["cells"] = [
        markdown(
            """
            # Pricing Case Study: Standard 20GB Price Increase

            Decision question: should the operator raise the Standard 20GB monthly price by 29 SEK, from 249 SEK to 278 SEK, and how should leadership validate the decision?

            This notebook is the main review artifact. It shows the data inspection, EDA, feature engineering, model fitting, evaluation, scenario simulation, uncertainty, and recommendation directly in notebook cells.
            """
        ),
        code(
            """
            from __future__ import annotations

            import io
            import os
            import sys
            import warnings
            from pathlib import Path

            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            import seaborn as sns
            from IPython.display import Markdown, display
            from lightgbm import LGBMClassifier
            from sklearn.compose import ColumnTransformer
            from sklearn.dummy import DummyClassifier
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

            ROOT = Path.cwd()
            if not (ROOT / "data" / "telecom_pricing.csv").exists():
                ROOT = ROOT.parent
            os.chdir(ROOT)
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))

            pd.set_option("display.max_columns", 120)
            pd.set_option("display.width", 140)
            pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
            sns.set_theme(style="whitegrid")
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
                category=UserWarning,
            )

            DATA_PATH = ROOT / "data" / "telecom_pricing.csv"
            TARGET = "churned_90d"
            STANDARD_SUBSCRIBERS = 1_800_000
            STANDARD_NOMINAL_PRICE = 249
            PRICE_INCREASE = 29
            RANDOM_STATE = 42
            """
        ),
        markdown(
            """
            ## Executive Summary

            The modeled Standard-only price response is revenue-positive, but the result is based on observational historical data. My recommendation is to run a controlled pricing experiment before a broad rollout.

            Key conclusions are computed later in the notebook:

            - Standard churn increases under the 29 SEK scenario.
            - The modeled revenue uplift is positive in the base case.
            - The right business action is not an immediate full rollout; it is a randomized Q2 test with churn, revenue, complaint, downgrade, and payment guardrails.
            """
        ),
        markdown(
            """
            ## Problem Framing

            Product leadership is considering a 29 SEK monthly price increase for the Standard 20GB postpaid plan. The current nominal price is 249 SEK and the proposed nominal price is 278 SEK.

            The dataset is a December 2024 customer snapshot with churn measured over the following 90 days, January through March 2025. The recommendation is for a Q2 2025 decision. Because the data is observational, the model estimates an adjusted historical relationship between price and churn; it does not prove the causal effect of a new price.
            """
        ),
        markdown("## 1. Load Data And Basic Inspection"),
        code(
            """
            # Load the raw case-study data directly in the notebook so the reviewer
            # can see the starting point before any generated outputs or models.
            df = pd.read_csv(DATA_PATH)
            print(f"Rows: {df.shape[0]:,}")
            print(f"Columns: {df.shape[1]:,}")
            display(df.head())
            """
        ),
        code(
            """
            # df.info() is useful for a quick schema, null, and dtype check.
            # Capturing it into a buffer keeps the notebook output readable.
            buffer = io.StringIO()
            df.info(buf=buffer)
            print(buffer.getvalue())
            """
        ),
        code(
            """
            display(df.describe(include="all").T)
            """
        ),
        markdown("### Data Quality Checks"),
        code(
            """
            expected_columns = [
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

            # These checks catch issues that would invalidate churn or price modeling:
            # missing columns, duplicated customers, non-binary target values, and
            # impossible numeric ranges.
            validation = pd.DataFrame(
                [
                    {"check": "expected columns present", "value": sorted(set(expected_columns) - set(df.columns)) or "all present", "passed": set(expected_columns).issubset(df.columns)},
                    {"check": "no unexpected columns", "value": sorted(set(df.columns) - set(expected_columns)) or "none", "passed": set(df.columns).issubset(expected_columns)},
                    {"check": "customer_id unique", "value": df["customer_id"].nunique(), "passed": df["customer_id"].is_unique},
                    {"check": "duplicate rows", "value": int(df.duplicated().sum()), "passed": int(df.duplicated().sum()) == 0},
                    {"check": "target binary", "value": sorted(df[TARGET].dropna().unique()), "passed": set(df[TARGET].dropna().unique()) <= {0, 1}},
                    {"check": "age plausible", "value": f"{df['age'].min()} to {df['age'].max()}", "passed": df["age"].between(18, 100).all()},
                    {"check": "tenure non-negative", "value": f"{df['tenure_months'].min()} to {df['tenure_months'].max()}", "passed": (df["tenure_months"] >= 0).all()},
                    {"check": "price positive", "value": f"{df['monthly_price_sek'].min()} to {df['monthly_price_sek'].max()}", "passed": (df["monthly_price_sek"] > 0).all()},
                    {"check": "usage non-negative", "value": f"{df['avg_monthly_gb'].min()} to {df['avg_monthly_gb'].max()}", "passed": (df["avg_monthly_gb"] >= 0).all()},
                ]
            )

            # Missingness is reviewed separately so we know whether imputation is
            # a real modeling concern or just a pipeline safeguard.
            missingness = (
                df.isna()
                .sum()
                .rename("missing")
                .to_frame()
                .assign(missing_rate=lambda x: x["missing"] / len(df))
                .reset_index(names="column")
            )

            display(validation)
            display(missingness)
            """
        ),
        markdown("### Target And Simple Value Counts"),
        code(
            """
            # Start with the overall target balance before slicing by plan or price.
            target_summary = pd.DataFrame(
                {
                    "customers": df[TARGET].value_counts().sort_index(),
                    "share": df[TARGET].value_counts(normalize=True).sort_index(),
                }
            )
            target_summary.index = target_summary.index.map({0: "retained_90d", 1: "churned_90d"})
            display(target_summary)

            for column in ["plan_type", "region", "contract_type", "autopay", "got_promo_2024"]:
                print(f"\\n{column}")
                display(df[column].value_counts(dropna=False).to_frame("customers"))
            """
        ),
        markdown(
            """
            ## 2. Exploratory Data Analysis

            Before modeling, I want the notebook to show the simple patterns a reviewer would naturally ask for: plan mix, price distributions, Standard-only churn by price band, and the main customer traits that could confound the raw price/churn relationship.
            """
        ),
        code(
            """
            def add_review_features(input_df: pd.DataFrame) -> pd.DataFrame:
                # These bands are only for readable EDA tables and plots.
                # Model features are defined separately below.
                out = input_df.copy()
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
                out["price_band"] = pd.cut(
                    out["monthly_price_sek"],
                    bins=[-np.inf, 199, 229, 249, 269, 289, np.inf],
                    labels=["<=199", "200-229", "230-249", "250-269", "270-289", "290+"],
                ).astype(str)
                out["autopay"] = out["autopay"].astype(int)
                out["got_promo_2024"] = out["got_promo_2024"].astype(int)
                return out

            def churn_rate_table(input_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
                # Reuse one simple aggregation so every EDA table has the same
                # denominator, churn count, and churn-rate format.
                return (
                    input_df.groupby(group_cols, observed=True)[TARGET]
                    .agg(customers="size", churned="sum", churn_rate="mean")
                    .reset_index()
                    .sort_values(group_cols)
                )

            eda = add_review_features(df)
            standard = eda[eda["plan_type"].eq("Standard")].copy()
            """
        ),
        code(
            """
            display(churn_rate_table(eda, ["plan_type"]))
            display(churn_rate_table(standard, ["price_band"]))
            display(churn_rate_table(standard, ["contract_type"]))
            display(churn_rate_table(standard, ["tenure_band"]))
            display(churn_rate_table(standard, ["got_promo_2024"]))
            display(churn_rate_table(standard, ["autopay"]))
            display(churn_rate_table(standard, ["usage_band"]))
            display(churn_rate_table(standard, ["region"]))
            """
        ),
        code(
            """
            # The chart set is intentionally small: each visual supports the
            # pricing question or explains a control needed in the model.
            fig, axes = plt.subplots(2, 2, figsize=(14, 9))

            plan_churn = churn_rate_table(eda, ["plan_type"])
            sns.barplot(data=plan_churn, x="plan_type", y="churn_rate", ax=axes[0, 0], color="#3b82f6")
            axes[0, 0].set_title("Observed 90-day churn by plan")
            axes[0, 0].set_ylabel("Churn rate")
            axes[0, 0].yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")

            sns.histplot(
                data=eda,
                x="monthly_price_sek",
                hue="plan_type",
                bins=35,
                stat="density",
                common_norm=False,
                element="step",
                ax=axes[0, 1],
            )
            axes[0, 1].set_title("Monthly price distribution by plan")
            axes[0, 1].set_xlabel("Monthly price, SEK")

            standard_price = churn_rate_table(standard, ["price_band"])
            sns.pointplot(data=standard_price, x="price_band", y="churn_rate", ax=axes[1, 0], color="#2563eb")
            axes[1, 0].set_title("Standard churn by current price band")
            axes[1, 0].set_xlabel("Current monthly price band, SEK")
            axes[1, 0].set_ylabel("Churn rate")
            axes[1, 0].yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")

            tenure_contract = churn_rate_table(standard, ["tenure_band", "contract_type"])
            sns.barplot(data=tenure_contract, x="tenure_band", y="churn_rate", hue="contract_type", ax=axes[1, 1])
            axes[1, 1].set_title("Standard churn by tenure and contract")
            axes[1, 1].set_xlabel("Tenure band")
            axes[1, 1].set_ylabel("Churn rate")
            axes[1, 1].yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")

            plt.tight_layout()
            plt.show()
            """
        ),
        markdown("### Confounding Checks"),
        code(
            """
            # Raw price bands are not causal. This table checks whether customers
            # in different price bands also differ on churn-relevant traits.
            standard["is_monthly_contract"] = standard["contract_type"].eq("monthly").astype(int)
            confounding = (
                standard.groupby("price_band", observed=True)
                .agg(
                    customers=("customer_id", "size"),
                    churn_rate=(TARGET, "mean"),
                    avg_tenure_months=("tenure_months", "mean"),
                    monthly_contract_share=("is_monthly_contract", "mean"),
                    promo_share=("got_promo_2024", "mean"),
                    autopay_share=("autopay", "mean"),
                    avg_usage_gb=("avg_monthly_gb", "mean"),
                    avg_age=("age", "mean"),
                )
                .reset_index()
            )
            display(confounding)

            heatmap_data = confounding.set_index("price_band")[
                ["churn_rate", "avg_tenure_months", "monthly_contract_share", "promo_share", "autopay_share", "avg_usage_gb"]
            ].T
            fig, ax = plt.subplots(figsize=(10, 4))
            sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="Blues", ax=ax)
            ax.set_title("Standard price bands are mixed with customer traits")
            ax.set_xlabel("Current monthly price band, SEK")
            ax.set_ylabel("")
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            EDA takeaway: Standard has enough within-plan price variation to model a price scenario, but raw churn by price band is not causal. Price bands differ by tenure, contract mix, promo status, autopay, and usage, so the decision model needs controls and explicit uncertainty.
            """
        ),
        markdown("## 3. Feature Engineering"),
        code(
            """
            def add_model_features(input_df: pd.DataFrame, plan_medians: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
                # Feature engineering is kept visible because the price decision
                # depends on how price, usage, tenure, and contract status enter
                # the model. Plan medians are learned from training data when used
                # in a train/validation workflow.
                out = add_review_features(input_df)
                if plan_medians is None:
                    plan_medians = out.groupby("plan_type", observed=True)["monthly_price_sek"].median()

                allowance = {"Basic": 10.0, "Standard": 20.0, "Premium": np.nan}
                # Usage relative to allowance is a value-for-money proxy for Basic
                # and Standard. Premium has no fixed allowance here, so it is set
                # to zero after division.
                out["plan_allowance_gb"] = out["plan_type"].map(allowance)
                out["usage_to_allowance"] = (out["avg_monthly_gb"] / out["plan_allowance_gb"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                out["price_vs_plan_median"] = out["monthly_price_sek"] - out["plan_type"].map(plan_medians)
                out["price_vs_standard_nominal"] = np.where(out["plan_type"].eq("Standard"), out["monthly_price_sek"] - STANDARD_NOMINAL_PRICE, 0)
                out["is_standard"] = out["plan_type"].eq("Standard").astype(int)
                out["is_monthly_contract"] = out["contract_type"].eq("monthly").astype(int)
                out["new_customer_flag"] = out["tenure_months"].le(3).astype(int)
                out["standard_high_usage_flag"] = (out["plan_type"].eq("Standard") & out["avg_monthly_gb"].ge(18)).astype(int)
                out["standard_low_usage_flag"] = (out["plan_type"].eq("Standard") & out["avg_monthly_gb"].lt(5)).astype(int)

                out["price_x_standard"] = out["monthly_price_sek"] * out["is_standard"]
                out["price_x_monthly_contract"] = out["monthly_price_sek"] * out["is_monthly_contract"]
                out["price_x_promo"] = out["monthly_price_sek"] * out["got_promo_2024"]
                out["price_x_new_customer"] = out["monthly_price_sek"] * out["new_customer_flag"]
                out["price_x_standard_high_usage"] = out["monthly_price_sek"] * out["standard_high_usage_flag"]

                # This is the main price-response term: one unit equals 10 SEK
                # above or below the nominal 249 SEK Standard price.
                out["standard_price_centered_10sek"] = (out["monthly_price_sek"] - STANDARD_NOMINAL_PRICE) / 10.0
                out["standard_price_x_monthly_contract"] = out["standard_price_centered_10sek"] * out["is_monthly_contract"]
                out["standard_price_x_promo"] = out["standard_price_centered_10sek"] * out["got_promo_2024"]
                out["standard_price_x_new_customer"] = out["standard_price_centered_10sek"] * out["new_customer_flag"]
                out["standard_price_x_low_usage"] = out["standard_price_centered_10sek"] * out["standard_low_usage_flag"]
                out["standard_price_x_high_usage"] = out["standard_price_centered_10sek"] * out["standard_high_usage_flag"]
                return out, plan_medians

            broad_numeric = [
                "age", "tenure_months", "monthly_price_sek", "avg_monthly_gb", "price_vs_plan_median",
                "price_vs_standard_nominal", "usage_to_allowance", "price_x_standard", "price_x_monthly_contract",
                "price_x_promo", "price_x_new_customer", "price_x_standard_high_usage",
            ]
            broad_categorical = ["region", "plan_type", "contract_type", "tenure_band", "usage_band"]
            broad_binary = ["autopay", "got_promo_2024", "is_standard", "is_monthly_contract", "new_customer_flag", "standard_high_usage_flag", "standard_low_usage_flag"]

            standard_numeric = [
                "age", "tenure_months", "avg_monthly_gb", "standard_price_centered_10sek",
                "standard_price_x_monthly_contract", "standard_price_x_promo", "standard_price_x_new_customer",
                "standard_price_x_low_usage", "standard_price_x_high_usage",
            ]
            standard_categorical = ["region", "contract_type", "tenure_band", "usage_band"]
            standard_binary = ["autopay", "got_promo_2024", "is_monthly_contract", "new_customer_flag", "standard_high_usage_flag", "standard_low_usage_flag"]

            feature_dictionary = pd.DataFrame(
                [
                    {"feature": "standard_price_centered_10sek", "type": "numeric", "definition": "(monthly price - 249) / 10 for Standard customers", "reason": "Main interpretable price-response term"},
                    {"feature": "standard_price_x_monthly_contract", "type": "interaction", "definition": "price term x monthly contract flag", "reason": "Monthly contracts may churn faster after price changes"},
                    {"feature": "standard_price_x_promo", "type": "interaction", "definition": "price term x 2024 promo flag", "reason": "Promotion customers may respond differently to price"},
                    {"feature": "standard_price_x_new_customer", "type": "interaction", "definition": "price term x tenure <= 3 months", "reason": "New customers have less switching friction"},
                    {"feature": "standard_price_x_low_usage", "type": "interaction", "definition": "price term x usage below 5GB", "reason": "Low-usage customers may see weaker value"},
                    {"feature": "standard_price_x_high_usage", "type": "interaction", "definition": "price term x usage at least 18GB", "reason": "High-usage customers may perceive more value"},
                    {"feature": "tenure_band, usage_band, region, contract_type", "type": "controls", "definition": "Observed customer traits", "reason": "Controls for visible confounding from EDA"},
                ]
            )
            display(feature_dictionary)
            """
        ),
        markdown("## 4. Modeling Setup"),
        code(
            """
            def make_preprocessor(numeric_features: list[str], categorical_features: list[str], binary_features: list[str]) -> ColumnTransformer:
                # Preprocessing is inside the sklearn pipeline so imputation,
                # scaling, and one-hot encoding are fit only on training folds.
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
                        ("num", numeric_pipe, numeric_features),
                        ("cat", categorical_pipe, categorical_features),
                        ("bin", "passthrough", binary_features),
                    ],
                    verbose_feature_names_out=False,
                )

            def metric_row(model_name: str, split: str, y_true: pd.Series, proba: np.ndarray) -> dict:
                # Use both ranking metrics and probability-quality metrics because
                # the downstream revenue simulation depends on calibrated risk.
                return {
                    "model": model_name,
                    "split": split,
                    "roc_auc": roc_auc_score(y_true, proba),
                    "average_precision": average_precision_score(y_true, proba),
                    "log_loss": log_loss(y_true, proba, labels=[0, 1]),
                    "brier_score": brier_score_loss(y_true, proba),
                }

            def calibration_table(y_true: pd.Series, proba: np.ndarray, bins: int = 10) -> pd.DataFrame:
                tmp = pd.DataFrame({"actual": y_true.to_numpy(), "predicted": proba})
                tmp["bin"] = pd.qcut(tmp["predicted"], q=bins, duplicates="drop")
                return (
                    tmp.groupby("bin", observed=True)
                    .agg(customers=("actual", "size"), predicted_churn=("predicted", "mean"), actual_churn=("actual", "mean"))
                    .reset_index()
                    .assign(bin=lambda x: x["bin"].astype(str))
                )

            def evaluate_pipeline(
                name: str,
                model,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_valid: pd.DataFrame,
                y_valid: pd.Series,
            ) -> tuple[object, list[dict]]:
                model.fit(X_train, y_train)
                return model, [
                    metric_row(name, "train", y_train, model.predict_proba(X_train)[:, 1]),
                    metric_row(name, "validation", y_valid, model.predict_proba(X_valid)[:, 1]),
                ]
            """
        ),
        markdown(
            """
            The main decision model is the Standard-only price-response logistic regression. It is intentionally interpretable: one centered price term, selected price interactions, and customer controls from the EDA.

            LightGBM is used as a flexible benchmark. It is useful for checking whether a more complex model materially changes predictive performance, but it is not the primary decision model because the stakeholder needs a defendable price-response estimate, not only a churn leaderboard model.
            """
        ),
        code(
            """
            # The decision model is trained only on Standard customers because the
            # business action changes the Standard 20GB price.
            standard_raw = df[df["plan_type"].eq("Standard")].copy()
            standard_train_raw, standard_valid_raw = train_test_split(
                standard_raw,
                test_size=0.2,
                random_state=RANDOM_STATE,
                stratify=standard_raw[TARGET],
            )
            standard_train, standard_plan_medians = add_model_features(standard_train_raw)
            standard_valid, _ = add_model_features(standard_valid_raw, standard_plan_medians)

            X_standard_train = standard_train[standard_numeric + standard_categorical + standard_binary]
            y_standard_train = standard_train[TARGET]
            X_standard_valid = standard_valid[standard_numeric + standard_categorical + standard_binary]
            y_standard_valid = standard_valid[TARGET]

            # Main decision model: interpretable logistic regression with one
            # centered price term and a small set of pre-specified interactions.
            standard_price_model = Pipeline(
                [
                    ("preprocess", make_preprocessor(standard_numeric, standard_categorical, standard_binary)),
                    ("model", LogisticRegression(max_iter=5_000, C=0.5, solver="lbfgs", random_state=RANDOM_STATE)),
                ]
            )

            base_rate_model = DummyClassifier(strategy="prior")

            fitted_standard_model, standard_metric_rows = evaluate_pipeline(
                "standard_price_response",
                standard_price_model,
                X_standard_train,
                y_standard_train,
                X_standard_valid,
                y_standard_valid,
            )
            fitted_base, base_rows = evaluate_pipeline(
                "standard_base_rate",
                base_rate_model,
                X_standard_train,
                y_standard_train,
                X_standard_valid,
                y_standard_valid,
            )

            standard_metrics = pd.DataFrame(base_rows + standard_metric_rows)
            display(standard_metrics)
            """
        ),
        markdown("### Cross-Validation For The Standard Price-Response Model"),
        code(
            """
            # Cross-validation checks whether the Standard model is stable beyond
            # one lucky train/validation split.
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            scoring = {
                "roc_auc": "roc_auc",
                "average_precision": "average_precision",
                "neg_log_loss": "neg_log_loss",
                "neg_brier_score": "neg_brier_score",
            }
            standard_cv = cross_validate(
                standard_price_model,
                X_standard_train,
                y_standard_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                return_train_score=True,
            )
            standard_cv_metrics = pd.DataFrame(
                {
                    "fold": np.arange(1, 6),
                    "train_roc_auc": standard_cv["train_roc_auc"],
                    "valid_roc_auc": standard_cv["test_roc_auc"],
                    "train_average_precision": standard_cv["train_average_precision"],
                    "valid_average_precision": standard_cv["test_average_precision"],
                    "train_log_loss": -standard_cv["train_neg_log_loss"],
                    "valid_log_loss": -standard_cv["test_neg_log_loss"],
                    "train_brier_score": -standard_cv["train_neg_brier_score"],
                    "valid_brier_score": -standard_cv["test_neg_brier_score"],
                }
            )
            display(standard_cv_metrics)
            display(standard_cv_metrics.drop(columns="fold").agg(["mean", "std"]).T)
            """
        ),
        markdown("### LightGBM Benchmark"),
        code(
            """
            # The broad all-plan models are benchmarks. They test whether a more
            # flexible churn model materially improves prediction, but they are
            # not the primary price-decision model.
            train_raw, valid_raw = train_test_split(
                df,
                test_size=0.2,
                random_state=RANDOM_STATE,
                stratify=df[TARGET],
            )
            train, plan_medians = add_model_features(train_raw)
            valid, _ = add_model_features(valid_raw, plan_medians)
            X_train = train[broad_numeric + broad_categorical + broad_binary]
            y_train = train[TARGET]
            X_valid = valid[broad_numeric + broad_categorical + broad_binary]
            y_valid = valid[TARGET]

            broad_logistic = Pipeline(
                [
                    ("preprocess", make_preprocessor(broad_numeric, broad_categorical, broad_binary)),
                    ("model", LogisticRegression(max_iter=5_000, C=0.4, solver="lbfgs", random_state=RANDOM_STATE)),
                ]
            )
            lightgbm = Pipeline(
                [
                    ("preprocess", make_preprocessor(broad_numeric, broad_categorical, broad_binary)),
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
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                            verbose=-1,
                        ),
                    ),
                ]
            )

            broad_metric_rows = []
            for model_name, model in [("broad_logistic", broad_logistic), ("lightgbm", lightgbm)]:
                fitted, rows = evaluate_pipeline(model_name, model, X_train, y_train, X_valid, y_valid)
                broad_metric_rows.extend(rows)
                if model_name == "lightgbm":
                    fitted_lgbm = fitted
                if model_name == "broad_logistic":
                    fitted_broad_logistic = fitted

            model_comparison = pd.concat([standard_metrics, pd.DataFrame(broad_metric_rows)], ignore_index=True)
            display(model_comparison)
            """
        ),
        markdown("## 5. Model Calibration And Interpretation"),
        code(
            """
            # Calibration compares predicted churn to actual churn in validation
            # risk buckets. Good calibration matters for revenue simulation.
            standard_valid_proba = fitted_standard_model.predict_proba(X_standard_valid)[:, 1]
            standard_calibration = calibration_table(y_standard_valid, standard_valid_proba)
            display(standard_calibration)

            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
            ax.plot(standard_calibration["predicted_churn"], standard_calibration["actual_churn"], marker="o", color="#2563eb", label="Validation deciles")
            ax.set_title("Standard price-response model calibration")
            ax.set_xlabel("Predicted churn")
            ax.set_ylabel("Actual churn")
            ax.legend()
            plt.tight_layout()
            plt.show()
            """
        ),
        code(
            """
            # Coefficients explain the model directionally. Scenario simulation
            # below is easier for stakeholders to interpret than raw coefficients.
            preprocessor = fitted_standard_model.named_steps["preprocess"]
            model = fitted_standard_model.named_steps["model"]
            standard_coefficients = (
                pd.DataFrame(
                    {
                        "feature": preprocessor.get_feature_names_out(),
                        "coefficient": model.coef_[0],
                    }
                )
                .assign(abs_coefficient=lambda x: x["coefficient"].abs(), odds_ratio_per_scaled_unit=lambda x: np.exp(x["coefficient"]))
                .sort_values("abs_coefficient", ascending=False)
            )
            display(standard_coefficients.head(25))

            lgbm_importance = (
                pd.DataFrame(
                    {
                        "feature": fitted_lgbm.named_steps["preprocess"].get_feature_names_out(),
                        "importance_gain": fitted_lgbm.named_steps["model"].booster_.feature_importance(importance_type="gain"),
                        "importance_split": fitted_lgbm.named_steps["model"].booster_.feature_importance(importance_type="split"),
                    }
                )
                .sort_values("importance_gain", ascending=False)
            )
            display(lgbm_importance.head(20))
            """
        ),
        markdown(
            """
            Coefficients are useful directionally, but the business question is better answered with customer-level scenario simulation: predict each Standard customer's churn risk at the current price, then predict it again after adding 29 SEK and recomputing price features.
            """
        ),
        markdown("## 6. 29 SEK Scenario Simulation"),
        code(
            """
            def predict_standard_churn(model: Pipeline, input_df: pd.DataFrame) -> np.ndarray:
                # Recompute features after changing price, then predict churn with
                # the same fitted Standard-only model.
                featured, _ = add_model_features(input_df)
                X = featured[standard_numeric + standard_categorical + standard_binary]
                return model.predict_proba(X)[:, 1]

            # Use the already validated Standard-only model for the business
            # scenario. This keeps the recommendation tied to the same model whose
            # holdout and cross-validation metrics were shown above.
            decision_model = fitted_standard_model

            # Scenario: add 29 SEK to each current Standard price.
            scenario = standard_raw.copy()
            scenario["monthly_price_sek"] += PRICE_INCREASE

            standard_sim = standard_raw.copy()
            standard_sim["new_price_sek"] = standard_sim["monthly_price_sek"] + PRICE_INCREASE
            standard_sim["baseline_churn_prob"] = predict_standard_churn(decision_model, standard_raw)
            standard_sim["treatment_churn_prob"] = predict_standard_churn(decision_model, scenario)
            standard_sim["churn_uplift"] = standard_sim["treatment_churn_prob"] - standard_sim["baseline_churn_prob"]
            standard_sim["price_band"] = add_review_features(standard_sim)["price_band"]

            def expected_revenue(price: pd.Series, churn_prob: pd.Series, horizon_months: float) -> pd.Series:
                # If a customer churns within the 90-day outcome window, assume
                # churn happens halfway through the window for revenue timing.
                lost_months_if_90d_churn = max(horizon_months - 1.5, 0.0)
                return price * (horizon_months - churn_prob * lost_months_if_90d_churn)

            def scenario_summary(horizon_months: float) -> dict:
                # Decompose net impact into gross price uplift and incremental
                # churn loss, then scale the sample to 1.8M Standard subscribers.
                baseline_revenue = expected_revenue(standard_sim["monthly_price_sek"], standard_sim["baseline_churn_prob"], horizon_months)
                treatment_revenue = expected_revenue(standard_sim["new_price_sek"], standard_sim["treatment_churn_prob"], horizon_months)
                no_incremental_churn = expected_revenue(standard_sim["new_price_sek"], standard_sim["baseline_churn_prob"], horizon_months)
                scale = STANDARD_SUBSCRIBERS / len(standard_sim)
                lost_months = max(horizon_months - 1.5, 0.0)
                break_even_uplift = (no_incremental_churn - baseline_revenue).sum() / (standard_sim["new_price_sek"].sum() * lost_months)
                return {
                    "horizon_months": horizon_months,
                    "sample_customers": len(standard_sim),
                    "scaled_customers": STANDARD_SUBSCRIBERS,
                    "baseline_churn": standard_sim["baseline_churn_prob"].mean(),
                    "treatment_churn": standard_sim["treatment_churn_prob"].mean(),
                    "churn_uplift_pp": standard_sim["churn_uplift"].mean() * 100,
                    "incremental_churn_scaled": standard_sim["churn_uplift"].sum() * scale,
                    "gross_price_uplift_scaled_sek": (no_incremental_churn - baseline_revenue).sum() * scale,
                    "incremental_churn_loss_scaled_sek": (treatment_revenue - no_incremental_churn).sum() * scale,
                    "net_impact_scaled_sek": (treatment_revenue - baseline_revenue).sum() * scale,
                    "avg_net_impact_per_customer_sek": (treatment_revenue - baseline_revenue).mean(),
                    "break_even_churn_uplift_pp": break_even_uplift * 100,
                }

            scenario_results = pd.DataFrame([scenario_summary(3), scenario_summary(12)])
            display(scenario_results)
            """
        ),
        code(
            """
            marginal_segments = {
                "all_standard": standard_sim.index == standard_sim.index,
                "monthly_contract": standard_sim["contract_type"].eq("monthly"),
                "12mo_contract": standard_sim["contract_type"].eq("12mo"),
                "24mo_contract": standard_sim["contract_type"].eq("24mo"),
                "new_customer_0_3m": standard_sim["tenure_months"].le(3),
                "tenure_13m_plus": standard_sim["tenure_months"].ge(13),
                "promo_2024": standard_sim["got_promo_2024"].eq(1),
                "no_promo_2024": standard_sim["got_promo_2024"].eq(0),
                "non_autopay": standard_sim["autopay"].eq(0),
                "autopay": standard_sim["autopay"].eq(1),
                "low_usage_lt5gb": standard_sim["avg_monthly_gb"].lt(5),
                "high_usage_ge18gb": standard_sim["avg_monthly_gb"].ge(18),
            }

            marginal_rows = []
            for segment, mask in marginal_segments.items():
                subset = standard_sim.loc[mask]
                if subset.empty:
                    continue
                marginal_rows.append(
                    {
                        "segment": segment,
                        "customers": len(subset),
                        "baseline_churn": subset["baseline_churn_prob"].mean(),
                        "scenario_churn": subset["treatment_churn_prob"].mean(),
                        "churn_uplift_pp": subset["churn_uplift"].mean() * 100,
                        "additional_churners_per_100k": subset["churn_uplift"].mean() * 100_000,
                    }
                )

            marginal_effects = pd.DataFrame(marginal_rows).sort_values("churn_uplift_pp", ascending=False)
            display(marginal_effects)
            """
        ),
        markdown("### Uncertainty And Sensitivity"),
        code(
            """
            # Bootstrap customer rows to show uncertainty from customer mix while
            # holding the fitted model fixed. This is not full causal uncertainty.
            rng = np.random.default_rng(RANDOM_STATE)
            bootstrap_rows = []
            scale = STANDARD_SUBSCRIBERS / len(standard_sim)
            for _ in range(300):
                sample = standard_sim.iloc[rng.integers(0, len(standard_sim), size=len(standard_sim))]
                annual = expected_revenue(sample["new_price_sek"], sample["treatment_churn_prob"], 12) - expected_revenue(sample["monthly_price_sek"], sample["baseline_churn_prob"], 12)
                ninety = expected_revenue(sample["new_price_sek"], sample["treatment_churn_prob"], 3) - expected_revenue(sample["monthly_price_sek"], sample["baseline_churn_prob"], 3)
                bootstrap_rows.append(
                    {
                        "churn_uplift_pp": sample["churn_uplift"].mean() * 100,
                        "incremental_churn_scaled": sample["churn_uplift"].sum() * scale,
                        "net_90d_revenue_scaled_sek": ninety.sum() * scale,
                        "net_annual_revenue_scaled_sek": annual.sum() * scale,
                    }
                )

            bootstrap = pd.DataFrame(bootstrap_rows)
            intervals = (
                bootstrap.quantile([0.05, 0.50, 0.95])
                .T
                .reset_index(names="metric")
                .rename(columns={0.05: "p05", 0.5: "p50", 0.95: "p95"})
            )
            display(intervals)

            # Sensitivity cases stress-test the decision against larger churn
            # reactions, partial eligibility, margin assumptions, and retention cost.
            sensitivity_rows = []
            for case, multiplier, horizon_months, realization_rate, revenue_multiplier, extra_cost in [
                ("zero_price_effect", 0.0, 12, 1.0, 1.0, 0),
                ("optimistic_0_75x", 0.75, 12, 1.0, 1.0, 0),
                ("base_1x", 1.0, 12, 1.0, 1.0, 0),
                ("downside_2x", 2.0, 12, 1.0, 1.0, 0),
                ("severe_5x", 5.0, 12, 1.0, 1.0, 0),
                ("eligible_80pct", 1.0, 12, 0.8, 1.0, 0),
                ("contribution_margin_70pct", 1.0, 12, 1.0, 0.7, 0),
                ("retention_cost_75sek", 1.0, 12, 1.0, 1.0, 75),
                ("short_horizon_90d", 1.0, 3, 1.0, 1.0, 0),
            ]:
                adjusted_treatment_churn = (standard_sim["baseline_churn_prob"] + standard_sim["churn_uplift"] * multiplier).clip(0, 1)
                baseline = expected_revenue(standard_sim["monthly_price_sek"], standard_sim["baseline_churn_prob"], horizon_months)
                treatment = expected_revenue(standard_sim["new_price_sek"], adjusted_treatment_churn, horizon_months)
                net = (treatment - baseline) * revenue_multiplier - extra_cost
                sensitivity_rows.append(
                    {
                        "case": case,
                        "horizon_months": horizon_months,
                        "churn_uplift_pp": (adjusted_treatment_churn - standard_sim["baseline_churn_prob"]).mean() * 100,
                        "net_revenue_scaled_sek": net.sum() * scale * realization_rate,
                        "avg_revenue_lift_per_customer_sek": net.mean() * realization_rate,
                    }
                )

            sensitivity = pd.DataFrame(sensitivity_rows)
            display(sensitivity)
            """
        ),
        markdown("## 7. Commercial Segments"),
        code(
            """
            # Segment rules translate model output into business actions. They are
            # intentionally simple enough for commercial teams to execute.
            segment_work = standard_sim.copy()
            segment_work["commercial_segment"] = np.select(
                [
                    segment_work["contract_type"].eq("monthly") & segment_work["tenure_months"].le(12),
                    segment_work["avg_monthly_gb"].lt(5),
                    segment_work["got_promo_2024"].eq(1),
                    segment_work["autopay"].eq(1) & segment_work["tenure_months"].ge(13),
                ],
                [
                    "high_risk_monthly_newer",
                    "low_usage_value_risk",
                    "promo_customers",
                    "lower_risk_autopay_tenured",
                ],
                default="core_standard",
            )
            annual_lift = expected_revenue(segment_work["new_price_sek"], segment_work["treatment_churn_prob"], 12) - expected_revenue(segment_work["monthly_price_sek"], segment_work["baseline_churn_prob"], 12)
            segment_work["annual_revenue_lift"] = annual_lift

            segments = (
                segment_work.groupby("commercial_segment", observed=True)
                .agg(
                    sample_customers=("customer_id", "size"),
                    baseline_churn=("baseline_churn_prob", "mean"),
                    treatment_churn=("treatment_churn_prob", "mean"),
                    churn_uplift_pp=("churn_uplift", lambda x: x.mean() * 100),
                    avg_annual_revenue_lift_per_customer=("annual_revenue_lift", "mean"),
                    annual_revenue_lift_sample=("annual_revenue_lift", "sum"),
                )
                .reset_index()
            )
            segments["scaled_customers"] = segments["sample_customers"] * STANDARD_SUBSCRIBERS / len(segment_work)
            segments["annual_revenue_lift_scaled_sek"] = segments["annual_revenue_lift_sample"] * STANDARD_SUBSCRIBERS / len(segment_work)
            segments["recommended_action"] = np.select(
                [
                    segments["churn_uplift_pp"].gt(2.5),
                    segments["avg_annual_revenue_lift_per_customer"].lt(150),
                    segments["churn_uplift_pp"].lt(1.5),
                ],
                ["test_or_mitigate_separately", "monitor_or_exclude", "include_in_test"],
                default="include_with_guardrails",
            )
            display(segments.sort_values("annual_revenue_lift_scaled_sek", ascending=False))
            """
        ),
        markdown("## 8. Stakeholder Recommendation"),
        code(
            """
            # Pull the scenario values into plain-language stakeholder text.
            # Churn is a 90-day outcome, so use the 90-day row for churn numbers.
            # Use the 12-month row only for annualized revenue planning.
            annual_result = scenario_results.loc[scenario_results["horizon_months"].eq(12)].iloc[0]
            ninety_result = scenario_results.loc[scenario_results["horizon_months"].eq(3)].iloc[0]

            display(Markdown(
                f'''
                **Recommendation:** test the 29 SEK increase before a broad rollout.

                The model estimates that if we raise the Standard 20GB price by 29 SEK, some extra customers will churn. 90-day churn moves from **{ninety_result["baseline_churn"]:.1%}** to **{ninety_result["treatment_churn"]:.1%}**, an uplift of **{ninety_result["churn_uplift_pp"]:.2f} percentage points**. Scaled to **{STANDARD_SUBSCRIBERS:,}** Standard subscribers, that is about **{ninety_result["incremental_churn_scaled"]:,.0f} additional churners** over the 90-day churn window.

                But the extra revenue from customers who stay is larger than the modeled revenue lost from extra churn. The modeled 90-day net impact is **{ninety_result["net_impact_scaled_sek"] / 1_000_000:,.1f}M SEK**. If we use the same 90-day churn model for a 12-month planning view, the annualized estimate is **{annual_result["net_impact_scaled_sek"] / 1_000_000:,.1f}M SEK**. That annualized number is a planning scenario, not a measured annual result.

                I would not ask leadership to roll this out to all Standard customers from historical data alone. Customers already paying different prices may differ in tenure, contract type, promo status, usage, and autopay. Even after controlling for these things, the model does not prove that price caused the churn difference.

                So the next step is a randomized Q2 experiment: assign some eligible Standard customers to the 29 SEK increase, keep a control group at the current price, and compare churn, net revenue, complaints, downgrades, payment failures, and support contacts.

                The rollout decision should be based on net revenue and customer risk. Roll out only if the test shows positive net revenue and no unacceptable damage in important groups such as newer monthly-contract customers, low-usage customers, promo customers, and non-autopay customers.
                '''
            ))
            """
        ),
        markdown("## 9. Validation Experiment"),
        code(
            """
            # Approximate sample size for a churn guardrail. The experiment should
            # ultimately be powered on net revenue as well, but churn is the clearest
            # customer-risk metric for leadership.
            baseline_churn = annual_result["baseline_churn"]
            detectable_churn = min(baseline_churn + 0.011, 0.99)
            effect_size = proportion_effectsize(baseline_churn, detectable_churn)
            sample_per_arm = NormalIndPower().solve_power(
                effect_size=effect_size,
                alpha=0.05,
                power=0.80,
                ratio=1.0,
                alternative="two-sided",
            )

            experiment = pd.DataFrame(
                [
                    {"design_item": "population", "recommendation": "Eligible Standard 20GB customers, excluding customers with operational or regulatory constraints."},
                    {"design_item": "randomization", "recommendation": "Customer-level randomization, stratified by churn risk, contract type, tenure band, current price band, and promo status."},
                    {"design_item": "treatment", "recommendation": "29 SEK monthly price increase with the planned customer communication."},
                    {"design_item": "control", "recommendation": "Current price and current communication."},
                    {"design_item": "duration", "recommendation": "At least 90 days after the first billed price change, with weekly guardrail monitoring."},
                    {"design_item": "primary KPI", "recommendation": "Net revenue per assigned customer on an intent-to-treat basis."},
                    {"design_item": "secondary KPIs", "recommendation": "90-day churn, downgrade or migration, complaints, support contacts, payment failures, and credits."},
                    {"design_item": "sample size", "recommendation": f"About {np.ceil(sample_per_arm):,.0f} customers per arm to detect roughly a 1.1 pp churn movement from the modeled baseline at 80% power."},
                    {"design_item": "ship rule", "recommendation": "Ship only if net revenue lower confidence bound is above zero and churn, complaint, downgrade, and payment guardrails remain inside thresholds."},
                    {"design_item": "stop rule", "recommendation": f"Stop or redesign if aggregate churn uplift exceeds 2.0 pp, priority segment uplift exceeds 3.0 pp, or churn approaches the modeled break-even uplift of {annual_result['break_even_churn_uplift_pp']:.2f} pp."},
                ]
            )
            display(experiment)
            """
        ),
        markdown(
            """
            ## Final Answer

            The model estimates that raising the Standard 20GB price by 29 SEK will make some extra customers churn. So the price increase is not risk-free.

            But the extra revenue from customers who stay is larger than the modeled revenue lost from the extra churn. That means the idea looks financially attractive in the historical data.

            However, the historical data is observational. Customers already paying different prices may differ in tenure, contract type, promo status, usage, autopay, and other traits. Even after controlling for those things, we cannot be fully sure that price itself caused the churn difference.

            So I would not roll this out to all 1.8M Standard customers immediately. I would run a randomized Q2 experiment: assign some eligible Standard customers to the 29 SEK increase, keep a control group at the current price, and compare churn, revenue, complaints, downgrades, payment failures, and support contacts.

            The final rollout decision should be based on whether the test shows positive net revenue without unacceptable customer damage. Even if the average result is positive, we should stop, adjust, or segment the rollout if specific groups react badly, especially newer monthly-contract customers, low-usage customers, promo customers, or non-autopay customers.
            """
        ),
    ]
    return nb


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(), NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
