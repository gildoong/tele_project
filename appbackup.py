"""
Streamlit PoC for telecom churn prediction pipeline.
Upload → preprocess → inference (SageMaker placeholder) → stats dashboard.
"""

from __future__ import annotations

import io
import json
import os
from typing import Dict, Iterable, List

try:
    import boto3  # type: ignore
except ImportError:  # pragma: no cover - runtime guard
    boto3 = None  # type: ignore

import pandas as pd
import streamlit as st


# -----------------------------------------------------------------------------
# Configuration: feature expectations
# -----------------------------------------------------------------------------
SAGEMAKER_ENDPOINT_NAME = "churn-xgb-remote-endpoint-20260112145658"
DEFAULT_REGION = os.environ.get("AWS_DEFAULT_REGION") or "ap-northeast-2"

RAW_REQUIRED_COLUMNS: List[str] = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

YES_NO_COLUMNS: List[str] = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

CATEGORY_LEVELS: Dict[str, List[str]] = {
    "gender": ["Female", "Male"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


def _expected_feature_columns() -> List[str]:
    """Return full feature list in a stable order."""
    binary_cols = ["SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    one_hot_cols: List[str] = []
    for col, levels in CATEGORY_LEVELS.items():
        one_hot_cols.extend([f"{col}_{level}" for level in levels])
    return binary_cols + numeric_cols + one_hot_cols


EXPECTED_FEATURE_COLUMNS = _expected_feature_columns()


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
def read_uploaded_file(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> pd.DataFrame:
    """Load CSV or Excel into a DataFrame."""
    name = uploaded_file.name.lower()
    buffer = io.BytesIO(uploaded_file.getvalue())
    if name.endswith(".csv"):
        return pd.read_csv(buffer)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(buffer)
    raise ValueError("Only CSV or Excel files are supported. (csv, xlsx, xls)")


# -----------------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------------
def preprocess_raw_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw telco churn data into the model's test.csv schema.
    Steps:
      1) Validate required columns.
      2) Clean numeric fields (tenure, MonthlyCharges, TotalCharges).
      3) Map Yes/No fields to 1/0.
      4) One-hot encode categorical columns with fixed category order.
      5) Drop unused columns (customerID, Churn, etc.).
      6) Reindex to the expected training column order.
    """
    df = df_raw.copy()
    df.columns = [c.strip() for c in df.columns]

    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"필수 컬럼 누락: {', '.join(missing)}")

    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[numeric_cols] = df[numeric_cols].fillna(0)

    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    yn_map = {"Yes": 1, "No": 0, "Y": 1, "N": 0, "YES": 1, "NO": 0}
    for col in YES_NO_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].map(yn_map).fillna(0).astype(int)

    cat_frames = []
    for col, levels in CATEGORY_LEVELS.items():
        series = df[col].astype(pd.CategoricalDtype(categories=levels))
        dummies = pd.get_dummies(series, prefix=col)
        cat_frames.append(dummies)
    encoded_cats = pd.concat(cat_frames, axis=1)

    features = pd.concat(
        [
            df[["SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]],
            df[["tenure", "MonthlyCharges", "TotalCharges"]],
            encoded_cats,
        ],
        axis=1,
    )

    for col in EXPECTED_FEATURE_COLUMNS:
        if col not in features.columns:
            features[col] = 0
    features = features[EXPECTED_FEATURE_COLUMNS]
    return features


# -----------------------------------------------------------------------------
# Inference placeholders
# -----------------------------------------------------------------------------
def invoke_sagemaker_endpoint(payload: List[dict], endpoint_name: str, region_name: str | None) -> List[int]:
    """
    Call SageMaker endpoint with the processed payload.
    If 호출 실패, 예외를 그대로 올려 UI에서 표시합니다.
    """
    if boto3 is None:
        raise ImportError("boto3 미설치: `pip install boto3` 후 다시 실행하세요.")
    with open("output.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    region = region_name or DEFAULT_REGION

    try:
        client = boto3.client("sagemaker-runtime", region_name=region)
        response = client.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Body=json.dumps(payload),
        )
        
    except Exception as e:
        st.error(f"엔드포인트 호출 실패: {e}")
        raise
    print(3)
    raw_body = response["Body"].read()

    # 응답 미리보기(상위 500바이트)를 UI에 표시해 디버깅
    preview = raw_body[:500]
    try:
        st.code(preview.decode("utf-8", errors="replace"), language="json")
    except Exception:
        st.code(str(preview), language="text")

    # JSON 파싱 (인코딩 문제 대비)
    try:
        text_body = raw_body.decode("utf-8")
        predictions = json.loads(text_body)
    except Exception as e:
        st.error(f"응답 파싱 실패: {e}")
        raise

    return [int(p) for p in predictions]


def predict_churn(df_processed: pd.DataFrame, endpoint_name: str, region_name: str | None) -> pd.DataFrame:
    """Add churn_prediction column based on SageMaker (placeholder) results."""
    payload = df_processed.to_dict(orient="records")
    preds = invoke_sagemaker_endpoint(payload, endpoint_name, region_name)
    df_with_preds = df_processed.copy()
    df_with_preds["churn_prediction"] = preds
    return df_with_preds


def run_prediction_from_processed(endpoint_name: str, region_name: str | None) -> pd.DataFrame:
    """Run prediction using the processed dataframe stored in session."""
    processed_df = st.session_state.get("processed_df")
    if processed_df is None:
        raise ValueError("전처리된 데이터가 없습니다.")
    with st.spinner("SageMaker 엔드포인트 호출 (placeholder) 중..."):
        df_pred = predict_churn(processed_df, endpoint_name, region_name)
    st.session_state["pred_df"] = df_pred
    return df_pred


# -----------------------------------------------------------------------------
# Analytics helpers
# -----------------------------------------------------------------------------
def compute_kpis(df: pd.DataFrame) -> Dict[str, int | float]:
    total = len(df)
    churn = int(df["churn_prediction"].sum())
    retain = total - churn
    churn_rate = round((churn / total) * 100, 2) if total else 0.0
    return {"total": total, "churn": churn, "retain": retain, "rate": churn_rate}


def segment_churn_rate(df: pd.DataFrame, column: str, bins=None, labels=None) -> pd.DataFrame:
    """Return churn rate by category or bucket."""
    if bins is not None:
        df = df.copy()
        df[column] = pd.cut(df[column], bins=bins, labels=labels, include_lowest=True)
    grouped = (
        df.groupby(column)["churn_prediction"]
        .agg(rate="mean", customers="count")
        .reset_index()
        .rename(columns={column: "segment"})
    )
    grouped["rate"] = (grouped["rate"] * 100).round(2)
    return grouped.sort_values("rate", ascending=False)


def _multi_one_hot_stats(df: pd.DataFrame, one_hot_cols: Iterable[str], labels: Iterable[str]) -> pd.DataFrame:
    """Churn rate helper for mutually exclusive one-hot encoded columns."""
    rows = []
    for col, label in zip(one_hot_cols, labels):
        subset = df[df[col] == 1]
        total = len(subset)
        churn_rate = round(subset["churn_prediction"].mean() * 100, 2) if total else 0.0
        rows.append({"segment": label, "customers": total, "rate": churn_rate})
    return pd.DataFrame(rows).sort_values("rate", ascending=False)


# -----------------------------------------------------------------------------
# UI components
# -----------------------------------------------------------------------------
def render_header():
    st.set_page_config(page_title="통신사 고객 이탈 예측 대시보드", layout="wide", page_icon="📡")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');
        html, body, [class*="css"] {font-family: 'Manrope','Noto Sans KR',sans-serif;}
        body {background: radial-gradient(circle at 25% 20%, #0f1c3a 0, #0a1026 45%, #060912 100%);}
        .main {color: #e6eefc;}
        section[data-testid="stSidebar"] {background-color: #0c1223; border-right: 1px solid rgba(255,255,255,0.06);}
        .block-container {padding-top: 1.25rem; padding-bottom: 3rem;}
        h1, h2, h3, h4 {color: #eaf1ff; font-weight: 800; letter-spacing: -0.02em;}
        .metric {background: rgba(255,255,255,0.03); padding: 14px 16px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.08);}
        .stButton>button {background: linear-gradient(120deg,#66d1ff,#7b68ff); border: none; color: #081020;
                          font-weight: 700; border-radius: 12px; padding: 0.7rem 1.35rem; box-shadow: 0 10px 30px rgba(90,209,255,0.28);}
        .stDownloadButton>button {border-radius: 12px; border: 1px solid rgba(255,255,255,0.14);}
        .card {background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
               padding: 1rem; border-radius: 16px; box-shadow: 0 12px 36px rgba(0,0,0,0.32);}
        .stTabs [role="tablist"] {gap: 0.7rem; padding-bottom: 0.35rem;}
        .stTabs [role="tab"] {
            background: rgba(255,255,255,0.04);
            border-radius: 12px;
            border: 1px solid transparent;
            padding-top: 10px; padding-bottom: 10px;
            outline: none !important;
        }
        .stTabs [role="tab"]:focus {outline: none !important; box-shadow: none !important;}
        .stTabs [role="tab"][aria-selected="true"] {
            background: linear-gradient(90deg, rgba(102,209,255,0.18), rgba(123,104,255,0.18));
            border: 1px solid rgba(123,104,255,0.45);
            box-shadow: none !important;
            outline: none !important;
        }
        .stDataFrame {border-radius: 12px; overflow: hidden; border: 1px solid rgba(255,255,255,0.08);}
        .stAlert {border-radius: 12px; border: 1px solid rgba(255,255,255,0.08);}
        [data-testid="stMetricValue"] {color: #eaf1ff;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("통신사 고객 이탈 예측 대시보드")
    st.caption("SageMaker 이탈 예측 모델 연계 PoC · Streamlit")


def render_upload_tab(endpoint_name: str, region_name: str | None):
    st.subheader("1) 데이터 업로드 & 전처리")
    st.write("Raw CSV 파일(telco_customer_churn.csv)을 업로드하면 전처리 후 학습/추론용 test.csv 스키마로 변환합니다.")
    uploaded = st.file_uploader("파일 선택 (CSV/XLSX/XLS)", type=["csv", "xlsx", "xls"])

    if not uploaded:
        st.info("샘플 컬럼: customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, InternetService, Contract, PaymentMethod, MonthlyCharges, TotalCharges, Churn")
        return

    try:
        df_raw = read_uploaded_file(uploaded)
    except Exception as e:
        st.error(f"파일 로드 실패: {e}")
        return

    st.success(f"업로드 성공: {df_raw.shape[0]}건 / {df_raw.shape[1]}컬럼")
    st.markdown("**Raw 데이터 미리보기 (상위 200건)**")
    st.dataframe(df_raw.head(200), use_container_width=True, height=320)

    if st.button("전처리 실행", type="primary"):
        with st.spinner("전처리 실행 중..."):
            try:
                df_processed = preprocess_raw_data(df_raw)
            except Exception as e:  # noqa: PERF203
                st.error(f"전처리 실패: {e}")
                return

        st.session_state["raw_df"] = df_raw
        st.session_state["processed_df"] = df_processed
        st.success(f"전처리 완료! {df_processed.shape[0]}건, {df_processed.shape[1]}컬럼")
        st.markdown("**전처리 데이터 미리보기 (상위 200건)**")
        st.dataframe(df_processed.head(200), use_container_width=True, height=320)
        st.download_button(
            "전처리 데이터 다운로드 (CSV)",
            df_processed.to_csv(index=False).encode("utf-8"),
            file_name="processed_test_like.csv",
            mime="text/csv",
        )

        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("전처리된 데이터로 바로 모델 실행", type="secondary"):
                try:
                    df_pred = run_prediction_from_processed(endpoint_name, region_name)
                except Exception as e:
                    st.error(f"예측 실행 실패: {e}")
                else:
                    st.success(f"예측 완료! 예측 데이터 {df_pred.shape[0]}건을 '이탈 예측' 탭에서 확인하세요.")
                    st.session_state["switch_to_predict"] = True
                    st.markdown(
                        """
                        <script>
                        const tabs = window.parent.document.querySelectorAll('button[role="tab"]');
                        tabs.forEach((tab) => {
                          if (tab.innerText && tab.innerText.includes('이탈 예측')) { tab.click(); }
                        });
                        </script>
                        """,
                        unsafe_allow_html=True,
                    )
        with c2:
            st.caption("다운로드 없이 바로 모델을 호출할 수 있습니다.")


def render_predict_tab(endpoint_name: str, region_name: str | None):
    st.subheader("2) 이탈 예측")
    processed_df = st.session_state.get("processed_df")

    if processed_df is None:
        st.info("전처리된 데이터가 없습니다. 먼저 업로드 & 전처리를 완료하세요.")
        return

    pred_df = st.session_state.get("pred_df")
    if st.button("모델 실행 (전처리 데이터 자동 사용)", type="primary"):
        try:
            pred_df = run_prediction_from_processed(endpoint_name, region_name)
        except Exception as e:  # noqa: PERF203
            st.error(f"예측 실행 실패: {e}")

    if pred_df is None:
        st.info("모델 실행 후 예측 결과가 표시됩니다.")
        return

    st.success("예측 완료! churn_prediction 컬럼이 추가되었습니다.")
    st.markdown("**예측 결과 미리보기**")
    st.dataframe(pred_df.head(200), use_container_width=True, height=320)
    st.download_button(
        "예측 결과 다운로드 (CSV)",
        pred_df.to_csv(index=False).encode("utf-8"),
        file_name="churn_predictions.csv",
        mime="text/csv",
    )


def render_stats_tab():
    st.subheader("3) 이탈 통계")
    df_pred = st.session_state.get("pred_df")
    if df_pred is None:
        st.info("예측 결과가 없습니다. 이탈 예측 탭에서 예측을 먼저 실행하세요.")
        return

    kpis = compute_kpis(df_pred)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("전체 고객 수", f"{kpis['total']:,}")
    c2.metric("이탈 예상", f"{kpis['churn']:,}")
    c3.metric("유지 예상", f"{kpis['retain']:,}")
    c4.metric("이탈률 (%)", f"{kpis['rate']}%")

    st.divider()
    st.markdown("**계약 유형별 이탈률 (Contract)**")
    contract_cols = [
        "Contract_Month-to-month",
        "Contract_One year",
        "Contract_Two year",
    ]
    contract_labels = ["Month-to-month", "One year", "Two year"]
    contract_stats = _multi_one_hot_stats(df_pred, contract_cols, contract_labels)
    st.dataframe(contract_stats, use_container_width=True)

    st.markdown("**가입 기간(tenure) 구간별 이탈률**")
    tenure_bins = [0, 6, 12, 24, 36, 60, 120]
    tenure_labels = ["~6개월", "6-12개월", "1-2년", "2-3년", "3-5년", "5년 이상"]
    tenure_stats = segment_churn_rate(df_pred, "tenure", bins=tenure_bins, labels=tenure_labels)
    st.dataframe(tenure_stats, use_container_width=True)

    st.markdown("**월 요금(MonthlyCharges) 구간별 이탈률**")
    charge_bins = [0, 30, 50, 70, 90, 200]
    charge_labels = ["0-30", "30-50", "50-70", "70-90", "90 이상"]
    charge_stats = segment_churn_rate(df_pred, "MonthlyCharges", bins=charge_bins, labels=charge_labels)
    st.dataframe(charge_stats, use_container_width=True)

    st.markdown("**인터넷 서비스 유형별 이탈률 (InternetService)**")
    internet_cols = ["InternetService_DSL", "InternetService_Fiber optic", "InternetService_No"]
    internet_stats = _multi_one_hot_stats(df_pred, internet_cols, ["DSL", "Fiber optic", "No"])
    st.dataframe(internet_stats, use_container_width=True)

    st.markdown("**결제 방식별 이탈률 (PaymentMethod)**")
    payment_cols = [
        "PaymentMethod_Bank transfer (automatic)",
        "PaymentMethod_Credit card (automatic)",
        "PaymentMethod_Electronic check",
        "PaymentMethod_Mailed check",
    ]
    payment_labels = [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    payment_stats = _multi_one_hot_stats(df_pred, payment_cols, payment_labels)
    st.dataframe(payment_stats, use_container_width=True)


# -----------------------------------------------------------------------------
# Streamlit entrypoint
# -----------------------------------------------------------------------------
def main():
    render_header()

    endpoint_input = st.sidebar.text_input(
        "SageMaker 엔드포인트 이름",
        value=SAGEMAKER_ENDPOINT_NAME,
        help="콘솔에 표시된 엔드포인트 이름을 입력하세요.",
    ).strip()
    region_input = st.sidebar.text_input(
        "AWS Region (예: ap-northeast-2)",
        value=os.environ.get("AWS_DEFAULT_REGION", DEFAULT_REGION),
        help="엔드포인트가 있는 리전을 입력하세요.",
    ).strip()

    st.sidebar.caption(f"사용 엔드포인트: {endpoint_input or SAGEMAKER_ENDPOINT_NAME}")
    st.sidebar.caption(f"리전: {region_input or DEFAULT_REGION}")

    tab_upload, tab_predict, tab_stats = st.tabs(
        ["데이터 업로드 & 전처리", "이탈 예측", "이탈 통계"]
    )

    with tab_upload:
        render_upload_tab(endpoint_input or SAGEMAKER_ENDPOINT_NAME, region_input or DEFAULT_REGION)
    with tab_predict:
        render_predict_tab(endpoint_input or SAGEMAKER_ENDPOINT_NAME, region_input or DEFAULT_REGION)
    with tab_stats:
        render_stats_tab()


if __name__ == "__main__":
    main()
