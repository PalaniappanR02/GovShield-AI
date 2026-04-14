# =============================================================================
# GovShield — AI-Powered Government Fraud Detection Platform
# Lead Data Scientist Review Version | April 2026
# Python 3.13 | PyTorch MLP (256-128-64) + XGBoost Hybrid Ensemble
# =============================================================================
# Architecture:
#   - Streamlit multi-tab UI with Navy/Slate Glassmorphism CSS
#   - Hybrid Ensemble: XGBoost + PyTorch MLP (256→128→64→1)
#   - SMOTE oversampling to address 1% fraud class imbalance
#   - SHAP TreeExplainer for Audit Transparency tab
#   - Plotly interactive charts (Density Heatmap, Gauge, SHAP bars)
# =============================================================================

import os
import base64
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import shap
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# ── Page Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GovShield — Fraud Detection Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS: Navy/Slate Palette + Glassmorphism
# ══════════════════════════════════════════════════════════════════════════════
def inject_css():
    """
    Injects all custom CSS:
      - Navy (#001F4F) / Slate (#425163) color design tokens
      - Glassmorphism metric cards: rgba(255,255,255,0.80) bg, backdrop-filter blur
      - Sidebar, header, tab, button, selectbox, scrollbar styling
    """
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    :root {
        --navy:        #001F4F;
        --navy-light:  #002B6E;
        --slate:       #425163;
        --slate-light: #5A6B80;
        --accent:      #1E88E5;
        --accent2:     #00D4B4;
        --danger:      #E53935;
        --warning:     #F9A825;
        --success:     #43A047;
        --bg-dark:     #0A0F1E;
        --glass-bg:    rgba(255,255,255,0.80);
        --glass-border:rgba(255,255,255,0.25);
        --text-primary:#FFFFFF;
        --text-muted:  #B0BEC5;
        --font:        'Inter', sans-serif;
    }

    html, body, [class*="css"] {
        font-family: var(--font) !important;
        background-color: var(--bg-dark) !important;
        color: var(--text-primary) !important;
    }

    /* Main content area */
    .main .block-container {
        background: linear-gradient(135deg,#0A0F1E 0%,#001F4F 50%,#0A0F1E 100%);
        padding-top: 1rem;
        max-width: 1400px !important;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg,var(--navy) 0%,#001235 100%) !important;
        border-right: 1px solid rgba(66,81,99,0.4);
        box-shadow: 4px 0 24px rgba(0,0,0,0.5);
    }
    section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

    /* ── Main header banner ── */
    .gov-header {
        background: linear-gradient(135deg,var(--navy) 0%,var(--slate) 100%);
        border-radius: 16px;
        padding: 20px 32px;
        display: flex;
        align-items: center;
        gap: 20px;
        margin-bottom: 24px;
        border: 1px solid rgba(66,81,99,0.5);
        box-shadow: 0 8px 32px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.1);
    }
    .gov-header h1 {
        font-size: 2rem; font-weight: 800;
        background: linear-gradient(90deg,#FFFFFF,#90CAF9);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin: 0; line-height: 1.2;
    }
    .gov-header p { color: var(--text-muted); font-size: 0.88rem; margin: 4px 0 0 0; }

    /* ── Glassmorphism Metric Cards ── */
    .glass-card {
        background: var(--glass-bg);
        backdrop-filter: blur(16px) saturate(180%);
        -webkit-backdrop-filter: blur(16px) saturate(180%);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 4px 24px rgba(0,31,79,0.15), 0 1px 0 rgba(255,255,255,0.3) inset;
        margin-bottom: 16px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        color: var(--navy) !important;
    }
    .glass-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 32px rgba(0,31,79,0.25), 0 1px 0 rgba(255,255,255,0.3) inset;
    }
    .glass-card .metric-value { font-size: 2.4rem; font-weight: 800; color: var(--navy); line-height:1; margin-bottom:4px; }
    .glass-card .metric-label { font-size:0.78rem; font-weight:600; color:var(--slate); text-transform:uppercase; letter-spacing:0.08em; }
    .glass-card .metric-delta { font-size:0.82rem; font-weight:500; margin-top:8px; }
    .delta-up   { color: #2E7D32; }
    .delta-down { color: #C62828; }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(0,31,79,0.6) !important;
        border-radius: 12px !important; padding: 4px !important;
        gap: 4px !important; border: 1px solid rgba(66,81,99,0.4) !important;
        backdrop-filter: blur(8px);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important; color: var(--text-muted) !important;
        border-radius: 8px !important; font-weight: 600 !important;
        font-size: 0.9rem !important; padding: 8px 20px !important;
        border: none !important; transition: all 0.2s ease !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg,var(--navy-light),var(--slate)) !important;
        color: #FFFFFF !important; box-shadow: 0 4px 12px rgba(0,31,79,0.4) !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg,var(--navy),var(--slate)) !important;
        color: #FFFFFF !important; border: 1px solid rgba(66,81,99,0.5) !important;
        border-radius: 10px !important; font-weight: 700 !important;
        font-size: 0.95rem !important; padding: 12px 28px !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 12px rgba(0,31,79,0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 20px rgba(0,31,79,0.5) !important;
        background: linear-gradient(135deg,var(--navy-light),var(--accent)) !important;
    }

    /* ── Section titles ── */
    .section-title {
        font-size: 1.25rem; font-weight: 700; color: #FFFFFF;
        margin-bottom: 14px; padding-bottom: 8px;
        border-bottom: 2px solid var(--slate);
        display: flex; align-items: center; gap: 10px;
    }

    /* ── Risk badges ── */
    .risk-badge { display:inline-block; padding:4px 12px; border-radius:20px;
        font-size:0.75rem; font-weight:700; letter-spacing:0.05em; text-transform:uppercase; }
    .risk-high   { background:rgba(229,57,53,0.2);  color:#EF9A9A; border:1px solid rgba(229,57,53,0.4); }
    .risk-medium { background:rgba(249,168,37,0.2); color:#FFE082; border:1px solid rgba(249,168,37,0.4); }
    .risk-low    { background:rgba(67,160,71,0.2);  color:#A5D6A7; border:1px solid rgba(67,160,71,0.4); }

    /* ── Sidebar logo block ── */
    .logo-container {
        display:flex; flex-direction:column; align-items:center;
        padding:20px 16px 16px; border-bottom:1px solid rgba(66,81,99,0.4); margin-bottom:20px;
    }
    .logo-container img { border-radius:12px; box-shadow:0 4px 16px rgba(0,0,0,0.5); }
    .brand-name {
        font-size:1.3rem; font-weight:800;
        background:linear-gradient(90deg,#FFFFFF,#90CAF9);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
        margin-top:12px; letter-spacing:0.05em;
    }
    .brand-tagline { font-size:0.72rem; color:var(--text-muted); letter-spacing:0.1em; text-transform:uppercase; margin-top:2px; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width:6px; }
    ::-webkit-scrollbar-track { background:rgba(255,255,255,0.05); }
    ::-webkit-scrollbar-thumb { background:var(--slate); border-radius:3px; }

    #MainMenu, footer, header { visibility:hidden; }
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_image_b64(path: str) -> str:
    """Load image from disk and return base64 data-URI string."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def gov_layout(fig, title: str = "", height: int = 450) -> go.Figure:
    """Apply Navy/Slate GovShield theme to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(color="#FFFFFF", size=15, family="Inter")),
        paper_bgcolor="rgba(0,31,79,0.4)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#B0BEC5", family="Inter"),
        height=height,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(gridcolor="rgba(66,81,99,0.3)", zerolinecolor="rgba(66,81,99,0.3)"),
        yaxis=dict(gridcolor="rgba(66,81,99,0.3)", zerolinecolor="rgba(66,81,99,0.3)"),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE SCHEMA
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "contract_value", "num_bidders", "vendor_concentration",
    "invoice_round_flag", "days_to_deadline", "geo_risk_score",
    "contract_value_dev", "split_award_score", "vendor_repeat_rate",
    "approval_speed", "amendment_count", "subcontractor_ratio",
]

FEATURE_LABELS = {
    "contract_value":       "Contract Value",
    "num_bidders":          "Number of Bidders",
    "vendor_concentration": "Vendor Concentration",
    "invoice_round_flag":   "Invoice Round-Number Flag",
    "days_to_deadline":     "Days to Deadline",
    "geo_risk_score":       "Geographic Risk Score",
    "contract_value_dev":   "Contract Value Deviation",
    "split_award_score":    "Split-Award Score",
    "vendor_repeat_rate":   "Vendor Repeat Rate",
    "approval_speed":       "Approval Speed",
    "amendment_count":      "Amendment Count",
    "subcontractor_ratio":  "Subcontractor Ratio",
}


# ══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC DATASET
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def generate_dataset(n_samples: int = 50_000, fraud_ratio: float = 0.01, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic government procurement fraud dataset (50 k records, 1% fraud).

    Fraud patterns engineered:
      - Low bidder count (collusion / sole-sourcing)
      - High vendor concentration (Herfindahl proxy)
      - Round-number invoice values (fabrication signal)
      - Last-minute submission (bypassing scrutiny)
      - High geographic risk score
      - Large contract value deviation from vendor history
      - High split-award score (threshold avoidance)
      - Unusually fast approval (insider collusion)
      - High amendment count (scope creep / post-award enrichment)

    Returns:
        pd.DataFrame with 12 features + binary 'fraud_label'.
    """
    rng = np.random.RandomState(seed)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    def _make(n, fraud):
        if fraud:
            return dict(
                contract_value      = rng.exponential(500_000, n),
                num_bidders         = rng.randint(1, 3, n).astype(float),
                vendor_concentration= rng.uniform(0.7, 1.0, n),
                invoice_round_flag  = rng.binomial(1, 0.8, n).astype(float),
                days_to_deadline    = rng.randint(0, 5, n).astype(float),
                geo_risk_score      = rng.uniform(0.6, 1.0, n),
                contract_value_dev  = rng.uniform(0.4, 2.0, n),
                split_award_score   = rng.uniform(0.5, 1.0, n),
                vendor_repeat_rate  = rng.uniform(0.7, 1.0, n),
                approval_speed      = rng.uniform(0.0, 0.2, n),
                amendment_count     = rng.randint(3, 10, n).astype(float),
                subcontractor_ratio = rng.uniform(0.5, 1.0, n),
            )
        return dict(
            contract_value      = rng.lognormal(11, 1.5, n),
            num_bidders         = rng.randint(3, 15, n).astype(float),
            vendor_concentration= rng.uniform(0.1, 0.5, n),
            invoice_round_flag  = rng.binomial(1, 0.15, n).astype(float),
            days_to_deadline    = rng.randint(10, 90, n).astype(float),
            geo_risk_score      = rng.uniform(0.0, 0.4, n),
            contract_value_dev  = rng.uniform(0.0, 0.3, n),
            split_award_score   = rng.uniform(0.0, 0.3, n),
            vendor_repeat_rate  = rng.uniform(0.1, 0.5, n),
            approval_speed      = rng.uniform(0.4, 1.0, n),
            amendment_count     = rng.randint(0, 3, n).astype(float),
            subcontractor_ratio = rng.uniform(0.0, 0.3, n),
        )

    df_legit = pd.DataFrame(_make(n_legit, False)); df_legit["fraud_label"] = 0
    df_fraud = pd.DataFrame(_make(n_fraud, True));  df_fraud["fraud_label"] = 1
    df = pd.concat([df_legit, df_fraud]).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["contract_value"] = df["contract_value"].clip(1_000, 10_000_000)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# DATA PREPARATION + SMOTE
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def prepare_data(fraud_ratio: float = 0.01):
    """
    Pipeline:
      1. Generate 50 k synthetic records at given fraud ratio.
      2. Stratified 80/20 train/test split (preserves 1% fraud in test).
      3. StandardScaler fit on training data only (no data leakage).
      4. SMOTE applied ONLY to training set → 50/50 class balance.

    SMOTE (Synthetic Minority Over-sampling Technique):
      Interpolates new minority-class samples between existing fraud cases
      and their k=5 nearest fraud neighbours in feature space, bringing the
      training ratio to 50/50 without duplicating real records.
    """
    df = generate_dataset(n_samples=50_000, fraud_ratio=fraud_ratio)
    X, y = df[FEATURE_COLS].values, df["fraud_label"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)    # fit on train only
    X_te_s = scaler.transform(X_te)        # apply to test

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_tr_r, y_tr_r = smote.fit_resample(X_tr_s, y_tr)  # SMOTE on train only

    return X_tr_r, X_te_s, y_tr_r, y_te, scaler, df


# ══════════════════════════════════════════════════════════════════════════════
# XGBOOST
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def train_xgboost(_X_tr, _y_tr):
    """
    Train XGBoost on SMOTE-balanced training data.

    Key hyperparameters:
      n_estimators=300, max_depth=6, learning_rate=0.05,
      subsample=0.8, colsample_bytree=0.8 (reduce overfitting)
      eval_metric='logloss', n_jobs=-1 (all CPU cores)
    """
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42, n_jobs=-1,
        tree_method="hist",   # required in xgboost 3.x
    )
    model.fit(_X_tr, _y_tr.astype(int))
    return model


# ══════════════════════════════════════════════════════════════════════════════
# PYTORCH MLP (256 → 128 → 64 → 1)
# ══════════════════════════════════════════════════════════════════════════════

class FraudMLP(nn.Module):
    """
    Feed-forward MLP for binary fraud classification.

    Architecture: Dense(256) → BN → Dropout(0.3)
                → Dense(128) → BN → Dropout(0.3)
                → Dense(64)  → BN → Dropout(0.2)
                → Dense(1)  [sigmoid output]

    BatchNormalization stabilises training on SMOTE-augmented data.
    Dropout prevents co-adaptation of neurons (avoids memorising synthetic samples).
    """
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),         nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),           nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


@st.cache_resource
def train_mlp(_X_tr: np.ndarray, _y_tr: np.ndarray) -> FraudMLP:
    """
    Train PyTorch MLP with early stopping on validation loss.

    Optimiser:  Adam (lr=1e-3)
    Loss:       BCELoss (binary cross-entropy)
    Epochs:     up to 30; early stop if val_loss doesn't improve for 5 epochs
    Batch size: 512
    Val split:  10% of training set
    Device:     CPU (broadest compatibility; GPU auto-detected if available)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tensor conversion
    X_t = torch.tensor(_X_tr, dtype=torch.float32)
    y_t = torch.tensor(_y_tr, dtype=torch.float32).unsqueeze(1)

    # 90 / 10 train / validation split
    val_size  = max(1, int(0.1 * len(X_t)))
    X_val, y_val = X_t[-val_size:], y_t[-val_size:]
    X_fit, y_fit = X_t[:-val_size], y_t[:-val_size]

    loader = DataLoader(TensorDataset(X_fit, y_fit), batch_size=512, shuffle=True)

    model     = FraudMLP(X_t.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    best_val, patience_ctr, best_state = float("inf"), 0, None

    for epoch in range(30):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val.to(device)), y_val.to(device)).item()

        if val_loss < best_val - 1e-4:
            best_val, patience_ctr = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= 5:
                break  # early stop

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# HYBRID ENSEMBLE INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def hybrid_predict_proba(xgb_model, mlp_model: FraudMLP, X: np.ndarray) -> np.ndarray:
    """
    Average XGBoost and MLP fraud probabilities (equal-weight ensemble).

    XGBoost captures non-linear decision boundaries via gradient-boosted trees.
    MLP captures deep representations via stacked neural layers.
    Averaging reduces variance and improves probability calibration.
    """
    xgb_p = xgb_model.predict_proba(X)[:, 1]
    with torch.no_grad():
        mlp_p = mlp_model(torch.tensor(X, dtype=torch.float32)).detach().numpy().flatten()
    return (xgb_p + mlp_p) / 2.0


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def main():
    inject_css()

    # Logo ─────────────────────────────────────────────────────────────────────
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GovShield_Logo.jpg")
    logo_b64  = load_image_b64(logo_path) if os.path.exists(logo_path) else None

    # ── SIDEBAR ────────────────────────────────────────────────────────────────
    with st.sidebar:
        if logo_b64:
            st.markdown(f"""
            <div class="logo-container">
                <img src="data:image/jpeg;base64,{logo_b64}" width="155" alt="GovShield Logo"/>
                <div class="brand-name">GovShield</div>
                <div class="brand-tagline">AI Fraud Intelligence</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="logo-container"><div class="brand-name">🛡️ GovShield</div><div class="brand-tagline">AI Fraud Intelligence</div></div>', unsafe_allow_html=True)

        st.markdown("### ⚙️ Configuration")
        fraud_ratio = st.slider("Fraud Base Rate (%)", 0.5, 5.0, 1.0, 0.5,
            help="Synthetic dataset imbalance ratio (default 1%).") / 100.0
        threshold = st.slider("Decision Threshold", 0.10, 0.90, 0.50, 0.05,
            help="Probability cutoff above which a case is flagged as fraud.")

        st.markdown("---")
        st.markdown("### 📋 Model Status")

        with st.spinner("🔄 Training ensemble (first load only)…"):
            X_tr, X_te, y_tr, y_te, scaler, df = prepare_data(fraud_ratio)
            xgb_model = train_xgboost(X_tr, y_tr)
            mlp_model = train_mlp(X_tr, y_tr)

        proba    = hybrid_predict_proba(xgb_model, mlp_model, X_te)
        preds    = (proba >= threshold).astype(int)
        roc_auc  = roc_auc_score(y_te, proba)
        report   = classification_report(y_te, preds, output_dict=True)

        st.success("✅ Ensemble ready")
        st.metric("ROC-AUC",        f"{roc_auc:.4f}")
        st.metric("Fraud Precision", f"{report.get('1',{}).get('precision',0):.2%}")
        st.metric("Fraud Recall",    f"{report.get('1',{}).get('recall',0):.2%}")

        st.markdown("---")
        st.markdown("<small style='color:#5A6B80'>🛡️ GovShield v2.0 | Pod.ai Submission<br>© 2026 Government AI Division</small>", unsafe_allow_html=True)

    # ── HEADER ────────────────────────────────────────────────────────────────
    img_html = (f'<img src="data:image/jpeg;base64,{logo_b64}" width="70" '
                f'style="border-radius:10px;box-shadow:0 4px 16px rgba(0,0,0,.5);" alt="GovShield"/>'
                if logo_b64 else '<span style="font-size:3rem">🛡️</span>')

    st.markdown(f"""
    <div class="gov-header">
        {img_html}
        <div>
            <h1>GovShield — AI Fraud Detection Platform</h1>
            <p>🌲 XGBoost 300 trees &nbsp;|&nbsp; 🧠 PyTorch MLP 256→128→64 &nbsp;|&nbsp;
               ⚖️ SMOTE Balanced &nbsp;|&nbsp; 🔍 SHAP Explainability &nbsp;|&nbsp;
               📊 50,000 Procurement Records</p>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── KPI CARDS ─────────────────────────────────────────────────────────────
    total      = len(df)
    n_fraud    = int(df["fraud_label"].sum())
    fpct       = n_fraud / total * 100
    avg_cv     = df["contract_value"].mean()
    risk_val   = df[df["fraud_label"]==1]["contract_value"].sum()

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label, delta, cls in [
        (c1, f"{total:,}",            "📁 Cases Analysed",     "↑ 12.4% vs last quarter", "delta-up"),
        (c2, f"{n_fraud:,}",          "🚨 Fraud Flags Raised",  f"⚠ {fpct:.2f}% of portfolio", "delta-down"),
        (c3, f"₹{avg_cv/1e5:.1f}L",  "💼 Avg Contract Value",  "↑ 3.2% YoY", "delta-up"),
        (c4, f"₹{risk_val/1e7:.1f}Cr","💰 Total Value at Risk", "🔴 Immediate review", "delta-down"),
    ]:
        col.markdown(f"""
        <div class="glass-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-delta {cls}">{delta}</div>
        </div>""", unsafe_allow_html=True)

    # ── TABS ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📊  Analytics Dashboard", "🧠  Neural Engine", "🔍  Audit Transparency"])

    with tab1:
        render_analytics(df, xgb_model, mlp_model, X_te, y_te, threshold, proba)
    with tab2:
        render_neural_engine(xgb_model, mlp_model, scaler)
    with tab3:
        render_audit(xgb_model, mlp_model, X_tr, X_te, y_te, scaler, df, proba)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

def render_analytics(df, xgb_model, mlp_model, X_te, y_te, threshold, proba):
    """
    Analytics tab:
      • Plotly Density Heatmap (Geo Risk vs Contract Deviation)
      • Class distribution donut
      • Feature distribution histograms (Fraud vs Legitimate)
      • Ensemble probability distribution with threshold line
    """
    st.markdown('<div class="section-title">📊 Risk Density Heatmap</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([2, 1])

    with col_l:
        df_l = df[df["fraud_label"]==0].sample(n=3000, random_state=42)
        df_f = df[df["fraud_label"]==1]

        fig = go.Figure()
        # Legitimate density
        fig.add_trace(go.Histogram2dContour(
            x=df_l["geo_risk_score"], y=df_l["contract_value_dev"],
            colorscale=[[0,"rgba(0,31,79,0)"],[0.5,"rgba(30,136,229,0.3)"],[1,"rgba(30,136,229,0.7)"]],
            showscale=False, ncontours=20, name="Legitimate",
        ))
        # Fraud density
        fig.add_trace(go.Histogram2dContour(
            x=df_f["geo_risk_score"], y=df_f["contract_value_dev"],
            colorscale=[[0,"rgba(229,57,53,0)"],[0.5,"rgba(229,57,53,0.4)"],[1,"rgba(229,57,53,0.9)"]],
            showscale=True,
            colorbar=dict(title=dict(text="Fraud Density", font=dict(color="#FFFFFF")), tickfont=dict(color="#FFFFFF")),
            ncontours=20, name="Fraud",
        ))
        # Fraud scatter overlay
        fig.add_trace(go.Scatter(
            x=df_f["geo_risk_score"], y=df_f["contract_value_dev"], mode="markers",
            marker=dict(color="rgba(229,57,53,0.7)", size=5, line=dict(width=0.5, color="rgba(255,255,255,0.4)")),
            name="Fraud Alert",
            hovertemplate="<b>Fraud Alert</b><br>Geo Risk: %{x:.2f}<br>Value Dev: %{y:.2f}<extra></extra>",
        ))
        gov_layout(fig, "🔴 Risk Density Map — Geo Risk vs Contract Deviation", 420)
        fig.update_xaxes(title_text="Geographic Risk Score")
        fig.update_yaxes(title_text="Contract Value Deviation")
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        # Donut chart
        cc = df["fraud_label"].value_counts()
        fpct = df["fraud_label"].mean() * 100
        fig_d = go.Figure(go.Pie(
            labels=["Legitimate","Fraud"], values=[cc.get(0,0), cc.get(1,0)],
            hole=0.65, marker=dict(colors=["#1E88E5","#E53935"],
            line=dict(color="rgba(255,255,255,0.2)", width=2)),
            textfont=dict(color="#FFFFFF", size=13),
        ))
        gov_layout(fig_d, "Class Distribution", 300)
        fig_d.update_layout(
            legend=dict(font=dict(color="#FFFFFF")),
            annotations=[dict(text=f"<b>{fpct:.1f}%</b><br>Fraud",
                x=0.5, y=0.5, font=dict(size=16, color="#E53935"), showarrow=False)],
        )
        st.plotly_chart(fig_d, use_container_width=True)

        n_det = int(((proba >= threshold) & (y_te==1)).sum())
        st.markdown(f"""
        <div class="glass-card" style="margin-top:8px;">
            <div class="metric-value" style="color:#E53935;">{n_det}</div>
            <div class="metric-label">Fraud Cases Detected (test)</div>
            <div class="metric-delta">out of {int(y_te.sum())} true fraud records</div>
        </div>""", unsafe_allow_html=True)

    # Feature distribution comparison
    st.markdown('<div class="section-title">📈 Feature Distributions: Fraud vs Legitimate</div>', unsafe_allow_html=True)
    feats = ["geo_risk_score","vendor_concentration","split_award_score",
             "amendment_count","days_to_deadline","approval_speed"]
    cols = st.columns(3)
    for i, feat in enumerate(feats):
        with cols[i % 3]:
            fig_h = go.Figure()
            for label, color, name in [(0,"rgba(30,136,229,0.7)","Legitimate"),(1,"rgba(229,57,53,0.7)","Fraud")]:
                fig_h.add_trace(go.Histogram(x=df[df["fraud_label"]==label][feat],
                    name=name, marker_color=color, nbinsx=30, histnorm="probability density"))
            gov_layout(fig_h, FEATURE_LABELS.get(feat, feat), 270)
            fig_h.update_layout(barmode="overlay", showlegend=(i==0))
            st.plotly_chart(fig_h, use_container_width=True)

    # Probability distribution
    st.markdown('<div class="section-title">📉 Ensemble Fraud Probability Distribution</div>', unsafe_allow_html=True)
    fig_p = go.Figure()
    for label, color, name in [(0,"rgba(30,136,229,0.7)","Legitimate"),(1,"rgba(229,57,53,0.7)","Fraud")]:
        fig_p.add_trace(go.Histogram(x=proba[y_te==label], name=name,
            marker_color=color, nbinsx=50, histnorm="probability density"))
    fig_p.add_vline(x=threshold, line_dash="dash", line_color="#F9A825",
        annotation_text=f"Threshold: {threshold:.2f}", annotation_font_color="#F9A825")
    gov_layout(fig_p, "Ensemble Fraud Probability — Test Set", 340)
    fig_p.update_layout(barmode="overlay", xaxis_title="Fraud Probability", yaxis_title="Density")
    st.plotly_chart(fig_p, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — NEURAL ENGINE (Risk Meter)
# ══════════════════════════════════════════════════════════════════════════════

def render_neural_engine(xgb_model, mlp_model: FraudMLP, scaler):
    """
    Neural Engine tab:
      • Sliders/inputs for all 12 procurement case features
      • 'Run Analysis' button triggers hybrid ensemble inference
      • Plotly Gauge (Risk Meter: Green→Yellow→Red)
      • XGBoost / MLP / Ensemble breakdown metrics
      • Actionable recommendation alert
      • Model architecture summary cards
    """
    st.markdown('<div class="section-title">🧠 Hybrid Ensemble Risk Assessment Engine</div>', unsafe_allow_html=True)
    col_in, col_out = st.columns([1, 1])

    with col_in:
        st.markdown("#### 📝 Case Parameters")
        st.caption("Configure the procurement case and click **Run Analysis**.")

        contract_value       = st.number_input("Contract Value (₹)", 10_000, 10_000_000, 500_000, 10_000)
        num_bidders          = st.slider("Number of Bidders", 1, 20, 3)
        vendor_concentration = st.slider("Vendor Concentration Index", 0.0, 1.0, 0.30, 0.01)
        invoice_round_flag   = st.selectbox("Invoice Round-Number Flag", [0, 1],
                                            format_func=lambda x: "Yes (Suspicious)" if x else "No (Normal)")
        days_to_deadline     = st.slider("Days to Submission Deadline", 0, 90, 30)
        geo_risk_score       = st.slider("Geographic Risk Score", 0.0, 1.0, 0.20, 0.01)
        contract_value_dev   = st.slider("Contract Value Deviation", 0.0, 2.0, 0.10, 0.01)
        split_award_score    = st.slider("Split-Award Score", 0.0, 1.0, 0.10, 0.01)
        vendor_repeat_rate   = st.slider("Vendor Repeat Rate", 0.0, 1.0, 0.30, 0.01)
        approval_speed       = st.slider("Approval Speed (normalised)", 0.0, 1.0, 0.70, 0.01)
        amendment_count      = st.number_input("Amendment Count", 0, 20, 0)
        subcontractor_ratio  = st.slider("Subcontractor Ratio", 0.0, 1.0, 0.10, 0.01)

        run = st.button("🚀 Run Analysis", use_container_width=True)

    with col_out:
        st.markdown("#### 🎯 Risk Score Meter")

        if run:
            feat = np.array([[
                contract_value, num_bidders, vendor_concentration,
                float(invoice_round_flag), days_to_deadline, geo_risk_score,
                contract_value_dev, split_award_score, vendor_repeat_rate,
                approval_speed, amendment_count, subcontractor_ratio,
            ]])
            feat_s = scaler.transform(feat)

            xgb_p = float(xgb_model.predict_proba(feat_s)[0, 1])
            with torch.no_grad():
                # Detect the device the model is currently using (CPU or CUDA)
                device = next(mlp_model.parameters()).device
                input_tensor = torch.tensor(feat_s, dtype=torch.float32).to(device)
                mlp_p = float(mlp_model(input_tensor).cpu().item())
            ens_p = (xgb_p + mlp_p) / 2.0

            if ens_p >= 0.70:
                risk_lbl, risk_col, badge_cls = "HIGH RISK",    "#E53935", "risk-high"
            elif ens_p >= 0.40:
                risk_lbl, risk_col, badge_cls = "MEDIUM RISK",  "#F9A825", "risk-medium"
            else:
                risk_lbl, risk_col, badge_cls = "LOW RISK",     "#43A047", "risk-low"

            # Gauge
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=ens_p * 100,
                number=dict(suffix="%", font=dict(size=40, color="#FFFFFF", family="Inter")),
                delta=dict(reference=50,
                    increasing=dict(color="#E53935"), decreasing=dict(color="#43A047"),
                    font=dict(color="#FFFFFF")),
                gauge=dict(
                    axis=dict(range=[0,100], tickwidth=1, tickcolor="#FFFFFF",
                              tickfont=dict(color="#FFFFFF", size=11)),
                    bar=dict(color=risk_col, thickness=0.25),
                    bgcolor="rgba(0,0,0,0)", borderwidth=0,
                    steps=[
                        dict(range=[0,  40], color="rgba(67,160,71,0.2)"),
                        dict(range=[40, 70], color="rgba(249,168,37,0.2)"),
                        dict(range=[70,100], color="rgba(229,57,53,0.2)"),
                    ],
                    threshold=dict(line=dict(color=risk_col, width=4), thickness=0.8, value=ens_p*100),
                ),
                title=dict(text="Fraud Probability Score",
                           font=dict(color="#B0BEC5", size=14, family="Inter")),
            ))
            gov_layout(fig_g, "", 370)
            fig_g.update_layout(paper_bgcolor="rgba(0,20,50,0.5)", margin=dict(t=20,b=20))
            st.plotly_chart(fig_g, use_container_width=True)

            st.markdown(f'<div style="text-align:center;margin:10px 0">'
                        f'<span class="risk-badge {badge_cls}">🔔 {risk_lbl}</span></div>',
                        unsafe_allow_html=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("XGBoost",  f"{xgb_p:.2%}")
            m2.metric("MLP",      f"{mlp_p:.2%}")
            m3.metric("Ensemble", f"{ens_p:.2%}")

            rec = {
                "HIGH RISK":   "🔴 **Immediate escalation.** Flag for manual audit and procurement freeze.",
                "MEDIUM RISK": "🟡 **Enhanced monitoring.** Schedule secondary review within 48 hours.",
                "LOW RISK":    "🟢 **Within normal parameters.** Continue standard monitoring protocol.",
            }[risk_lbl]
            st.info(rec)
        else:
            st.markdown("""
            <div style="height:370px;display:flex;flex-direction:column;align-items:center;
            justify-content:center;background:rgba(0,31,79,0.3);border-radius:16px;
            border:1px dashed rgba(66,81,99,0.5);color:#5A6B80;font-size:1.05rem;">
                <div style="font-size:3rem;margin-bottom:12px">🎯</div>
                <div>Configure case parameters and click</div>
                <div style="color:#1E88E5;font-weight:700;margin-top:4px">Run Analysis</div>
            </div>""", unsafe_allow_html=True)

    # Architecture cards
    st.markdown("---")
    st.markdown('<div class="section-title">🏗️ Ensemble Architecture</div>', unsafe_allow_html=True)
    a1, a2 = st.columns(2)
    a1.markdown("""
    <div class="glass-card">
        <div class="metric-label">🌲 XGBoost Component</div><br>
        <b style="color:#001F4F">Hyperparameters</b><br>
        • Estimators: 300 trees<br>• Max Depth: 6<br>• Learning Rate: 0.05<br>
        • Row Sampling: 80%&nbsp;&nbsp;• Feature Sampling: 80%<br>
        • Training Input: SMOTE-balanced (50/50)<br><br>
        <b style="color:#001F4F">Strengths</b><br>
        Fast inference · Handles non-linearity · State-of-the-art on tabular data
    </div>""", unsafe_allow_html=True)
    a2.markdown("""
    <div class="glass-card">
        <div class="metric-label">🧠 PyTorch MLP (256→128→64)</div><br>
        <b style="color:#001F4F">Architecture</b><br>
        • Input → Dense(256) → BatchNorm → Dropout(0.3)<br>
        • → Dense(128) → BatchNorm → Dropout(0.3)<br>
        • → Dense(64)  → BatchNorm → Dropout(0.2)<br>
        • → Dense(1, Sigmoid)<br><br>
        <b style="color:#001F4F">Training</b><br>
        Adam (lr=1e-3) · BCELoss · EarlyStopping(patience=5) · 30 epochs max
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — AUDIT TRANSPARENCY (SHAP)
# ══════════════════════════════════════════════════════════════════════════════

def render_audit(xgb_model, mlp_model, X_tr, X_te, y_te, scaler, df, proba):
    """
    Audit Transparency tab powered by SHAP TreeExplainer (XGBoost component):
      • Case selector (high-risk cases by fraud probability)
      • Bar chart — top 5 'Red Flag' feature contributors (SHAP values)
        Red bars = push toward fraud | Blue bars = push toward legitimate
      • Per-case contribution table
      • Global feature importance (mean |SHAP|) across all test cases

    SHAP Shapley values satisfy: Efficiency, Symmetry, Dummy, Additivity.
    TreeExplainer gives exact values in O(TLD²) for tree models.
    """
    st.markdown('<div class="section-title">🔍 SHAP Audit Transparency Engine</div>', unsafe_allow_html=True)
    st.info("**SHAP Values:** Each bar shows a feature's marginal contribution to the fraud score. "
            "Red = pushes toward fraud · Blue = pushes toward legitimate. "
            "Powered by TreeExplainer on the XGBoost component.")

    with st.spinner("⚙️ Computing SHAP values…"):
        explainer  = shap.TreeExplainer(xgb_model)
        shap_vals  = explainer.shap_values(X_te)

    # High-risk case list
    high_idx = np.where(proba >= 0.5)[0]
    if len(high_idx) == 0:
        st.warning("No high-risk cases found. Lower the Decision Threshold in the sidebar.")
        return

    feat_names = [FEATURE_LABELS.get(f, f) for f in FEATURE_COLS]

    csec, cinfo = st.columns([1, 2])
    with csec:
        choice = st.selectbox(
            "Select Case for Audit",
            range(min(50, len(high_idx))),
            format_func=lambda i: f"Case #{high_idx[i]:05d}  —  Score: {proba[high_idx[i]]:.1%}",
        )
        sel_idx  = high_idx[choice]
        case_p   = proba[sel_idx]
        true_lbl = y_te[sel_idx]

    with cinfo:
        verdict   = "🔴 TRUE FRAUD" if true_lbl==1 else "🟡 FALSE POSITIVE"
        badge_cls = "risk-high" if true_lbl==1 else "risk-medium"
        xgb_pred  = "FRAUD" if int(xgb_model.predict(X_te[[sel_idx]])[0])==1 else "LEGITIMATE"
        st.markdown(f"""
        <div class="glass-card">
            <div class="metric-label">Case #{sel_idx:05d} — Audit Report</div><br>
            <b style="color:#001F4F">Ensemble Fraud Score:</b> {case_p:.2%}<br>
            <b style="color:#001F4F">Ground Truth:</b>
                <span class="risk-badge {badge_cls}">{verdict}</span><br>
            <b style="color:#001F4F">XGBoost Verdict:</b> {xgb_pred}
        </div>""", unsafe_allow_html=True)

    # Top 5 SHAP bar chart
    st.markdown('<div class="section-title">🚩 Top 5 Red Flag Contributors</div>', unsafe_allow_html=True)
    case_shap = shap_vals[sel_idx]
    shap_df   = pd.DataFrame({"Feature": feat_names, "SHAP": case_shap})
    shap_df["abs"] = shap_df["SHAP"].abs()
    top5 = shap_df.nlargest(5, "abs")

    bc_l, bc_r = st.columns([3, 2])
    with bc_l:
        colors = ["#E53935" if v >= 0 else "#1E88E5" for v in top5["SHAP"]]
        fig_s = go.Figure(go.Bar(
            x=top5["SHAP"], y=top5["Feature"], orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.2)", width=1)),
            text=[f"{v:+.4f}" for v in top5["SHAP"]],
            textposition="outside", textfont=dict(color="#FFFFFF", size=12),
            hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>",
        ))
        gov_layout(fig_s, f"🚩 Red Flag Analysis — Case #{sel_idx:05d}", 360)
        fig_s.update_xaxes(title_text="SHAP Value (contribution to fraud score)",
                           zeroline=True, zerolinecolor="rgba(255,255,255,0.3)", zerolinewidth=2)
        st.plotly_chart(fig_s, use_container_width=True)

    with bc_r:
        disp = top5[["Feature","SHAP"]].copy()
        disp["SHAP"]    = disp["SHAP"].apply(lambda x: f"{x:+.4f}")
        disp["Verdict"] = top5["SHAP"].apply(lambda x: "🔴 Fraud Push" if x>0 else "🔵 Legit Push")
        st.markdown("**Contribution Table**")
        st.dataframe(disp, use_container_width=True, hide_index=True)

    # Global importance
    st.markdown('<div class="section-title">🌐 Global Feature Importance (Mean |SHAP|)</div>', unsafe_allow_html=True)
    g_df = pd.DataFrame({"Feature": feat_names, "Mean|SHAP|": np.abs(shap_vals).mean(0)}).sort_values("Mean|SHAP|")
    fig_g = go.Figure(go.Bar(
        x=g_df["Mean|SHAP|"], y=g_df["Feature"], orientation="h",
        marker=dict(
            color=g_df["Mean|SHAP|"],
            colorscale=[[0,"#001F4F"],[0.5,"#425163"],[1,"#E53935"]],
            line=dict(color="rgba(255,255,255,0.1)", width=1),
        ),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
    ))
    gov_layout(fig_g, "🔑 Global Feature Importance — XGBoost SHAP (all test cases)", 420)
    fig_g.update_xaxes(title_text="Mean Absolute SHAP Value")
    st.plotly_chart(fig_g, use_container_width=True)


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
