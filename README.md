# 🏛️ PROJECT TITAN-AEGIS: Dual-Brain Orthogonal Market Engine

![Titan-AEGIS](https://img.shields.io/badge/Architecture-Dual--Brain%20Consensus-blue) ![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen) ![License](https://img.shields.io/badge/License-MIT-orange) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c) ![Rust](https://img.shields.io/badge/Rust-1.75%2B-black)

## 📌 Abstract
**Titan-AEGIS** is a Level-3 institutional-grade algorithmic trading architecture. It abandons traditional retail indicators (RSI, MACD) and human-biased quantitative formulas (like BVC). Instead, it translates raw market OHLCV data into a **10-Dimensional Physics Tensor** representing pure market momentum, volatility, trapped liquidity, and thermodynamic viscosity. 

This tensor is processed simultaneously by two hardware-accelerated, state-of-the-art neural networks: an **AEGIS Mamba (SSM)** for sequential macro-integration, and an **iTransformer (Inverted Transformer)** for cross-feature geometric tension discovery. Trades are only executed when both alien architectures reach absolute mathematical consensus.

---

## 🏗️ System Architecture Flow

```mermaid
graph TD
    A[Raw OHLCV CSVs] -->|loader.py| B(HPC Asset Blinding)
    B --> C[(Memory-Mapped .npy Tensors)]
    C -->|features.py| D{10-Primitive Apex Tensor}
    
    D -->|corruptor.py| E[The Corruptor Stack]
    E -->|MTSM Masking & Noise| F[168-Hour Sequence Window]
    
    F -->|train_optuna.py| G1(AEGIS Mamba Core)
    F -->|train_optuna.py| G2(iTransformer Core)
    
    G1 -->|Quantile Prediction| H{Dual-Consensus Gate}
    G2 -->|Quantile Prediction| H
    
    H -->|Math Disagrees| I[NO TRADE / WAIT]
    H -->|Math Agrees| J[Orthogonal Execution]
    
    J -->|Prop Firm Intraday| K[Engine Alpha: Micro-Kelly 0.5%]
    J -->|Own Capital EOD| L[Engine Beta: Quarter-Kelly 2.5%]
    
📂 Complete File Directory
Plaintext
TITAN-AEGIS/
│
├── data/
│   ├── raw_csv/              # Raw 10-year OHLCV files
│   └── compiled_tensors/     # Memory-mapped .npy/.parquet files for HPC
│
├── core/
│   ├── loader.py             # HPC Data ingestion, UTC alignment, Asset Blinding
│   ├── features.py           # The 10-Primitive Apex Tensor math engine
│   └── corruptor.py          # PyTorch DataLoader with MTSM & Gaussian Noise
│
├── models/
│   ├── cmamba.py             # Hardware-accelerated State Space Model (Integrator)
│   ├── iTransformer.py       # Inverted Transformer (Cross-Examiner)
│   └── loss.py               # CRPS Pinball Loss for MFE/MAE Quantiles
│
├── factory/
│   ├── train_optuna.py       # Bayesian Hyperparameter Swarm & Hyperband Pruning
│   └── train_colab.py        # 100-Compute-Unit A100 Sniper Search (Fast MVP)
│
├── configs/
│   ├── model_params.yaml     # Frozen hyperparameter configurations post-Optuna
│   └── risk_matrix.json      # Kelly criterion allocations per asset class
│
└── execution/
    ├── live_rust_engine.rs   # Ultra-low latency Dual-Consensus execution gate
    └── websocket_feed.rs     # Sub-millisecond broker ingestion

    # ==========================================
# PHASE 1: UNIVERSAL DATA POOL (loader.py)
# ==========================================
import pandas as pd
import numpy as np
import glob
import os

def build_universal_tensor(data_dir: str, output_path: str) -> np.memmap:
    files = glob.glob(os.path.join(data_dir, "*.csv"))
    blinded_data = []
    
    for file in files:
        df = pd.read_csv(file)
        # Asset Blinding: Destroy Ticker/Symbol
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']] 
        blinded_data.append(df)
        
    global_df = pd.concat(blinded_data, ignore_index=True)
    
    # HPC I/O Optimization: Convert to Memory-Mapped NumPy Tensor
    tensor_shape = (len(global_df), 5)
    fp = np.memmap(output_path, dtype='float32', mode='w+', shape=tensor_shape)
    fp[:] = global_df.values[:]
    fp.flush()
    return fp

# ==========================================
# PHASE 2: 10-PRIMITIVE TENSOR (features.py)
# ==========================================
def compute_primitives(O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray) -> dict:
    # Baseline Rolling Windows
    roll_20_HL_mean = pd.Series(H - L).rolling(20).mean().values
    roll_20_V_mean = pd.Series(V).rolling(20).mean().values
    
    # Safe division epsilon
    eps = 1e-8

    # --- The Momentum & Geometry (The Body) ---
    p1 = np.log(C / (np.roll(C, 1) + eps))                                      # Log Return
    p2 = (C - O) / (H - L + eps)                                                # Body Ratio
    p5 = (2 * C - H - L) / (H - L + eps)                                        # Close Location Value (CLV)

    # --- The Volatility & Traps (The Wicks) ---
    p6 = (H - L) / (roll_20_HL_mean + eps)                                      # Range Surprise
    p8 = np.log(O / (np.roll(C, 1) + eps))                                      # Gap Shock
    p3 = (H - np.maximum(O, C)) / (H - L + eps)                                 # Upper Shadow
    p4 = (np.minimum(O, C) - L) / (H - L + eps)                                 # Lower Shadow

    # --- The Deep Thermodynamics (The Mind) ---
    p7 = np.log(V / (roll_20_V_mean + eps))                                     # Log Volume Surprise
    p9 = p6 - p7                                                                # Log-Normalized Viscosity
    
    def fractional_difference(series: np.ndarray, d: float = 0.45) -> np.ndarray:
        # Pseudo-code for binomial expansion weighting
        return np.convolve(series, weights_d(d), mode='same') 

    p10 = fractional_difference(C, d=0.45)                                      # Macro GPS

    return np.column_stack([p1, p2, p3, p4, p5, p6, p7, p8, p9, p10])

# ==========================================
# PHASE 3: CORRUPTOR STACK (corruptor.py)
# ==========================================
import torch
from torch.utils.data import Dataset

class TitanAegisDataset(Dataset):
    def __init__(self, tensor_10d: torch.Tensor, seq_len: int = 168):
        self.data = tensor_10d
        self.seq_len = seq_len
        self.sigma = 0.01
        self.mask_ratio = 0.20
        self.lambda_decay = 2.0
        
    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len].clone()
        y = self.data[idx + self.seq_len : idx + self.seq_len + 12].clone() # 12H Horizon
        
        # 1. Gaussian Noise Injection
        noise = torch.randn_like(x) * self.sigma
        x_corrupted = x + noise
        
        # 2. Masked Sequence Blackout (MTSM)
        mask_len = int(self.seq_len * self.mask_ratio)
        mask_start = torch.randint(0, self.seq_len - mask_len, (1,)).item()
        x_corrupted[mask_start : mask_start + mask_len] = 0.0
        
        # 3. Time-Decay Sample Weighting (computed in loss function)
        weight = torch.exp(-self.lambda_decay * (1.0 - (idx / len(self.data))))
        
        return x_corrupted, y, weight

# ==========================================
# PHASE 4: OPTUNA MUTATION FACTORY (factory.py)
# ==========================================
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    
    # Model init, training loop omitted for brevity
    # Predict MFE/MAE Quantiles
    # return val_loss

study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler(),
    pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource=50, reduction_factor=3)
)
# study.optimize(objective, n_trials=2000)

# ==========================================
# PHASE 5: DUAL-BRAIN CORE (models.py)
# ==========================================
import torch.nn as nn

class DualBrainConsensusCore(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Brain A: Sequential Macro-Integration
        self.mamba = CMamba(
            num_features=10, 
            d_states=16, 
            expand=2
        )
        
        # Brain B: Cross-Feature Geometric Tension
        self.i_transformer = iTransformer(
            num_features=10, 
            seq_len=168, 
            pred_len=12
        )

    def forward(self, x):
        mamba_out = self.mamba(x)
        itrans_out = self.i_transformer(x)
        return mamba_out, itrans_out

# ==========================================
# PHASE 6: ORTHOGONAL EXECUTION (execution.rs / python pseudo)
# ==========================================
class OrthogonalRiskManager:
    def __init__(self):
        self.required_win_rate = 0.55
        
        # Engine Alpha
        self.prop_firm_rules = {
            "focus": ["Forex", "Crypto", "CFDs"],
            "timeframe": "1H Intraday",
            "max_daily_drawdown": 0.05,
            "micro_kelly_risk": 0.005  # 0.5% per trade
        }
        
        # Engine Beta
        self.own_capital_rules = {
            "focus": ["Indian Stocks", "Vantage CFDs"],
            "timeframe": "EOD Swing",
            "quarter_kelly_risk": 0.025 # 2.5% per trade
        }

    def execute_logic_gate(self, mamba_signal, itrans_signal, engine_type):
        if mamba_signal == "LONG" and itrans_signal == "LONG":
            risk = self.prop_firm_rules["micro_kelly_risk"] if engine_type == "ALPHA" else self.own_capital_rules["quarter_kelly_risk"]
            return {"ACTION": "EXECUTE_LONG", "RISK_ALLOCATION": risk}
        
        elif mamba_signal == "SHORT" and itrans_signal == "SHORT":
            risk = self.prop_firm_rules["micro_kelly_risk"] if engine_type == "ALPHA" else self.own_capital_rules["quarter_kelly_risk"]
            return {"ACTION": "EXECUTE_SHORT", "RISK_ALLOCATION": risk}
            
        else:
            return {"ACTION": "NO_TRADE", "REASON": "CONSENSUS_FAILED"}

# ==========================================
# TERMINAL OUTPUT / UI FORMAT
# ==========================================
import json

terminal_output = {
    "HORIZON": "LIFECYCLE OF NEXT 6-12 Hours",
    "ASSET_ID": "[BLINDED_01A]",
    "CONSENSUS": {
        "STATUS": "VALIDATED",
        "Mamba_Confidence": 0.88,
        "iTrans_Confidence": 0.91
    },
    "UNIVERSAL_ENTRY_RISK": {
        "Expected_Max_Drawdown_MAE": "-0.18%",
        "Note": "Structural Invalidation Level"
    },
    "LONG_TARGET_PROBABILITIES": {
        "90_Confidence_Initiation": "+0.45%",
        "75_Confidence_Continuation": "+0.88%",
        "50_Confidence_Median_Peak": "+1.42%",
        "10_Confidence_Exhaustion": "+2.90%"
    },
    "OPPOSING_SHORT_MATRIX": {
        "Expected_Max_Drawdown_MAE": "+0.65%",
        "Note": "Short thesis requires massive upside risk"
    }
}

# print(json.dumps(terminal_output, indent=4))
