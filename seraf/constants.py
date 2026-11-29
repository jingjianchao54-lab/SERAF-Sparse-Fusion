"""Pre-registered numerical constants, controlled vocabulary, and grids for SERAF v1.

All values strictly match Sections 2.9, 5.0, 5.1, and 5.5 of the
SERAF Pre-Registered Experimental Protocol (2026-11-27).
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Section 2.9: Pre-registered numerical constants
# ---------------------------------------------------------------------------
EPS: float = 1e-6
EPS_S: float = 1e-8
EPS_C: float = 1e-3
LAMBDA_DEFAULT: float = 1.0
D0: float = 1.0
PAIR_MASS_FLOOR: float = 1e-6

# Evaluation constants
TOP_K: int = 10
N_NEG_SAMPLED: int = 99
SEEDS: tuple[int, ...] = (2026, 2027, 2028, 2029, 2030)
SPLIT_SEED: int = 2026
BOOTSTRAP_B: int = 10000
BOOTSTRAP_SEED: int = 20261127
NI_REL_MARGIN: float = 0.02

# ---------------------------------------------------------------------------
# Section 5.0: Controlled vocabulary
# ---------------------------------------------------------------------------
DATASETS: tuple[str, ...] = ("all_beauty", "handmade", "clothing")
DATASET_TO_RAW_NAME: dict[str, str] = {
    "all_beauty": "All_Beauty",
    "handmade": "Handmade_Products",
    "clothing": "Clothing_Shoes_and_Jewelry",
}
DATASET_MAX_RECORDS: dict[str, int] = {
    "all_beauty": 10_000_000,
    "handmade": 10_000_000,
    "clothing": 200_000,
}
EXPECTED_DATA_COUNTS: dict[str, dict[str, int]] = {
    "all_beauty": {
        "n_train_users": 2328,
        "n_pool_items": 3275,
        "n_val_users": 426,
        "n_test_users": 995,
    },
    "handmade": {
        "n_train_users": 2903,
        "n_pool_items": 3659,
        "n_val_users": 425,
        "n_test_users": 992,
    },
}

ENCODERS: tuple[str, ...] = ("minilm", "blair", "tfidf")
PLUG_IN_BACKBONES: tuple[str, ...] = ("itemcf", "lightgcn", "ease", "gfcf")
ALL_SINGLE_CF_MODELS: tuple[str, ...] = (
    "itemcf",
    "bpr",
    "lightgcn",
    "ease",
    "gfcf",
    "turbocf",
    "multvae",
)
DETERMINISTIC_MODELS: frozenset[str] = frozenset(
    {"pop", "text", "itemcf", "ease", "gfcf", "turbocf"}
)
STOCHASTIC_MODELS: frozenset[str] = frozenset({"bpr", "lightgcn", "multvae"})

PROTOCOLS: tuple[str, ...] = ("full", "sampled100")
RHOS: tuple[int, ...] = (10, 30, 50, 70, 100)
RHO_STRS: tuple[str, ...] = ("10", "30", "50", "70", "100", "avg")
METRICS: tuple[str, ...] = ("ndcg10", "hit10", "mrr10")
SPLITS: tuple[str, ...] = ("val", "test")

BASE_METHODS: tuple[str, ...] = (
    "pop",
    "text",
    "itemcf",
    "bpr",
    "lightgcn",
    "ease",
    "gfcf",
    "turbocf",
    "multvae",
    "best_single",
    "static_g",
    "static_rho",
    "count_gate",
    "lingate",
    "mlpgate",
    "attngate",
    "best_learnable",
    "rrf",
    "combsum",
    "combmnz",
    "seraf_u",
    "seraf_p",
    "seraf_rho",
    "seraf_A1",
    "seraf_A2",
    "seraf_A3",
    "seraf_A4",
    "seraf_A5",
    "seraf_A6",
    "seraf_A7",
    "seraf_C2",
    "seraf_C3",
    "seraf_C4",
    "seraf_C5",
)
GB_METHODS: tuple[str, ...] = ("lingate_gb", "mlpgate_gb", "attngate_gb", "best_learnable_gb")
ALLOWED_METHODS: frozenset[str] = frozenset(BASE_METHODS + GB_METHODS)

METHOD_FAMILIES: dict[str, str] = {
    "pop": "single",
    "text": "single",
    "itemcf": "single",
    "bpr": "single",
    "lightgcn": "single",
    "ease": "single",
    "gfcf": "single",
    "turbocf": "single",
    "multvae": "single",
    "best_single": "single",
    "static_g": "static",
    "static_rho": "static",
    "count_gate": "heuristic_gate",
    "lingate": "learnable_gate",
    "mlpgate": "learnable_gate",
    "attngate": "learnable_gate",
    "best_learnable": "learnable_gate",
    "lingate_gb": "learnable_gate",
    "mlpgate_gb": "learnable_gate",
    "attngate_gb": "learnable_gate",
    "best_learnable_gb": "learnable_gate",
    "rrf": "unsupervised_fusion",
    "combsum": "unsupervised_fusion",
    "combmnz": "unsupervised_fusion",
    "seraf_u": "closed_form_gate",
    "seraf_p": "closed_form_gate",
    "seraf_rho": "closed_form_gate",
    "seraf_A1": "closed_form_gate",
    "seraf_A2": "closed_form_gate",
    "seraf_A3": "closed_form_gate",
    "seraf_A4": "closed_form_gate",
    "seraf_A5": "closed_form_gate",
    "seraf_A6": "closed_form_gate",
    "seraf_A7": "closed_form_gate",
    "seraf_C2": "closed_form_gate",
    "seraf_C3": "closed_form_gate",
    "seraf_C4": "closed_form_gate",
    "seraf_C5": "closed_form_gate",
}

# ---------------------------------------------------------------------------
# Section 5.1: Hyperparameter grids
# ---------------------------------------------------------------------------
BETA0_GRID: tuple[float, ...] = tuple(round(-3.0 + 0.5 * k, 4) for k in range(13))  # 13 values
GAMMA_GRID: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)  # 6 values -> 78 configs
STATIC_W_GRID: tuple[float, ...] = tuple(round(0.05 * k, 4) for k in range(21))  # 21 values
TAU_GRID: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)  # 6 values
LAMBDA_SENS_GRID: tuple[float, ...] = (0.5, 2.0, 4.0)
RRF_K_GRID: tuple[int, ...] = (10, 30, 60, 100)
COMBMNZ_K_GRID: tuple[int, ...] = (50, 100)

LEARNABLE_LR_GRID: tuple[float, ...] = (1e-3, 3e-3)
LEARNABLE_WD_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2)
MLP_H_GRID: tuple[int, ...] = (16, 32)
ATTN_DA_GRID: tuple[int, ...] = (8, 16)
DROPOUT_GRID: tuple[float, ...] = (0.0, 0.1)

LEARNABLE_BATCH_SIZE: int = 64
LEARNABLE_MAX_EPOCHS: int = 200
LEARNABLE_PATIENCE: int = 10
LEARNABLE_GRAD_CLIP: float = 5.0
LEARNABLE_N_FOLDS: int = 5
TIE_TOL: float = 1e-4

# Mapping from ablation variant ID to (method_name, description)
ABLATION_VARIANTS: list[tuple[str, str, str]] = [
    ("A0", "seraf_u", "full SERAF-U"),
    ("A1", "seraf_A1", "minus coherence"),
    ("A2", "seraf_A2", "minus coverage"),
    ("A3", "seraf_A3", "minus co-support"),
    ("A4", "seraf_A4", "minus saturation"),
    ("A5", "seraf_A5", "minus shrinkage"),
    ("A6", "seraf_A6", "minus anisotropy centring"),
    ("A7", "seraf_A7", "fixed gamma=1"),
    ("P", "seraf_p", "pair-level SERAF-P"),
    ("C2", "seraf_C2", "min-max calibration"),
    ("C3", "seraf_C3", "rank-percentile calibration"),
    ("C4", "seraf_C4", "temperature log-softmax calibration"),
    ("C5", "seraf_C5", "no calibration"),
]

# Pre-tuned per-rho backbone hyperparams from v13b (All_Beauty & Handmade_Products)
V13B_BACKBONE_HYPERPARAMS: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
    "all_beauty": {
        "bpr": {
            "10": {"embedding_dim": 64, "epochs": 320, "lr": 0.02, "reg": 0.0001, "tuned_at_rho": "10"},
            "30": {"embedding_dim": 32, "epochs": 200, "lr": 0.001, "reg": 0.0001, "tuned_at_rho": "30"},
            "50": {"embedding_dim": 64, "epochs": 320, "lr": 0.002, "reg": 0.0001, "tuned_at_rho": "50"},
            "70": {"embedding_dim": 64, "epochs": 800, "lr": 0.001, "reg": 0.0001, "tuned_at_rho": "70"},
            "100": {"embedding_dim": 64, "epochs": 800, "lr": 0.001, "reg": 0.0001, "tuned_at_rho": "100"},
        },
        "lightgcn": {
            "10": {"embedding_dim": 512, "epochs": 320, "lr": 0.005, "reg": 0.1, "tuned_at_rho": "10"},
            "30": {"embedding_dim": 64, "epochs": 400, "lr": 0.005, "reg": 0.1, "tuned_at_rho": "30"},
            "50": {"embedding_dim": 64, "epochs": 800, "lr": 0.001, "reg": 0.1, "tuned_at_rho": "50"},
            "70": {"embedding_dim": 64, "epochs": 200, "lr": 0.002, "reg": 0.1, "tuned_at_rho": "70"},
            "100": {"embedding_dim": 64, "epochs": 400, "lr": 0.001, "reg": 0.03, "tuned_at_rho": "100"},
        },
        "ease": {
            "10": {"lam": 0.2, "tuned_at_rho": "10"},
            "30": {"lam": 10.0, "tuned_at_rho": "30"},
            "50": {"lam": 1.0, "tuned_at_rho": "50"},
            "70": {"lam": 0.2, "tuned_at_rho": "70"},
            "100": {"lam": 0.5, "tuned_at_rho": "100"},
        },
        "gfcf": {
            "10": {"alpha": 0.05, "rank": 2048, "tuned_at_rho": "10"},
            "30": {"alpha": 0.3, "rank": 2048, "tuned_at_rho": "30"},
            "50": {"alpha": 0.5, "rank": 1024, "tuned_at_rho": "50"},
            "70": {"alpha": 0.05, "rank": 2048, "tuned_at_rho": "70"},
            "100": {"alpha": 0.05, "rank": 2048, "tuned_at_rho": "100"},
        },
        "turbocf": {
            "10": {"alpha": 0.7, "filter": 1, "s": 0.2, "tuned_at_rho": "10"},
            "30": {"alpha": 0.7, "filter": 1, "s": 0.2, "tuned_at_rho": "30"},
            "50": {"alpha": 0.7, "filter": 1, "s": 0.2, "tuned_at_rho": "50"},
            "70": {"alpha": 0.8, "filter": 1, "s": 0.2, "tuned_at_rho": "70"},
            "100": {"alpha": 0.8, "filter": 1, "s": 0.2, "tuned_at_rho": "100"},
        },
        "multvae": {
            "10": {"beta": 2.0, "epochs": 20, "hidden_dim": 600, "latent_dim": 64, "lr": 0.001, "tuned_at_rho": "10"},
            "30": {"beta": 2.0, "epochs": 40, "hidden_dim": 600, "latent_dim": 128, "lr": 0.001, "tuned_at_rho": "30"},
            "50": {"beta": 2.4, "epochs": 80, "hidden_dim": 600, "latent_dim": 128, "lr": 0.001, "tuned_at_rho": "50"},
            "70": {"beta": 2.4, "epochs": 80, "hidden_dim": 600, "latent_dim": 128, "lr": 0.001, "tuned_at_rho": "70"},
            "100": {"beta": 2.0, "epochs": 80, "hidden_dim": 600, "latent_dim": 64, "lr": 0.001, "tuned_at_rho": "100"},
        },
        "itemcf": {
            str(r): {"top_n": 20, "tuned_at_rho": "fixed"} for r in RHOS
        },
    },
    "handmade": {
        "bpr": {
            "10": {"embedding_dim": 128, "epochs": 200, "lr": 0.005, "reg": 0.0001, "tuned_at_rho": "10"},
            "30": {"embedding_dim": 128, "epochs": 40, "lr": 0.005, "reg": 0.0001, "tuned_at_rho": "30"},
            "50": {"embedding_dim": 512, "epochs": 80, "lr": 0.005, "reg": 0.0001, "tuned_at_rho": "50"},
            "70": {"embedding_dim": 512, "epochs": 800, "lr": 0.01, "reg": 0.0001, "tuned_at_rho": "70"},
            "100": {"embedding_dim": 512, "epochs": 800, "lr": 0.01, "reg": 0.0001, "tuned_at_rho": "100"},
        },
        "lightgcn": {
            "10": {"embedding_dim": 256, "epochs": 800, "lr": 0.005, "reg": 0.1, "tuned_at_rho": "10"},
            "30": {"embedding_dim": 256, "epochs": 400, "lr": 0.005, "reg": 0.1, "tuned_at_rho": "30"},
            "50": {"embedding_dim": 256, "epochs": 400, "lr": 0.002, "reg": 0.1, "tuned_at_rho": "50"},
            "70": {"embedding_dim": 256, "epochs": 400, "lr": 0.005, "reg": 0.1, "tuned_at_rho": "70"},
            "100": {"embedding_dim": 128, "epochs": 400, "lr": 0.001, "reg": 0.1, "tuned_at_rho": "100"},
        },
        "ease": {
            "10": {"lam": 10.0, "tuned_at_rho": "10"},
            "30": {"lam": 10.0, "tuned_at_rho": "30"},
            "50": {"lam": 5.0, "tuned_at_rho": "50"},
            "70": {"lam": 50.0, "tuned_at_rho": "70"},
            "100": {"lam": 500.0, "tuned_at_rho": "100"},
        },
        "gfcf": {
            "10": {"alpha": 0.05, "rank": 1024, "tuned_at_rho": "10"},
            "30": {"alpha": 0.05, "rank": 1024, "tuned_at_rho": "30"},
            "50": {"alpha": 0.05, "rank": 512, "tuned_at_rho": "50"},
            "70": {"alpha": 0.05, "rank": 2048, "tuned_at_rho": "70"},
            "100": {"alpha": 0.05, "rank": 1024, "tuned_at_rho": "100"},
        },
        "turbocf": {
            "10": {"alpha": 0.3, "filter": 1, "s": 0.4, "tuned_at_rho": "10"},
            "30": {"alpha": 0.3, "filter": 1, "s": 0.4, "tuned_at_rho": "30"},
            "50": {"alpha": 0.3, "filter": 1, "s": 0.4, "tuned_at_rho": "50"},
            "70": {"alpha": 0.3, "filter": 1, "s": 0.4, "tuned_at_rho": "70"},
            "100": {"alpha": 0.3, "filter": 1, "s": 0.2, "tuned_at_rho": "100"},
        },
        "multvae": {
            "10": {"beta": 2.4, "epochs": 40, "hidden_dim": 600, "latent_dim": 128, "lr": 0.001, "tuned_at_rho": "10"},
            "30": {"beta": 2.4, "epochs": 40, "hidden_dim": 600, "latent_dim": 128, "lr": 0.001, "tuned_at_rho": "30"},
            "50": {"beta": 2.0, "epochs": 40, "hidden_dim": 600, "latent_dim": 512, "lr": 0.001, "tuned_at_rho": "50"},
            "70": {"beta": 2.0, "epochs": 80, "hidden_dim": 600, "latent_dim": 256, "lr": 0.001, "tuned_at_rho": "70"},
            "100": {"beta": 2.0, "epochs": 80, "hidden_dim": 600, "latent_dim": 256, "lr": 0.001, "tuned_at_rho": "100"},
        },
        "itemcf": {
            str(r): {"top_n": 20, "tuned_at_rho": "fixed"} for r in RHOS
        },
    },
    # Clothing uses all_beauty's v13b configs as transfer defaults unless re-tuned
    "clothing": {
        "ease": {str(r): {"lam": 1.0, "tuned_at_rho": "transfer"} for r in RHOS},
        "lightgcn": {
            str(r): {"embedding_dim": 64, "epochs": 320, "lr": 0.002, "reg": 0.1, "tuned_at_rho": "transfer"}
            for r in RHOS
        },
        "gfcf": {str(r): {"alpha": 0.1, "rank": 1024, "tuned_at_rho": "transfer"} for r in RHOS},
        "itemcf": {str(r): {"top_n": 20, "tuned_at_rho": "fixed"} for r in RHOS},
    },
}
