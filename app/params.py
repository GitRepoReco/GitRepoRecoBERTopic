"""Hyperparameters of a training run. The bounds protect the server (memory, duration) as much as they guide the user."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TrainParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # --- data ---
    sample_size: int = Field(0, ge=0, le=2_000_000, description="Number of repos used (0 = the whole embedded corpus).")
    seed: int = Field(42, ge=0, le=2**31 - 1)
    holdout_frac: float = Field(0.10, ge=0.0, le=0.3, description="Share set aside for validation (transform on repos never seen).")
    readme_chars: int = Field(1500, ge=0, le=4000, description="Beginning of the README kept after cleaning.")
    min_text_chars: int = Field(30, ge=0, le=1000, description="Minimum text length to enter the fit (otherwise it cannot be named).")
    # --- granularity: the 3 main settings ---
    min_cluster_size: int = Field(30, ge=5, le=500, description="Smaller = more, finer topics.")
    min_samples: int = Field(3, ge=1, le=50, description="Smaller = fewer outliers, noisier topics.")
    umap_neighbors: int = Field(15, ge=2, le=200, description="Smaller = more local structure.")
    cluster_selection: Literal["leaf", "eom"] = Field("leaf", description="leaf = fine; eom = bigger clusters.")
    umap_dims: int = Field(5, ge=2, le=50)
    # --- topic vocabulary ---
    top_words: int = Field(10, ge=3, le=30)
    ngram_max: int = Field(2, ge=1, le=3)
    min_df: int = Field(5, ge=1, le=100)
    max_df: float = Field(0.3, gt=0.0, le=1.0)
    max_features: int = Field(300_000, ge=1000, le=3_000_000, description="Vocabulary cap (words + bigrams) of the c-TF-IDF matrix.")
    # --- per-repo distribution ---
    temperature: float = Field(0.005, ge=0.0005, le=0.1, description="softmax(cos / T): smaller = more concentrated distribution.")
    # --- after training ---
    evaluate_holdout: bool = Field(True, description="Computes stability on the hold-out (BERTopic transform: a few more minutes).")
    auto_evaluate: bool = Field(True, description="Runs the recommendation evaluation once the model is trained and assigned.")


DEFAULTS = TrainParams().model_dump()


def schema() -> dict:
    """Defaults + bounds + descriptions, to build the form on the website side."""
    out = {}
    for name, f in TrainParams.model_fields.items():
        meta = {"default": f.default, "description": f.description}
        for m in f.metadata:
            for attr in ("ge", "le", "gt", "lt"):
                if hasattr(m, attr):
                    meta[{"ge": "min", "le": "max", "gt": "exclusive_min", "lt": "exclusive_max"}[attr]] = getattr(m, attr)
        if getattr(f.annotation, "__args__", None) and f.annotation is not bool:
            meta["choices"] = list(f.annotation.__args__) if isinstance(f.annotation.__args__[0], str) else None
        meta["type"] = "bool" if f.annotation is bool else "float" if f.annotation is float else "int" if f.annotation is int else "choice"
        out[name] = meta
    return out
