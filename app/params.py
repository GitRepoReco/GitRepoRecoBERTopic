"""Hyperparamètres d'un entraînement. Les bornes protègent le serveur (mémoire, durée) autant qu'elles guident l'utilisateur."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TrainParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # --- données ---
    sample_size: int = Field(0, ge=0, le=2_000_000, description="Nombre de repos utilisés (0 = tout le corpus embeddé).")
    seed: int = Field(42, ge=0, le=2**31 - 1)
    holdout_frac: float = Field(0.10, ge=0.0, le=0.3, description="Part mise de côté pour valider (transform sur des repos jamais vus).")
    readme_chars: int = Field(1500, ge=0, le=4000, description="Début du README conservé après nettoyage.")
    min_text_chars: int = Field(30, ge=0, le=1000, description="Texte minimal pour entrer dans le fit (sinon impossible à nommer).")
    # --- granularité : les 3 réglages principaux ---
    min_cluster_size: int = Field(30, ge=5, le=500, description="Plus petit = plus de topics, plus fins.")
    min_samples: int = Field(3, ge=1, le=50, description="Plus petit = moins d'outliers, topics plus bruités.")
    umap_neighbors: int = Field(15, ge=2, le=200, description="Plus petit = structure plus locale.")
    cluster_selection: Literal["leaf", "eom"] = Field("leaf", description="leaf = fin ; eom = plus gros clusters.")
    umap_dims: int = Field(5, ge=2, le=50)
    # --- vocabulaire des topics ---
    top_words: int = Field(10, ge=3, le=30)
    ngram_max: int = Field(2, ge=1, le=3)
    min_df: int = Field(5, ge=1, le=100)
    max_df: float = Field(0.3, gt=0.0, le=1.0)
    max_features: int = Field(300_000, ge=1000, le=3_000_000, description="Plafond du vocabulaire (mots + bigrammes) de la matrice c-TF-IDF.")
    # --- distribution par repo ---
    temperature: float = Field(0.005, ge=0.0005, le=0.1, description="softmax(cos / T) : plus petit = distribution plus concentrée.")
    # --- suites de l'entraînement ---
    evaluate_holdout: bool = Field(True, description="Calcule la stabilité sur le hold-out (transform BERTopic : quelques minutes de plus).")
    auto_evaluate: bool = Field(True, description="Lance l'évaluation de recommandation une fois le modèle entraîné et assigné.")


DEFAULTS = TrainParams().model_dump()


def schema() -> dict:
    """Valeurs par défaut + bornes + descriptions, pour construire le formulaire côté site."""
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
