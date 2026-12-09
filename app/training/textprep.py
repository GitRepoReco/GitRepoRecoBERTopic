"""Texte d'un repo pour BERTopic : le texte ne sert qu'à NOMMER les topics (le regroupement vient des embeddings).

On retire ce qui n'a pas de sens thématique : badges, images, blocs de code, URL, HTML, tableaux, boilerplate de licence.
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_RE = [
    (re.compile(r"<!--.*?-->", re.S), " "),                                   # commentaires HTML
    (re.compile(r"```.*?```", re.S), " "),                                    # blocs de code
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),                               # images et badges markdown
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),                            # [texte](lien) -> texte
    (re.compile(r"<[^>]+>"), " "),                                            # balises HTML
    (re.compile(r"https?://\S+|www\.\S+"), " "),                              # URL
    (re.compile(r"`[^`]*`"), " "),                                            # code en ligne
    (re.compile(r"[|#*>_=~\-]{2,}"), " "),                                    # séparateurs markdown, tableaux
    (re.compile(r"\S+@\S+\.\S+"), " "),                                       # adresses e-mail
    (re.compile(r"[^.\n]*\b(?:code of conduct|trademarks?|licensed under|copyright)\b[^.\n]*\.?", re.I), " "),   # boilerplate
]


def clean_readme(text, n: int) -> str:
    if not isinstance(text, str) or n <= 0:
        return ""
    for rx, rep in _RE:
        text = rx.sub(rep, text)
    text = re.sub(r"[^\w\s\.\+#'-]", " ", text)                               # emojis et ponctuation
    return re.sub(r"\s+", " ", text).strip()[:n]


def _s(x) -> str:
    return x if isinstance(x, str) else ""


def build_doc(name, description, topics, readme, readme_chars: int) -> str:
    parts = [re.sub(r"[-_.]+", " ", _s(name)), _s(description), " ".join(map(str, topics or [])), clean_readme(readme, readme_chars)]
    return re.sub(r"\s+", " ", " . ".join(p for p in parts if p)).strip()


FR = ("le la les un une des du de d l et ou en au aux ce cet cette ces je tu il elle on nous vous ils elles qui que quoi dont où pour par sur "
      "sous avec sans dans est sont être avoir fait faire plus moins très aussi mais donc car comme si ne pas se sa son ses leur leurs notre "
      "votre ici cela ça").split()
README_NOISE = (
    "github gitlab repo repository project readme install installation installing usage use used using license licence mit apache gpl bsd copyright "
    "contributing contribution contributions contributors contributor documentation docs doc https http www com org io npm pip git clone run build "
    "getting started example examples support version release releases features feature file files simple easy new based md svg png badge badges "
    "status author authors star stars fork forks issue issues pull request requests thanks please see also need needs open source "
    "trademarks trademark opencode microsoftcom conduct contact unless copy maintainers sponsors sponsor donate shields travis circleci codecov "
    "coveralls npmjs todo tbd wip "
    "obtain required applicable agreed writing compliance governed permissions limitations express implied warranties warranty conditions kind "
    "distributed basis licensed licenses granted permission person obtaining software associated documentation "
    "emsp ensp nbsp amp quot heavycheckmark whitecheckmark heavy checkmark").split()
STOP = sorted(set(ENGLISH_STOP_WORDS) | set(FR) | set(README_NOISE))
TOKEN_PATTERN = r"(?u)\b[^\W\d_][\w\-]+\b"
