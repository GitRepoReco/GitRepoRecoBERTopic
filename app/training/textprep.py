"""Text of a repo for BERTopic: the text is only used to NAME the topics (the grouping comes from the embeddings).

We remove what carries no thematic meaning: badges, images, code blocks, URLs, HTML, tables, license boilerplate.
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_RE = [
    (re.compile(r"<!--.*?-->", re.S), " "),                                   # HTML comments
    (re.compile(r"```.*?```", re.S), " "),                                    # code blocks
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),                               # markdown images and badges
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),                            # [text](link) -> text
    (re.compile(r"<[^>]+>"), " "),                                            # HTML tags
    (re.compile(r"https?://\S+|www\.\S+"), " "),                              # URL
    (re.compile(r"`[^`]*`"), " "),                                            # inline code
    (re.compile(r"[|#*>_=~\-]{2,}"), " "),                                    # markdown separators, tables
    (re.compile(r"\S+@\S+\.\S+"), " "),                                       # e-mail addresses
    (re.compile(r"[^.\n]*\b(?:code of conduct|trademarks?|licensed under|copyright)\b[^.\n]*\.?", re.I), " "),   # boilerplate
]


def clean_readme(text, n: int) -> str:
    if not isinstance(text, str) or n <= 0:
        return ""
    for rx, rep in _RE:
        text = rx.sub(rep, text)
    text = re.sub(r"[^\w\s\.\+#'-]", " ", text)                               # emojis and punctuation
    return re.sub(r"\s+", " ", text).strip()[:n]


def _s(x) -> str:
    return x if isinstance(x, str) else ""


def build_doc(name, description, topics, readme, readme_chars: int) -> str:
    parts = [re.sub(r"[-_.]+", " ", _s(name)), _s(description), " ".join(map(str, topics or [])), clean_readme(readme, readme_chars)]
    return re.sub(r"\s+", " ", " . ".join(p for p in parts if p)).strip()


FR = (   # French stopwords (functional data: READMEs written in French are filtered with them)
   "le la les un une des du de d l et ou en au aux ce cet cette ces je tu il elle on nous vous ils elles qui que quoi dont où pour par sur "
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
