import re
from pathlib import Path


def init_project_context():
    """动态导入父模块"""
    import os
    import sys

    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../..")
    )
    if project_root not in sys.path:
        sys.path.insert(0, project_root)


init_project_context()

# Windows: preload the venv's onnxruntime.dll before sherpa_onnx is used.
import core.utils.onnx  # noqa: F401

from core.utils.config import ConfigManager
from core.utils.file import get_model_file_path
from core.utils.logger import logger


def should_generate_keywords():
    """Return whether keyword generation should run."""
    import os

    ha_enabled = os.environ.get("HA_ENABLE", "1").strip().lower() in (
        "1", "true", "yes", "on",
    )
    if not ha_enabled:
        return False, "HA_ENABLE is disabled"

    return True, ""


def get_args():
    config = ConfigManager.instance()
    tokens_type = "cjkchar+bpe"
    tokens = get_model_file_path("tokens.txt")
    bpe_model = get_model_file_path("bpe.model")
    output = get_model_file_path("keywords.txt")
    keywords = config.get_app_config("wakeup.keywords", [])
    texts = [f"{keyword.upper()}" for keyword in keywords]
    return locals()


def _load_token_ranks(tokens_path: str) -> dict[str, int]:
    """Load token -> rank (id) mapping from Sherpa tokens.txt."""
    ranks: dict[str, int] = {}
    try:
        for line in Path(tokens_path).read_text(encoding="utf8").splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[1].isdigit():
                ranks[parts[0]] = int(parts[1])
    except Exception:
        pass
    return ranks


def expand_homophone_keywords(
    keywords: list[str],
    tokens_path: str,
    rare_rank_threshold: int = 1200,
    max_variants_per_keyword: int = 4,
) -> list[tuple[str, str, float]]:
    """Expand rare CJK characters in wake words to high-frequency exact homophones.

    Character-level KWS models (e.g. WenetSpeech) assign much lower acoustic probability
    to rare characters like 辰 (#2916) than common homophones like 陈 (#866) / 晨 (#1355).
    Mapping top homophones back to `@<original_keyword>` boosts recall without changing
    the displayed wake word.
    """
    ranks = _load_token_ranks(tokens_path)
    try:
        from pypinyin import Style, pinyin
    except Exception:
        return [(kw, kw, 1.0) for kw in keywords]

    # Build reverse index: exact-tone pinyin (e.g. 'chen2') -> sorted common CJK tokens
    py_to_chars: dict[str, list[tuple[int, str]]] = {}
    for tok, rank in ranks.items():
        if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
            pys = pinyin(tok, style=Style.TONE3, heteronym=False)
            if pys and pys[0]:
                py_to_chars.setdefault(pys[0][0], []).append((rank, tok))
    for lst in py_to_chars.values():
        lst.sort(key=lambda item: item[0])

    results: list[tuple[str, str, float]] = []
    seen_variants: set[str] = set()

    def _add(variant: str, tag: str, score: float) -> bool:
        if variant in seen_variants:
            return False
        seen_variants.add(variant)
        results.append((variant, tag, score))
        return True

    for kw in keywords:
        kw = kw.strip()
        if not kw:
            continue
        rare_chars: dict[str, list[str]] = {}
        for ch in kw:
            if "\u4e00" <= ch <= "\u9fff" and ranks.get(ch, 99999) > rare_rank_threshold:
                if ch in rare_chars:
                    continue
                pys = pinyin(ch, style=Style.TONE3, heteronym=False)
                if not pys or not pys[0]:
                    continue
                exact_py = pys[0][0]
                cands = [
                    c for _r, c in py_to_chars.get(exact_py, [])
                    if c != ch
                ][:3]
                # Also include flat/retroflex or en/eng top-1 common homophone if available
                if exact_py.endswith(("en1", "en2", "en3", "en4")):
                    eng_py = exact_py[:-3] + "eng" + exact_py[-1]
                    eng_cands = [c for _r, c in py_to_chars.get(eng_py, []) if c != ch][:1]
                    for ec in eng_cands:
                        if ec not in cands:
                            cands.append(ec)
                if cands:
                    rare_chars[ch] = cands

        boost = 1.5 if rare_chars else 1.0
        _add(kw, kw, boost)

        if rare_chars:
            added = 0
            # 1) Jointly replace ALL rare chars with their top high-frequency homophones
            #    (fixes multi-rare wake words like 哎辰辰 -> 唉陈陈 / 诶辰辰 -> 唉陈陈).
            if len(rare_chars) >= 2:
                top_combos = [
                    {rch: reps[0] for rch, reps in rare_chars.items()},
                ]
                items_rc = list(rare_chars.items())
                if len(items_rc[1][1]) >= 2:
                    top_combos.append({items_rc[0][0]: items_rc[0][1][0], items_rc[1][0]: items_rc[1][1][1]})
                for mapping in top_combos:
                    variant = kw
                    for rch, rep in mapping.items():
                        variant = variant.replace(rch, rep)
                    if _add(variant, kw, 1.5):
                        added += 1

            # 2) Single-char replacements (handles 辰辰 -> 陈陈 / 晨晨 / 沉沉)
            for rare_ch, replacements in rare_chars.items():
                for rep in replacements:
                    if added >= max_variants_per_keyword:
                        break
                    variant = kw.replace(rare_ch, rep)
                    v_boost = 1.2 if added >= 3 else 1.5
                    if _add(variant, kw, v_boost):
                        added += 1

        # Spoken interjections '诶' (#3726) and '哎' (#1597) are acoustically decoded across
        # high-frequency tokens ('唉'/'哎'/'爱'); expand symmetrically with top homophones of
        # the tail (e.g. 辰辰 -> 辰辰 / 陈陈 / 晨晨) so 哎辰辰 / 诶辰辰 / 爱晨晨 all match cleanly.
        if kw and kw[0] in ("诶", "哎") and len(kw) >= 3:
            tail = kw[1:]
            tail_variants = [tail]
            for rare_ch, replacements in rare_chars.items():
                if rare_ch in tail and replacements:
                    for rep in replacements[:2]:
                        tv = tail.replace(rare_ch, rep)
                        if tv not in tail_variants:
                            tail_variants.append(tv)
            for lead in ("唉", "哎", "爱"):
                for tv in tail_variants[:3]:
                    _add(lead + tv, kw, 1.5)

    return results


def main():
    should_run, reason = should_generate_keywords()
    if not should_run:
        logger.debug(f"Keyword generation skipped: {reason}", module="KWS")
        return 0

    required_files = [
        get_model_file_path("tokens.txt"),
        get_model_file_path("bpe.model"),
    ]
    missing_files = [path for path in required_files if not Path(path).is_file()]
    if missing_files:
        logger.debug(
            "Keyword generation failed: missing model files: "
            f"{', '.join(missing_files)}",
            module="KWS",
        )
        return 1

    from sherpa_onnx import text2token

    args = get_args()
    expanded = expand_homophone_keywords(
        args["texts"],
        tokens_path=args["tokens"],
    )
    encoded_texts = text2token(
        [variant for variant, _tag, _boost in expanded],
        tokens=args["tokens"],
        tokens_type=args["tokens_type"],
        bpe_model=args["bpe_model"],
    )
    with open(args["output"], "w", encoding="utf8") as f:
        for txt, (_variant, tag, boost) in zip(encoded_texts, expanded):
            line = "".join(txt)
            boost_part = f" :{boost:.1f}" if boost > 1.0 else ""
            if re.match(r"^[▁A-Z\s]+$", line):
                f.write(" ".join(txt) + boost_part + "\n")
            else:
                f.write(" ".join(txt) + boost_part + f" @{tag}" + "\n")
    logger.debug(f"Keyword file generated: {args['output']}", module="KWS")
    return 0


_WAKE_CLEAN_RE = re.compile(r"[^\u4e00-\u9fffa-zA-Z0-9]+")
_ASCII_TOKEN_RE = re.compile(r"[a-zA-Z]+|[\u4e00-\u9fff]")
_INTERJECTION_EQ = frozenset({"ai", "ei", "hey", "hi", "a", "e", "hei", "hai", "wei"})
_FILLER_LEAD_SYLLABLES = frozenset({"a", "en", "o", "e", "ng"})
# Second-syllable reverberation near-confusions for repeated 'chen' (e.g. 喂陈春 / 喂陈深)
_REDUPLICATED_CHEN_TAIL = frozenset({"chen", "shen", "chun", "zhen", "cheng"})


def _normalize_syllable(syl: str) -> str:
    s = (syl or "").strip().lower()
    if s in _INTERJECTION_EQ:
        return "ai"
    # Merge common southern Mandarin / reverberation en<->eng confusion (chen/cheng)
    if s.endswith("eng") and len(s) >= 4:
        return s[:-1]
    return s


def _syllable_seq_matches(seq: list[str], kw_syls: list[str]) -> bool:
    klen = len(kw_syls)
    if len(seq) < klen:
        return False
    if seq[:klen] == kw_syls:
        return True
    # Allow reverberation drift ONLY on the final repeated 'chen' syllable when all
    # preceding syllables (including the first 'chen') match exactly (e.g. 喂陈春 / 喂陈深 -> 哎辰辰).
    if klen >= 3 and kw_syls[-1] == "chen" and kw_syls[-2] == "chen":
        if seq[: klen - 1] == kw_syls[: klen - 1] and seq[klen - 1] in _REDUPLICATED_CHEN_TAIL:
            return True
    return False


def _text_to_norm_syllables(text: str) -> list[str]:
    cleaned = _WAKE_CLEAN_RE.sub("", (text or "").strip()).lower()
    if not cleaned:
        return []
    try:
        from pypinyin import Style, pinyin
    except Exception:
        return []
    out: list[str] = []
    for tok in _ASCII_TOKEN_RE.findall(cleaned):
        if tok.isascii():
            out.append(_normalize_syllable(tok))
        else:
            pys = pinyin(tok, style=Style.NORMAL, heteronym=False)
            if pys and pys[0] and pys[0][0]:
                out.append(_normalize_syllable(pys[0][0]))
    return out


def match_wakeword_text(
    text: str,
    keywords: list[str],
    max_chars: int = 14,
) -> str | None:
    """Stage-2 local ASR wakeword verifier using tone-less pinyin prefix matching.

    Strictly checks prefix position and short utterance length so TV/ambient dialogue
    never false-triggers while recovering faint/reverberant far-field wake words that
    streaming 3.3M KWS missed (e.g. 'hey 陈晨' / '喂陈春' / '喂陈深' -> '哎辰辰').
    """
    cleaned = _WAKE_CLEAN_RE.sub("", (text or "").strip())
    if not cleaned or len(cleaned) > max_chars:
        return None
    syls = _text_to_norm_syllables(cleaned)
    if len(syls) < 3:
        return None

    # Allow at most 1 short leading filler syllable (e.g. '嗯 哎辰辰')
    candidate_slices = [syls]
    if len(syls) >= 4 and syls[0] in _FILLER_LEAD_SYLLABLES:
        candidate_slices.append(syls[1:])

    for kw in keywords:
        kw_clean = (kw or "").strip()
        if not kw_clean:
            continue
        kw_syls = _text_to_norm_syllables(kw_clean)
        if len(kw_syls) < 3:
            continue
        for seq in candidate_slices:
            if _syllable_seq_matches(seq, kw_syls):
                return kw_clean
    return None


if __name__ == "__main__":
    raise SystemExit(main())
