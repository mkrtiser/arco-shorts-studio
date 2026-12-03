from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from typing import Any


RU_TEXT_BANKS: dict[str, tuple[str, ...]] = {
    "intrigue": (
        "Подождите следующую ноту",
        "Эта нота меняет всю фразу",
        "Угадаете, куда пойдёт мелодия?",
        "Здесь фраза поворачивает неожиданно",
        "Самое интересное — через мгновение",
        "Вы слышите скрытый поворот?",
        "Неожиданное начинается прямо сейчас",
        "Что изменится через секунду?",
    ),
    "musical": (
        "Смычок здесь решает всё",
        "Здесь важна не скорость",
        "Слушайте смену краски",
        "Одна атака меняет всю фразу",
        "Пульс продолжается даже в паузе",
        "Интонация начинается до ноты",
        "Левая рука — только половина дела",
        "Вся кульминация — в движении смычка",
    ),
    "emotion": (
        "Вот зачем нужна живая музыка",
        "Тот момент, когда зал замирает",
        "Музыка говорит раньше слов",
        "Напряжение, которое нельзя спрятать",
        "Одна фраза — целая история",
        "Здесь уже невозможно играть спокойно",
        "Момент, который остаётся после концерта",
        "Когда оркестр отпускает солиста",
    ),
    "humor": (
        "Спокойно. Это всего лишь пассаж.",
        "Пальцы уже знают, что делать",
        "Композитор явно верил в скрипача",
        "Смычок: план был другой",
        "Самое время не промахнуться",
        "Оркестр ждёт. Почти.",
        "Обычный спокойный день скрипача",
        "Когда «ещё раз» стало опасно",
    ),
    "poetic": (
        "Тишина тоже держит пульс",
        "Нота остаётся после смычка",
        "Мелодия на секунду теряет землю",
        "Воздух между двумя нотами",
        "Фраза ещё не отпускает",
        "Свет внутри одной ноты",
        "Конец уже помнит начало",
        "Музыка продолжает дышать",
    ),
}


EN_TEXT_BANKS: dict[str, tuple[str, ...]] = {
    "intrigue": (
        "Wait for the next note",
        "This note changes the whole phrase",
        "Can you guess where the melody goes?",
        "The phrase turns here",
        "The best part is one second away",
        "Did you hear that turn?",
        "It starts right now",
        "What changes in one second?",
    ),
    "musical": (
        "The bow decides everything here",
        "This is not about speed",
        "Listen to the change of color",
        "One attack changes the whole phrase",
        "The pulse continues through the silence",
        "Intonation starts before the note",
        "The left hand is only half the story",
        "The climax lives in the bow",
    ),
    "emotion": (
        "This is why live music matters",
        "The moment the hall holds its breath",
        "Music speaks before words",
        "Tension you cannot hide",
        "One phrase, an entire story",
        "There is no calm way through this",
        "The moment that stays after the concert",
        "When the orchestra lets the soloist fly",
    ),
    "humor": (
        "Relax. It is only a passage.",
        "The fingers already know",
        "The composer really trusted the violinist",
        "The bow had other plans",
        "Perfect time not to miss",
        "The orchestra is waiting. Almost.",
        "Just another calm violin day",
        "When “one more time” became dangerous",
    ),
    "poetic": (
        "Silence keeps the pulse too",
        "The note remains after the bow",
        "The melody loses the ground for a moment",
        "The air between two notes",
        "The phrase is not letting go yet",
        "Light inside a single note",
        "The ending already remembers the beginning",
        "The music keeps breathing",
    ),
}


IT_TEXT_BANKS: dict[str, tuple[str, ...]] = {
    "intrigue": (
        "Aspettate la prossima nota",
        "Questa nota cambia tutta la frase",
        "Indovinate dove va la melodia?",
        "Qui la frase prende un'altra strada",
        "Il momento migliore arriva tra un secondo",
        "Avete sentito quella svolta?",
        "Comincia proprio adesso",
        "Cosa cambia tra un secondo?",
    ),
    "musical": (
        "Qui decide tutto l'arco",
        "Qui non conta la velocità",
        "Ascoltate il cambio di colore",
        "Un solo attacco cambia tutta la frase",
        "Il ritmo continua anche nel silenzio",
        "L'intonazione nasce prima della nota",
        "La mano sinistra è solo metà del lavoro",
        "Il culmine è tutto nell'arco",
    ),
    "emotion": (
        "Ecco perché la musica dal vivo conta",
        "Il momento in cui la sala trattiene il respiro",
        "La musica parla prima delle parole",
        "Una tensione impossibile da nascondere",
        "Una frase, una storia intera",
        "Qui è impossibile suonare con calma",
        "Il momento che resta dopo il concerto",
        "Quando l'orchestra lascia volare il solista",
    ),
    "humor": (
        "Tranquilli. È solo un passaggio.",
        "Le dita sanno già cosa fare",
        "Il compositore si fidava molto del violinista",
        "L'arco aveva altri piani",
        "Il momento perfetto per non sbagliare",
        "L'orchestra aspetta. Quasi.",
        "Una normale giornata tranquilla da violinista",
        "Quando «ancora una volta» diventa pericoloso",
    ),
    "poetic": (
        "Anche il silenzio tiene il ritmo",
        "La nota resta dopo l'arco",
        "La melodia perde terra per un istante",
        "L'aria tra due note",
        "La frase non lascia ancora andare",
        "La luce dentro una sola nota",
        "La fine ricorda già l'inizio",
        "La musica continua a respirare",
    ),
}


TEXT_BANKS = {"ru": RU_TEXT_BANKS, "en": EN_TEXT_BANKS, "it": IT_TEXT_BANKS}


CATEGORY_META = {
    "intrigue": ("Интрига", "заставляет дождаться музыкального ответа", 1.00),
    "musical": ("Музыкально", "даёт слушателю конкретную деталь", 0.92),
    "emotion": ("Эмоция", "объясняет ценность момента без кликбейта", 0.86),
    "humor": ("С юмором", "лёгкая самоирония без обесценивания музыки", 0.82),
    "poetic": ("Поэтично", "создаёт настроение и узнаваемый голос", 0.78),
}


def normalize_overlay_text(value: Any, limit: int = 96) -> str:
    """Keep on-video copy short, single-purpose, and safe for ASS rendering."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit].rstrip()


def _seed_for_clip(clip: dict[str, Any]) -> int:
    seed = "|".join(
        str(clip.get(key) or "")
        for key in ("clip_id", "source_title", "start", "end")
    )
    return int(hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12], 16)


def _tailored_text(
    category: str, clip: dict[str, Any], index: int, language: str
) -> str:
    social = clip.get("social") or {}
    factors = social.get("factors") or {}
    loop = float(factors.get("loop") or 0.0)
    payoff = float(factors.get("payoff") or 0.0)
    first_second = float(factors.get("first_second") or 0.0)
    tailored = {
        "ru": {
            "payoff": "Кульминация начинается не там, где ждёшь",
            "opening": "С первой ноты — без пути назад",
            "loop_music": "Слышите, как конец возвращает начало?",
            "loop_poetic": "Конец уже помнит начало",
        },
        "en": {
            "payoff": "The climax begins where you least expect it",
            "opening": "From the first note, there is no way back",
            "loop_music": "Can you hear the ending return to the start?",
            "loop_poetic": "The ending already remembers the beginning",
        },
        "it": {
            "payoff": "Il culmine comincia dove meno te lo aspetti",
            "opening": "Dalla prima nota, non si torna indietro",
            "loop_music": "Sentite come la fine ritorna all'inizio?",
            "loop_poetic": "La fine ricorda già l'inizio",
        },
    }[language]
    if category == "intrigue" and payoff >= 78:
        return tailored["payoff"]
    if category == "intrigue" and first_second >= 84:
        return tailored["opening"]
    if category == "musical" and loop >= 76:
        return tailored["loop_music"]
    if category == "poetic" and loop >= 72:
        return tailored["loop_poetic"]
    bank = TEXT_BANKS[language][category]
    return bank[index % len(bank)]


def creative_pack_for_clip(
    clip: dict[str, Any], language: str = "ru"
) -> dict[str, Any]:
    """Create deterministic, varied packaging options without invented facts."""
    language = language if language in TEXT_BANKS else "ru"
    seed = _seed_for_clip(clip)
    factors = (clip.get("social") or {}).get("factors") or {}
    framing_plan = (clip.get("social") or {}).get("framing_plan") or {}
    recommended_id = (
        "intrigue" if framing_plan.get("text_recommended") else "none"
    )
    current_hook = float(factors.get("hook") or factors.get("first_second") or 65.0)
    variants: list[dict[str, Any]] = [
        {
            "id": "none",
            "label": "Без текста",
            "text": "",
            "reason": "чистая музыкальная версия для сравнения",
            "text_score": 0,
            "estimated_hook_lift": 0,
        }
    ]
    for offset, category in enumerate(TEXT_BANKS[language]):
        label, reason, strength = CATEGORY_META[category]
        text = _tailored_text(category, clip, seed + offset * 7, language)
        word_count = len(text.split())
        readability = max(0.0, 1.0 - max(0, word_count - 7) * 0.055)
        relevance = 1.0 if category in {"musical", "intrigue"} else 0.88
        # A pre-publication estimate should leave honest headroom: even an
        # excellent phrase is not a guaranteed 100% hook without retention data.
        text_score = round(
            100.0 * (
                0.38 * strength + 0.28 * readability + 0.19 * relevance + 0.06
            )
        )
        headroom = max(0.0, 84.0 - current_hook)
        lift = round(min(12.0, 3.0 + headroom * 0.07 + 4.0 * strength))
        variants.append(
            {
                "id": category,
                "label": label,
                "text": text,
                "reason": reason,
                "text_score": int(text_score),
                "estimated_hook_lift": int(lift),
                "recommended": category == recommended_id,
            }
        )
    variants.append(
        {
            "id": "custom",
            "label": "Свой текст",
            "text": "",
            "reason": "ваша формулировка с тем же безопасным оформлением",
            "text_score": 0,
            "estimated_hook_lift": 0,
        }
    )
    return {
        "variants": variants,
        "language": language,
        "selected_id": "none",
        "text": "",
        "enabled": False,
        "start_seconds": 0.15,
        "duration_seconds": 2.35,
        "position": str(clip.get("overlay_position") or "top"),
        "estimated_hook_lift": 0,
        "recommended_id": recommended_id,
        "recommendation": (
            "Статичный общий план: короткая интрига поможет дать визуальную причину досмотреть."
            if recommended_id != "none" else ""
        ),
    }


def ensure_creative_pack(clip: dict[str, Any]) -> dict[str, Any]:
    """Migrate old library records while preserving every user choice."""
    current = clip.get("creative")
    language = (
        str(current.get("language") or "ru")
        if isinstance(current, dict) else "ru"
    )
    generated = creative_pack_for_clip(clip, language)
    if not isinstance(current, dict):
        return generated
    merged = deepcopy(generated)
    for key in (
        "language", "selected_id", "text", "enabled", "start_seconds", "duration_seconds",
        "position", "estimated_hook_lift", "render_path", "render_signature", "render_audio_version",
    ):
        if key in current:
            merged[key] = current[key]
    # Refresh generated suggestions as the scoring model evolves, but retain a
    # custom user phrase and the current selection.
    if current.get("selected_id") == "custom":
        merged["text"] = normalize_overlay_text(current.get("text"))
    return merged


def selected_variant(pack: dict[str, Any]) -> dict[str, Any] | None:
    selected_id = str(pack.get("selected_id") or "none")
    return next(
        (item for item in pack.get("variants") or [] if item.get("id") == selected_id),
        None,
    )


def creative_signature(pack: dict[str, Any], audio_version: str) -> str:
    payload = "|".join(
        (
            str(pack.get("selected_id") or "none"),
            normalize_overlay_text(pack.get("text")),
            f"{float(pack.get('start_seconds') or 0.15):.3f}",
            f"{float(pack.get('duration_seconds') or 2.35):.3f}",
            str(pack.get("position") or "top"),
            str(audio_version or "original"),
        )
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
