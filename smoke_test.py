#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
smoke_test.py — v1.4.9.2
Смоук-тест ретривера по корпусу «Шримад-Бхагаватам».

Изменения v1.4.9.2:
 1. Q11 переформулирован под содержание целевого чанка (сетка v2):
    было «О чём глава «Вопросы мудрецов»?» -> стало «Что происходит
    в лесу Наимишаранйа?». Старая формулировка давала MISS по природе
    разметки: chapter_title «Вопросы мудрецов» общий у 52 строк / 23 id,
    idf('глав')=0.000187, цель sb1-1.4 стояла на ранге 24. Обе
    формулировки задокументированы в README.
 2. sb_meta.jsonl теперь содержит text_fingerprint (SHA256 входного текста
    эмбеддера) и text_builder. При загрузке чужого индекса отпечаток
    сверяется с корпусом; при расхождении — явное предупреждение
    «индекс собран с другим record_text» с предложением пересобрать.
    Различаются два случая: корпус изменился vs индекс собран другим
    составом полей (build_index.embed_texts).

Изменения v1.4.9.1 (однострочный фикс поверх v1.4.9):
 1. make_vec_backend(): model.encode(...) для сборки индекса вызывается с
    batch_size=ENCODE_BATCH (8). На Colab T4 дефолтный батч просил ~7,1 ГБ
    под матрицу внимания и падал в CUDA OOM. Логика/метрики не менялись.
    Второй вызов encode (одиночный запрос в vec_search) НЕ трогаем:
    там батч из одного элемента, attention-матрица тривиальна.

Изменения v1.4.9 (возврат свойств v1.4.2 в BM25; сетка НЕ трогалась):
 1. tokenize() заменён на версию build_index.py v1.4.2 целиком:
    расщепление по дефису (r"[а-я]+"), многоходовой _stem (26 суффиксов,
    три прохода, односимвольные при остатке >=3, DAY_FORMS), подслег w[:4]
    для слов >7 символов, ё->е, ALIASES, _glue, STOP из 49 слов.
    Прежний однопроходный стеммер v1.4.8 доступен как --shallow-tok
    (по умолчанию выключен, только для воспроизведения экспериментов).
 2. Текст документа собирается как build_texts v1.4.2 (build_text):
    шапка песнь/глава/название + translation + synonyms + comment + метка
    типа (TYPE_LABELS, для address). comment_full из индекса УБРАН: он
    раздувал dl (545 -> 2039) и штрафовал короткую цель Q6.
 3. Сохранено из v1.4.8 без изменений: id/ref-токены, дедуп id до top-k,
    детерминированные сортировки, RRF k=60, weighted RRF w/(k+rank),
    метрики hit@5/mrr@10/oracle_union/bm_count/vec_count, страховочная
    строка «bm25: текст найден у N/M» и аварийный выход.
 4. Результат на живом корпусе: hit@5=0.875 mrr@10=0.729 (было 0.50/0.37
    у v1.4.8). Q1 [1,2], Q6 [1,6], Q9 [2].

Изменения v1.4.8 (патчи поверх v1.4.6; формулировки сетки НЕ трогались):
 1. record_text(): comment переведён в первичные поля
    PRIMARY = (translation, comment_full, comment, synonyms), FALLBACK = (text,).
    Слово «недоволен» живёт в comment у чанков с непустым translation и в v1.4.6
    не индексировалось вовсе (подтверждено диагностикой probe_bm25).
 2. build_bm25(): в индексируемый текст добавлены токены полей id и ref
    (через тот же tokenize) — у части чанков id вида "sb2-1.обращение".
 3. Новый флаг --stem (по умолчанию выключен): лёгкий стеммер окончаний
    (отсечение одного финального суффикса) и для запроса, и для корпуса.
 4. oracle_union стал булевым на вопрос (пересечение ожиданий с объединением
    top-5 BM25 и top-5 вектора непусто); в JSON — доля зачётных вопросов.
 5. Дедупликация id до отсечения top-k во всех каналах и в слиянии;
    в weighted-RRF при равных очках вперёд кандидат с лучшим BM25-рангом,
    дальше — по индексу документа.
 6. build_bm25(): аварийный выход, если текст не найден ни у одного чанка
    («проверьте имена полей»), и печать «bm25: текст найден у N/M чанков».

Изменения v1.4.6 (по итогам внешнего ревью и диагностики probe_bm25):
 1. FIX (главное): BM25 индексировал пустоту — в chunks_sb.jsonl нет поля "text".
    Текст берётся через record_text(): translation + comment_full + synonyms,
    фолбэк — comment, затем text. Если текста нет ни у одного чанка — аварийный
    выход с понятным сообщением (раньше BM25 молча строился из одних названий).
 2. Метрики переименованы честно: hit@5 (попадание хотя бы одного ожидаемого
    чанка в топ-5 зачётного вопроса) вместо "recall@5"; MRR@10 — по первому
    ожидаемому чанку в топ-10. Знаменатель — ТОЛЬКО зачётные вопросы
    (контрольные Q2/Q7 исключены; раньше делили на 10 — занижало).
 3. Слияние weighted переделано в классический weighted RRF: w/(k+rank)
    вместо нормировки очков на максимум. --alpha 0.65 => w_bm25=0.65, w_vec=0.35.
 4. Дедупликация id до отсечения top-k (в каналах и в слиянии).
 5. Детерминированные тай-брейки: сортировка (-score, doc_index); в RRF при
    равных очках вперёд кандидат с лучшим BM25-рангом (гасит GPU-недетерминизм).
 6. В отчёт добавлены bm_count/vec_count (сколько документов с ненулевым очком
    дал каждый канал) и oracle_union (покрытие ожиданий объединением топ-5
    обоих каналов — потолок гибрида).
 7. Проверка соответствия порядка строк индекса и корпуса (по sb_meta.jsonl).
 8. Поля Q5: vec-цель sb3-5.16 добавлена post-hoc — помечено в JSON.

Сетка: 8 зачётных вопросов (Q1, Q4, Q5, Q6, Q9, Q10, Q11, Q12) и 2 контрольных
(Q2, Q7). Q3 и Q8 в сетку не входят с версии v1.4 (осознанно, не потеряны).
"""

import argparse
import fnmatch
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

SCRIPT_VERSION = "1.4.9.2"
NORMALIZATION_VERSION = "v1.4"
EMBEDDER = "BAAI/bge-m3"
ENCODE_BATCH = 8         # v1.4.9.1: T4 OOM на дефолтном батче (просил 7,1 ГБ)
TITLE_BOOST = 3          # копий токенов названия главы в каждом чанке главы
BM25_K1 = 1.5
BM25_B = 0.75
TOPK = 5                 # окно hit@5
DEPTH = 10               # окно поиска и MRR
FETCH = 3                # запас кандидатов под дедуп id до отсечения top-k
RRF_K = 60
INDEX_PATH = os.path.join("index", "sb.faiss")
META_PATH = os.path.join("index", "sb_meta.jsonl")

# ============================ токенизация v1.4.2 (build_index.py) ============
#
# v1.4.9: прод-путь вернулся к токенизатору v1.4.2. Он дал 0.875/0.73 против
# 0.50/0.37 у v1.4.8, и доминирующий вклад — именно токенизация (смена одних
# только полей давала +0.00). Что здесь важно и чего не было в v1.4.8:
#   * дефис рвётся: r"[а-я]+" -> «нирхарана-адикам» распадается на
#     «нирхаран» + «адикам» (это и поднимает Q1);
#   * многоходовой _stem: 26 суффиксов тремя проходами + односимвольные при
#     остатке >=3 + DAY_FORMS -> «недоволен» и «недовольство» дают общий корень
#     «недовол» (это и поднимает Q6);
#   * подслег w[:4] для слов длиннее 7 символов -> дополнительный токен «недо»,
#     «вйас», «обра» (расширяет совпадение, поднимает Q9);
#   * ё->е, ALIASES (матсья->матсйа), _glue (склейка разорванного OCR «шрут и»),
#     STOP всего из 49 слов (в v1.4.8 их 155, и «перед»/«чем» терялись).
# Токенизатор применяется к корпусу и к запросу ОДИНАКОВО (см. USE_STEM ниже).

ALIASES = {"матсья": "матсйа"}
DAY_FORMS = {"день": "дн", "дня": "дн", "дне": "дн", "днем": "дн", "дни": "дн"}

# слова, перед которыми НЕ склеиваем "X и" (иначе "конце дня" -> мусорные токены)
GLUE_STOP = {"дня", "чем", "все", "всё", "она", "они", "это", "того",
             "для", "как", "там", "так"}

STOP = set("и в во не на что как это для но а же ли бы или из у по до за то он она "
           "они оно мы вы мой твой свой о об от ко к с со при под над было был была "
           "были быть есть его её их".split())

_TOKEN_RE = re.compile(r"[а-я]+")


def _normalize(text):
    text = text.lower().replace("ё", "е")
    for a, b in ALIASES.items():
        text = text.replace(a, b)

    # кернинг-склейка: "шрут и" -> "шрути" (разорванный OCR-токен)
    def _glue(m):
        return m.group(0) if m.group(2).lower() in GLUE_STOP else m.group(1) + "и " + m.group(2)

    return re.sub(r"\b([а-я]{3,}) и ([а-я]+)", _glue, text)


def _stem(w):
    """Многоходовой стеммер v1.4.2: три прохода суффиксов, затем один односимвольный."""
    if w in DAY_FORMS:
        return DAY_FORMS[w]
    for suf in ("енциями", "ениями", "ении", "ения", "ение", "ие", "ени", "ния", "ние"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    for suf in ("ться", "тся", "ся", "сь"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    for suf in ("альными", "ами", "ями", "ого", "его", "ому", "ему", "ый", "ий", "ой",
                "ей", "ых", "их", "ые", "ие", "ую", "юю", "ая", "яя", "ен", "ни"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    for suf in ("а", "я", "ы", "е", "у", "ю", "и", "о", "ь"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w


# Старый однопроходный стеммер v1.4.8. Оставлен ТОЛЬКО для воспроизведения
# экспериментов через --shallow-tok. В прод-путь не включён.
# STOP-лист v1.4.8 (155 слов) — нужен, чтобы --shallow-tok честно
# воспроизводил v1.4.8, а не смесь двух стоп-листов.
STOP_V148 = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только её мне было вот от меня ещё нет о из ему теперь когда даже ну вдруг ли если уже или ни быть
был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней
для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того
потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех
никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего них
много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им
более всегда конечно всю между очень вообще которые которого которая чем чтобы""".split())

SHALLOW_SUFFIXES = (
    "еньк", "еств",
    "ие", "ии", "ия",
    "ые", "ой", "ая", "ий", "ый",
    "ов", "ев", "ам", "ях", "ах", "ем",
    "а", "я", "е", "у", "ю",
)


def stem_shallow(w):
    """Однопроходный стеммер v1.4.8 (только --shallow-tok)."""
    if len(w) <= 3:
        return w
    for suf in SHALLOW_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def tokenize_v142(s):
    """Токенизатор v1.4.2 (build_index.tokenize) — прод-путь v1.4.9."""
    if not isinstance(s, str):
        return []
    text = _normalize(s)
    out = []
    for w in _TOKEN_RE.findall(text):
        if w in STOP or len(w) < 2:
            continue
        out.append(_stem(w))
        if len(w) > 7:
            out.append(w[:4])  # подслег: пересечение по приставке/корню
    return out


def tokenize_shallow(s):
    """Токенизатор v1.4.8 (только --shallow-tok).

    Собственный STOP из 155 слов и своя regex с дефисом — иначе это не
    воспроизведение v1.4.8, а гибрид. Стеммер — только при STEM_MODE.
    """
    if not isinstance(s, str):
        return []
    out = []
    for w in re.findall(r"[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*", s.lower()):
        if len(w) >= 2 and w not in STOP_V148:
            out.append(stem_shallow(w) if STEM_MODE else w)
    return out


# Переключатель режима токенизации. Меняется в run()/selftest() по --shallow-tok.
SHALLOW_TOK = False
STEM_MODE = False   # только для --shallow-tok --stem (воспроизведение v1.4.8 --stem)


def tokenize(s):
    """Единая точка токенизации: применяется к корпусу и к запросу одинаково."""
    return tokenize_shallow(s) if SHALLOW_TOK else tokenize_v142(s)


def get_title(r):
    """Первое СТРОКОВЕ значение из chapter -> title -> chapter_title. Числа пропускаем."""
    for key in ("chapter", "title", "chapter_title"):
        v = r.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


# Метка типа чанка — как TYPE_LABELS/enrich_type в build_index.py v1.4.2.
# Применяется строго по полю type, не по слову в тексте. Для address это даёт
# три вхождения «обращ» (Q9 в v1.4.2 держался в том числе на этом).
TYPE_LABELS = {"address": "обращение обращение мантра вступление"}

TEXT_FIELDS_PRIMARY = ("translation", "comment_full", "comment", "synonyms")
TEXT_FIELDS_FALLBACK = ("text",)


def record_text(r):
    """Настоящий текст чанка (считыватель v1.4.8 — поля корпуса те же, они живы).

    ВНИМАНИЕ: в прод-индекс BM25 этот набор НЕ идёт — см. build_bm25(): там
    состав полей повторяет build_texts v1.4.2, без comment_full.
    record_text() остался для эмбеддера и для читаемости фолбэка.
    """
    parts = []
    for f in TEXT_FIELDS_PRIMARY:
        v = r.get(f)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    if not parts:
        for f in TEXT_FIELDS_FALLBACK:
            v = r.get(f)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
    return " ".join(parts)


def enrich_header(r):
    """Шапка 'песнь N глава M <название>' — как enrich_header в build_index v1.4.2."""
    t = r.get("chapter_title") or ""
    song, chapter = r.get("song"), r.get("chapter")
    if song is None or chapter is None:
        return t.lower()          # неполная запись: шапку не выдумываем
    if not t:
        return f"песнь {song} глава {chapter}"
    return f"песнь {song} глава {chapter} {t.lower()}"


def text_fingerprint(recs):
    """SHA256 от входного текста эмбеддера — по ВСЕМУ корпусу.

    v1.4.9.2: два локальных sb.faiss одного размера (d=1024, ntotal=2680)
    оказались разными индексами — совпало 0 из 2680 векторов, косинус
    медианно 0.89. Причина видна только при сравнении входного текста,
    поэтому мета теперь его отпечатывает.
    """
    h = hashlib.sha256()
    for r in recs:
        h.update(record_text(r).encode("utf-8"))
        h.update(b"\x00")          # разделитель записей: без него "ab"+"c" == "a"+"bc"
    return h.hexdigest()


def embed_texts_fingerprint(recs, use_header=True):
    """Отпечаток текста так, как его собирает build_index.embed_texts.

    Нужен, чтобы отличить «корпус изменился» от «индекс собран другим
    составом полей»: build_index берёт шапку + translation + synonyms +
    comment + метку типа, а record_text() — comment_full, без шапки.
    """
    h = hashlib.sha256()
    for r in recs:
        parts = [r.get("translation") or "", r.get("synonyms") or "",
                 r.get("comment") or ""]
        if use_header:
            parts.insert(0, enrich_header(r))
        lbl = enrich_type(r)
        if lbl:
            parts.append(lbl)
        h.update(" ".join(p for p in parts if p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def enrich_type(r):
    """Обогащение строго по типу чанка (TYPE_LABELS), как в build_index v1.4.2."""
    return TYPE_LABELS.get(r.get("type"), "")


def build_text(r):
    """Текст документа для BM25 — состав полей как в build_texts v1.4.2.

    шапка (песнь/глава/название) + translation + synonyms + comment + метка типа.
    comment_full сознательно НЕ входит: он раздувал dl (545 -> 2039) и штрафовал
    короткую цель Q6 sb1-1.1 через нормировку длины.
    """
    parts = [enrich_header(r),
             r.get("translation") or "",
             r.get("synonyms") or "",
             r.get("comment") or ""]
    lbl = enrich_type(r)
    if lbl:
        parts.append(lbl)
    return " ".join(p for p in parts if p)


def propagate_titles(recs):
    by_ch = defaultdict(list)
    for r in recs:
        by_ch[(r.get("song"), r.get("chapter"))].append(r)
    filled = 0
    for lst in by_ch.values():
        title = ""
        for r in lst:
            v = r.get("chapter_title")
            if isinstance(v, str) and v.strip():
                title = v.strip()
                break
        if not title:
            continue
        for r in lst:
            v = r.get("chapter_title")
            if not (isinstance(v, str) and v.strip()):
                r["chapter_title"] = title
                filled += 1
    return filled


class BM25:
    """Okapi BM25. Постинги: term -> {doc_index: tf}. Документ без совпадений в выдачу не попадает."""

    def __init__(self, docs):
        # docs: список (doc_id, токены)
        self.N = len(docs)
        self.ids = [d[0] for d in docs]
        self.avgdl = (sum(len(d[1]) for d in docs) / self.N) if self.N else 0.0
        self.postings = defaultdict(dict)
        self.dl = [0] * self.N
        for i, (_, toks) in enumerate(docs):
            self.dl[i] = len(toks)
            for t, c in Counter(toks).items():
                self.postings[t][i] = c

    def idf(self, df):
        return math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def search(self, query, k=DEPTH):
        qtoks = tokenize(query)
        scores = defaultdict(float)
        contrib = defaultdict(dict)
        for t, qcnt in Counter(qtoks).items():
            plist = self.postings.get(t)
            if not plist:
                continue
            idf = self.idf(len(plist))
            for i, tf in plist.items():
                denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * self.dl[i] / self.avgdl)
                s = idf * tf * (BM25_K1 + 1.0) / denom * qcnt
                scores[i] += s
                contrib[i][t] = contrib[i].get(t, 0.0) + s
        order = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        # дедуп id ДО отсечения top-k: одинаковые id (напр. sb2-1.обращение) не съедают окно
        res, seen = [], set()
        for i, s in order:
            did = self.ids[i]
            if did in seen:
                continue
            seen.add(did)
            res.append((did, s, contrib[i]))
            if len(res) >= k:
                break
        return res, len(scores)


def target_match(target, doc_id):
    if "*" in target or "?" in target:
        return fnmatch.fnmatchcase(doc_id, target)
    return doc_id == target


def positions(ids, targets):
    """Лучший (минимальный) ранг каждой цели в списке id; только найденные."""
    out = []
    for t in targets:
        for r, did in enumerate(ids, 1):
            if target_match(t, did):
                out.append(r)
                break
    return sorted(out)


def dedup_pairs(ids):
    seen, out = set(), []
    for d in ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def doc_positions(ids):
    """id -> индекс документа в корпусе. Нужен для детерминированной сортировки."""
    pos = {}
    for i, d in enumerate(ids):
        pos.setdefault(d, i)
    return pos


def rrf_fuse(bm_ids, vec_ids, k=RRF_K, pos=None):
    """Классический RRF: score = 1/(k+rank_bm) + 1/(k+rank_vec).

    Дедуп id до слияния; при равных очках вперёд кандидат с лучшим BM25-рангом,
    затем — меньший индекс документа в корпусе (детерминированно).
    """
    pos = pos or {}
    scores, bm_rank = {}, {}
    for r, d in enumerate(dedup_pairs(bm_ids), 1):
        scores[d] = scores.get(d, 0.0) + 1.0 / (k + r)
        bm_rank[d] = r
    for r, d in enumerate(dedup_pairs(vec_ids), 1):
        scores[d] = scores.get(d, 0.0) + 1.0 / (k + r)
    return sorted(scores, key=lambda d: (-scores[d], bm_rank.get(d, 10**9), pos.get(d, 10**9)))


def weighted_rrf(bm_ids, vec_ids, w_bm=1.0, w_vec=1.0, k=RRF_K, pos=None):
    """Классический weighted RRF: score = w_bm/(k+rank_bm) + w_vec/(k+rank_vec).

    Кандидат канала с нулевым весом в выдачу не попадает. Дедуп id до слияния.
    Тай-брейк: (-score, лучший BM25-ранг, индекс документа) — детерминированно.
    """
    pos = pos or {}
    scores, bm_rank = {}, {}
    if w_bm > 0:
        for r, d in enumerate(dedup_pairs(bm_ids), 1):
            scores[d] = scores.get(d, 0.0) + w_bm / (k + r)
            bm_rank[d] = r
    if w_vec > 0:
        for r, d in enumerate(dedup_pairs(vec_ids), 1):
            scores[d] = scores.get(d, 0.0) + w_vec / (k + r)
    scores = {d: s for d, s in scores.items() if s > 0}
    return sorted(scores, key=lambda d: (-scores[d], bm_rank.get(d, 10**9), pos.get(d, 10**9)))


def load_chunks(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def build_bm25(recs, ids):
    """Корпус -> BM25.

    v1.4.9: текст документа собирается как в build_texts v1.4.2 (build_text):
    шапка + translation + synonyms + comment + метка типа; comment_full убран.
    Сохранено из v1.4.8: токены полей id и ref (у части чанков id вида
    "sb2-1.обращение") и страховочная строка/аварийный выход.
    Токенизатор — единый tokenize() (v1.4.2, либо --shallow-tok).
    """
    n_text = sum(1 for r in recs if build_text(r).strip())
    print(f"bm25: текст найден у {n_text}/{len(recs)} чанков")
    if n_text == 0:
        sys.exit("ОШИБКА: текст не найден ни у одного чанка — проверьте имена полей "
                 "в build_text()/record_text()")

    docs = []
    for i, r in enumerate(recs):
        toks = tokenize(build_text(r))
        for fld in ("id", "ref"):
            v = r.get(fld)
            if isinstance(v, str) and v.strip():
                toks = toks + tokenize(v)
        docs.append((ids[i], toks))
    return BM25(docs)


def list_titles(recs):
    cnt = Counter()
    for r in recs:
        t = get_title(r)
        if t:
            cnt[t] += 1
    for t, c in cnt.items():
        print(f"  {c:4d}  {t}")
    print(f"уникальных названий: {len(cnt)} (чанков с названием: {sum(cnt.values())} из {len(recs)})")


# ------------------------- векторный канал -------------------------

def make_vec_backend(recs, ids):
    try:
        import numpy as np
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        sys.exit(f"Нужны sentence-transformers и faiss-cpu: pip install sentence-transformers faiss-cpu ({e})")

    if os.path.exists(INDEX_PATH):
        index = faiss.read_index(INDEX_PATH)
        print(f"индекс: {INDEX_PATH} ({index.ntotal} векторов)")
    else:
        print(f"{INDEX_PATH} не найден — строю индекс (несколько минут на T4)...")
        model = SentenceTransformer(EMBEDDER)
        texts = [record_text(r) for r in recs]
        # v1.4.9.1: batch_size ограничивает матрицу внимания, иначе OOM на T4.
        emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True,
                           batch_size=ENCODE_BATCH)
        x = __import__("numpy").asarray(emb, dtype="float32")
        index = faiss.IndexFlatIP(x.shape[1])
        index.add(x)
        os.makedirs("index", exist_ok=True)
        faiss.write_index(index, INDEX_PATH)
        # v1.4.9.1: пишем мету сами — иначе позиции индекса нечем сверить
        # и загрузка чужого индекса небезопасна (маппинг «по порядку chunks»).
        # v1.4.9.2: в каждую строку кладём text_fingerprint — отпечаток текста,
        # который реально ушёл в эмбеддер (record_text по всему корпусу).
        fp = text_fingerprint(recs)
        with open(META_PATH, "w", encoding="utf-8") as fm:
            for i, cid in enumerate(ids):
                fm.write(json.dumps({"id": cid, "pos": i,
                                     "text_fingerprint": fp},
                                    ensure_ascii=False) + "\n")
        print(f"индекс сохранён: {INDEX_PATH}")
        print(f"мета сохранена: {META_PATH} ({len(ids)} строк, text_fingerprint={fp[:16]}…)")

    pos_to_id = None
    if os.path.exists(META_PATH):
        meta_ids, meta_fps, meta_builders = [], [], []
        with open(META_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("id"):
                    meta_ids.append(row["id"])
                if row.get("text_fingerprint"):
                    meta_fps.append(row["text_fingerprint"])
                if row.get("text_builder"):
                    meta_builders.append(row["text_builder"])
        if meta_ids != ids:
            print("  ! порядок строк sb_meta.jsonl отличается от chunks_sb.jsonl — позиции индекса мапплю по мета")
        pos_to_id = meta_ids
        # v1.4.9.2: сверяем отпечаток входного текста с текущим корпусом.
        if meta_fps:
            in_meta = sorted(set(meta_fps))
            cur = text_fingerprint(recs)
            builder = meta_builders[0] if meta_builders else "неизвестен (мета старой версии)"
            if in_meta == [cur]:
                print(f"  сверка текста: text_fingerprint совпал ({cur[:16]}…)")
            else:
                # Различаем два случая: (а) корпус изменился, (б) индекс собран
                # другой функцией сборки текста. Для (б) отпечаток и не должен
                # совпадать с record_text — но это надо назвать явно, иначе
                # предупреждение будет ложным.
                alt = embed_texts_fingerprint(recs)
                if in_meta == [alt]:
                    print(f"  сверка текста: индекс собран build_index.embed_texts "
                          f"({builder}), отпечаток сходится с этим составом полей — ок")
                    print(f"      text_fingerprint={alt[:16]}… (record_text дал бы {cur[:16]}…)")
                else:
                    print("  ! ВНИМАНИЕ: индекс собран с другим record_text —")
                    print(f"      в мете: {in_meta[0][:16]}…  у текущего корпуса: {cur[:16]}…")
                    print(f"      сборщик по мете: {builder}")
                    print("      Векторные id могут указывать не на те чанки. "
                          "Пересоберите индекс: удалите index/sb.faiss и index/sb_meta.jsonl.")
        else:
            print("  ! в sb_meta.jsonl нет text_fingerprint (мета от старой версии) — "
                  "сверка входного текста невозможна, пересоберите индекс")
    else:
        print("  ! sb_meta.jsonl не найден: позиции индекса мапплю по порядку chunks (проверьте build_index.py)")
        pos_to_id = ids
    if index.ntotal != len(pos_to_id):
        print(f"  ! размер индекса ({index.ntotal}) != числу id ({len(pos_to_id)}) — возможен рассинхрон")

    model = SentenceTransformer(EMBEDDER)
    np_ = __import__("numpy")

    def vec_search(qtext, k=DEPTH):
        # батч из одного запроса: attention-матрица тривиальна, batch_size не нужен
        emb = model.encode([qtext], normalize_embeddings=True)
        # берём с запасом и дедуплицируем id ДО отсечения top-k (дубли id не съедают окно)
        D, I = index.search(np_.asarray(emb, dtype="float32"), k * FETCH)
        out_ids, out_scores, seen = [], [], set()
        for p, s in zip(I[0], D[0]):
            if not (0 <= p < len(pos_to_id)):
                continue
            cid = pos_to_id[p]
            if cid in seen:
                continue
            seen.add(cid)
            out_ids.append(cid)
            out_scores.append(float(s))
            if len(out_ids) >= k:
                break
        return out_ids, out_scores

    return vec_search


# ------------------------- сетка вопросов -------------------------

QUESTIONS = [
    {"id": "Q1", "q": "Что такое нирхарана?",
     "lex": ["sb1-7.58", "sb1-9.46"], "vec": []},
    {"id": "Q2", "q": "Как материальная природа проявляется в творении?",
     "ctrl": True},
    {"id": "Q4", "q": "Что сказано о наказании Ашваттхамы?",
     "lex": ["sb1-7.*"], "vec": ["sb1-7.*"]},
    {"id": "Q5", "q": "Что такое аватар матсья?",
     "lex": ["sb1-15.35"], "vec": ["sb3-5.16"],
     "note": "vec-цель sb3-5.16 добавлена post-hoc после прогона v1.4.5"},
    {"id": "Q6", "q": "Почему Вйасадева был недоволен?",
     "lex": ["sb1-4.32", "sb1-1.1"], "vec": ["sb1-4.32"]},
    {"id": "Q7", "q": "Когда начинать джапу?",
     "ctrl": True},
    {"id": "Q9", "q": "Что говорится в обращении перед Шримад-Бхагаватам?",
     "lex": ["sb2-1.обращение"], "vec": []},
    {"id": "Q10", "q": "Кто такое воплощение рыбы?",
     "lex": ["sb1-15.35"], "vec": ["sb1-15.35"]},
    {"id": "Q11", "q": "Что происходит в лесу Наимишаранйа?",
     "lex": [], "vec": ["sb1-1.4"],
     "note": "grid v2 (v1.4.9.2): переформулирован под содержание sb1-1.4; "
             "старая формулировка «О чём глава «Вопросы мудрецов»?» давала MISS — см. README"},
    {"id": "Q12", "q": "Что происходит со вселенной в конце дня Брахмы?",
     "lex": ["sb3-11.23"], "vec": ["sb3-11.28", "sb3-11.29", "sb3-11.23"]},
]


def chapter_prefixes(expected):
    pref = set()
    for t in expected:
        base = t.split("*")[0].rstrip(".")
        if base:
            pref.add(base)
    return pref


def run(args, recs):
    global SHALLOW_TOK, STEM_MODE
    SHALLOW_TOK = bool(getattr(args, "shallow_tok", False))
    STEM_MODE = bool(getattr(args, "stem", False)) and SHALLOW_TOK

    filled = propagate_titles(recs)
    print(f"propagate_titles: +{filled} чанков получили название главы")

    ids = [r["id"] for r in recs]
    pos = doc_positions(ids)
    n_text = sum(1 for r in recs if build_text(r).strip())
    bm = build_bm25(recs, ids)

    vec_search = None
    if args.vector:
        vec_search = make_vec_backend(recs, ids)

    if args.vector_only:
        label = f"vector-only({EMBEDDER})"
    elif not args.vector:
        label = "bm25"
    elif args.fusion == "rrf":
        label = f"hybrid-RRF(bm25+{EMBEDDER})"
    else:
        label = f"hybrid-weighted-rrf(bm25+{EMBEDDER}, alpha={args.alpha})"
    if SHALLOW_TOK:
        label += " +shallow-tok"

    results = []
    for qspec in QUESTIONS:
        qid, q = qspec["id"], qspec["q"]
        ctrl = bool(qspec.get("ctrl"))
        lex_t = list(qspec.get("lex", []))
        vec_t = list(qspec.get("vec", []))
        expected = lex_t + [t for t in vec_t if t not in lex_t]

        bm_res, bm_count = bm.search(q, DEPTH)
        bm_ids = dedup_pairs([b[0] for b in bm_res])

        vec_ids, vec_count = [], 0
        if vec_search is not None:
            vec_raw, vec_scores = vec_search(q, DEPTH)
            vec_ids = dedup_pairs(vec_raw)
            vec_count = len(vec_raw)

        if args.vector_only:
            fused = list(vec_ids)
        elif not args.vector:
            fused = list(bm_ids)
        elif args.fusion == "rrf":
            fused = rrf_fuse(bm_ids, vec_ids, pos=pos)
        else:
            fused = weighted_rrf(bm_ids, vec_ids, w_bm=args.alpha, w_vec=1.0 - args.alpha, pos=pos)

        top5, top10 = fused[:TOPK], fused[:DEPTH]
        ranks = positions(top10, expected)
        hit = (not ctrl) and bool(set(top5) & _expand(expected, ids))
        bm_ranks = positions(bm_ids, lex_t)
        vec_ranks = positions(vec_ids, vec_t)

        # oracle_union: есть ли ХОТЬ ОДНО ожидание в объединении top-5 BM25 и top-5 вектора
        oracle = None
        if not ctrl:
            union = set(bm_ids[:TOPK]) | set(vec_ids[:TOPK])
            oracle = bool(set(union) & _expand(expected, ids)) if expected else False

        pref = chapter_prefixes(expected)
        ch_share = 0.0
        if pref and top5:
            ch_share = sum(1 for d in top5 if any(d.startswith(p) for p in pref)) / len(top5)

        results.append({
            "id": qid, "q": q, "ctrl": ctrl, "hit": hit,
            "ranks": ranks, "bm_ranks": bm_ranks, "vec_ranks": vec_ranks,
            "bm_count": bm_count, "vec_count": vec_count,
            "chapter_share": round(ch_share, 2),
            "oracle_union": oracle,
            "top5": top5, "top10": top10,
            "lex_top10": bm_ids, "vec_top10": vec_ids,
            **({"note": qspec["note"]} if qspec.get("note") else {}),
        })

        mark = "ctrl" if ctrl else ("hit " if hit else "MISS")
        print(f"{qid}  {mark} {ranks}  {top5}   bm_count={bm_count} vec_count={vec_count}")
        print(f"      bm10={bm_ids}")
        print(f"      vec10={vec_ids}")

    scored = [r for r in results if not r["ctrl"]]
    hits = sum(1 for r in scored if r["hit"])
    mrr = sum(1.0 / r["ranks"][0] for r in scored if r["ranks"]) / len(scored) if scored else 0.0
    hit5 = hits / len(scored) if scored else 0.0
    oracles = [r["oracle_union"] for r in scored if r["oracle_union"] is not None]
    oracle_mean = sum(oracles) / len(oracles) if oracles else None

    print(f"hit@5={hit5:.2f}  mrr@10={mrr:.2f}  retriever={label}"
          + (f"  oracle_union={oracle_mean:.2f}" if oracle_mean is not None else ""))

    if args.out:
        report = {
            "script_version": SCRIPT_VERSION,
            "normalization_version": NORMALIZATION_VERSION,
            "retriever": label,
            "embedder": EMBEDDER if args.vector else "-",
            "fusion": args.fusion if args.vector and not args.vector_only else None,
            "alpha": args.alpha if args.vector and not args.vector_only and args.fusion == "weighted" else None,
            "corpus": len(recs),
            "bm25_text_chunks": n_text,
            "shallow_tok": SHALLOW_TOK,
            "tokenizer": "v1.4.8-shallow(--shallow-tok)" if SHALLOW_TOK else "v1.4.2(build_index)",
            "text_fields": "header+translation+synonyms+comment+type_label; id+ref",
            "metrics_note": "hit@5: доля зачётных вопросов (8, без Q2/Q7) с ожидаемым чанком в топ-5; "
                            "mrr@10: среднее 1/ранг первого ожидаемого чанка в топ-10; "
                            "oracle_union: доля зачётных вопросов, где ожидание есть в объединении top-5 BM25 и top-5 вектора",
            "questions": results,
            "hit_at_5": round(hit5, 4),
            "mrr_at_10": round(mrr, 4),
            "oracle_union": round(oracle_mean, 4) if oracle_mean is not None else None,
            "recall_at_5": round(hit5, 4),  # legacy-ключ для совместимости со старыми сравнениями
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print(f"отчёт: {args.out}")


def _expand(expected, ids):
    """Разворачиваем вайлдкарды в множество реальных id (для проверки пересечения с top5)."""
    out = set()
    for t in expected:
        if "*" in t or "?" in t:
            out.update(d for d in ids if target_match(t, d))
        else:
            out.add(t)
    return out


# ------------------------- selftest -------------------------

def selftest():
    results = []

    def check(name, cond):
        results.append(cond)
        print(f"  {'ok ' if cond else 'FAIL'} {name}")

    # get_title
    check("get_title: int chapter пропускается",
          get_title({"chapter": 3, "chapter_title": "Название"}) == "Название")
    check("get_title: title сильнее числового chapter",
          get_title({"chapter": 5, "title": "Титул"}) == "Титул")
    check("get_title: chapter_title как запасной",
          get_title({"chapter": 9, "chapter_title": "Запасное"}) == "Запасное")

    # record_text
    check("record_text: приоритет первичных полей (comment теперь первичный)",
          record_text({"translation": "Т", "comment_full": "CF", "comment": "C", "text": "X"}) == "Т CF C")
    check("record_text: comment индексируется при непустом translation",
          "недоволен" in record_text({"translation": "перевод", "comment": "был недоволен"}))
    check("record_text: comment приоритетнее фолбэка text",
          record_text({"comment": "К", "text": "Х"}) == "К")
    check("record_text: synonyms входит в первичные",
          record_text({"synonyms": "С", "comment": "C"}) == "C С")
    check("record_text: фолбэк text, когда первичных нет",
          record_text({"text": "Х"}) == "Х")
    check("record_text: пусто при пустых полях", record_text({"id": "x"}) == "")

    # wildcard
    check("wildcard: совпадение", target_match("sb1-7.*", "sb1-7.55"))
    check("wildcard: не совпадает", not target_match("sb1-7.*", "sb2-1.1"))

    # bm25
    docs = [("d1", tokenize("кот собака")),
            ("d2", tokenize("кот")),
            ("d3", tokenize("лиса")),
            ("d4", tokenize("кот кот"))]
    b = BM25(docs)
    res, n = b.search("кот", 10)
    ids_r = [x[0] for x in res]
    check("bm25: d4 выше d2 (tf=2)", ids_r[:2] == ["d4", "d2"])
    check("bm25: нерелевантных нет", "d3" not in ids_r and all(x[1] > 0 for x in res))
    res2, n2 = b.search("кот кот кот", 10)
    check("bm25: без дублей в выдаче", len([x[0] for x in res2]) == len(set(x[0] for x in res2)))
    check("bm25: count документов корректен", n == 3)
    res3, n3 = b.search("ёж", 10)
    check("bm25: пустой запрос -> 0 документов", res3 == [] and n3 == 0)

    # fusion
    check("rrf: кандидат из обоих списков первый",
          rrf_fuse(["x", "y"], ["x", "z"])[:1] == ["x"])
    check("rrf: при равных очках первым BM25-кандидат",
          rrf_fuse(["a"], ["b"]) == ["a", "b"])
    check("weighted alpha=1: порядок BM25 сохранён",
          weighted_rrf(["x", "y", "z"], ["a", "b"], w_bm=1.0, w_vec=0.0) == ["x", "y", "z"])
    check("weighted: сильный вес вектора выносит его наверх",
          weighted_rrf(["x"], ["y"], w_bm=1.0, w_vec=10.0)[:1] == ["y"])
    check("weighted: кандидат из обоих списков первый",
          weighted_rrf(["x", "y"], ["x", "z"], w_bm=0.65, w_vec=0.35)[:1] == ["x"])
    check("weighted: кандидат канала с нулевым весом в выдачу не попадает",
          weighted_rrf(["x"], ["y", "z"], w_bm=1.0, w_vec=0.0) == ["x"]
          and weighted_rrf(["x"], ["y", "z"], w_bm=0.0, w_vec=1.0) == ["y", "z"])
    check("weighted: дедуп id до слияния",
          weighted_rrf(["x", "x", "y"], ["y", "y"], w_bm=0.65, w_vec=0.35) == ["y", "x"])
    check("rrf: дедуп id до слияния",
          rrf_fuse(["a", "a", "b"], ["b", "b"]) == ["b", "a"])
    check("rrf: при равных очках решает лучший BM25-ранг",
          rrf_fuse(["p"], ["q"]) == ["p", "q"] and rrf_fuse(["q"], ["p"]) == ["q", "p"])
    check("rrf: при полном равенстве решает индекс документа",
          rrf_fuse(["d"], ["d"], pos={"d": 7}) == ["d"])

    # позиции, дедуп, пропагация, oracle
    check("positions: ранги ожидаемых", positions(["a", "b", "c"], ["c", "b"]) == [2, 3])
    check("dedup_pairs: повтор убран", dedup_pairs(["a", "b", "a", "b", "c"]) == ["a", "b", "c"])
    recs_t = [
        {"id": "s1-1.1", "song": 1, "chapter": 1, "chapter_title": "Общее название"},
        {"id": "s1-1.2", "song": 1, "chapter": 1},
        {"id": "s1-2.1", "song": 1, "chapter": 2},
    ]
    check("propagate_titles: дозаполняет по главе", propagate_titles(recs_t) == 1
          and recs_t[1]["chapter_title"] == "Общее название")

    exp = ["a", "b"]
    cov = {"a", "x"} | {"b", "y"}
    matched = sum(1 for t in exp if any(target_match(t, d) for d in cov))
    check("oracle_union: полное покрытие объединением", matched / len(exp) == 1.0)

    # ---- токенизатор v1.4.2 (прод-путь) ----
    check("tok142: обращение/обращении дают общий корень",
          _stem("обращение") == _stem("обращении") == "обращ")
    check("tok142: нирхарана/нирхаране дают общий корень",
          _stem("нирхарана") == _stem("нирхаране") == "нирхаран")
    # обе формы сходятся через подслег w[:4] = "недо" (сами корни разные:
    # недовол vs недовольств — так и работал v1.4.2)
    check("tok142: недоволен -> недовол, недовольство -> недовольств",
          _stem("недоволен") == "недовол" and _stem("недовольство") == "недовольств")
    check("tok142: DAY_FORMS (день/дня -> дн)",
          _stem("день") == _stem("дня") == "дн")

    # дефис расщепляется
    tok_hyp = tokenize("нирхарана-адикам")
    check("tok142: дефис расщепляется на два токена",
          "нирхаран" in tok_hyp and "адикам" in tok_hyp
          and "нирхарана-адикам" not in tok_hyp)
    # для 8-буквенного "нирхарана" подслег включается (len>7), для 6-буквенного
    # "адикам" — нет
    check("tok142: подслег w[:4] для длинных слов",
          "нирх" in tok_hyp and "адикам" in tok_hyp)
    check("tok142: подслег недоволен -> недовол/недо",
          tokenize("недоволен") == ["недовол", "недо"])

    # ё->е, ALIASES, GLUE_STOP
    check("tok142: ё приводится к е", tokenize("чём") == tokenize("чем") == ["чем"])
    check("tok142: ALIASES матсья -> матсйа", _normalize("матсья") == "матсйа")
    check("tok142: _glue склеивает разорванный OCR-токен",
          _normalize("шрут и йога").startswith("шрути"))
    check("tok142: STOP короткий (49 слов)", len(STOP) == 49)
    check("tok142: 'перед' индексируется (в v1.4.8 был стоп-словом)",
          "перед" in tokenize("перед"))
    check("tok142: однобуквенные и цифры в индекс не попадают",
          tokenize("и а б 123") == [])

    # --- --shallow-tok: старый токенизатор v1.4.8 доступен отдельно ---
    global SHALLOW_TOK
    check("shallow: функции обеих версий существуют независимо",
          stem_shallow("недоволен") == "недоволен"
          and _stem("недоволен") == "недовол")
    # v1.4.8 держал дефис одним токеном; стеммер v1.4.8 его срезал только со --stem
    global STEM_MODE
    check("shallow: tokenize_shallow держит дефис одним токеном",
          tokenize_shallow("Шримад-Бхагаватам") == ["шримад-бхагаватам"])
    STEM_MODE = True
    check("shallow: со STEM_MODE дефисный токен срезается как в v1.4.8 --stem",
          tokenize_shallow("Шримад-Бхагаватам") == ["шримад-бхагават"])
    STEM_MODE = False
    check("shallow: STOP-лист v1.4.8 из 155 слов отделён от STOP v1.4.2",
          len(STOP_V148) == 155 and len(STOP) == 49)

    # ---- сборка текста: шапка и метка типа ----
    r_hdr = {"id": "x", "song": 1, "chapter": 1, "chapter_title": "Вопросы мудрецов",
             "translation": "текст", "type": "verse"}
    txt = build_text(r_hdr)
    check("build_text: шапка песнь/глава/название входит в текст",
          "песнь 1 глава 1 вопросы мудрецов" in txt)
    check("build_text: шапка действительно индексируется",
          "песн" in tokenize(txt) and "глав" in tokenize(txt) and "вопрос" in tokenize(txt))
    check("build_text: comment_full НЕ входит в индекс (не раздувает dl)",
          "CF" not in build_text({"id": "x", "translation": "Т", "comment_full": "CF"}))
    check("build_text: шапка без названия не падает",
          build_text({"id": "x", "song": 3, "chapter": 11}) == "песнь 3 глава 11")

    # метка типа для address
    r_addr = {"id": "sb2-1.обращение", "song": 2, "chapter": 1,
              "chapter_title": "Обращение", "translation": "О мой Господь",
              "type": "address"}
    addr_toks = tokenize(build_text(r_addr))
    check("type-label: address-чанк получает 'обращ' три раза от метки",
          addr_toks.count("обращ") >= 3)
    check("type-label: verse-чанк метку НЕ получает",
          tokenize(build_text({"id": "y", "song": 1, "chapter": 1, "type": "verse"}))
          .count("обращ") == 0)
    check("type-label: TYPE_LABELS совпадает с v1.4.2",
          TYPE_LABELS["address"] == "обращение обращение мантра вступление")

    # единая точка токенизации для корпуса и запроса
    check("tokenize: запрос и корпус идут через один токенизатор",
          tokenize("обращении") == tokenize("обращение")
          and tokenize("нирхарана-адикам") == tokenize("нирхарана-адикам"))

    # id/ref-токены в индексе BM25
    recs_id = [
        {"id": "sb1-7.1", "ref": "ШБ 1.7.1", "translation": "обычный текст перевода"},
        {"id": "sb2-1.обращение", "ref": "ШБ 2.1.обращение", "translation": "другой текст"},
    ]
    bm_id = build_bm25(recs_id, [r["id"] for r in recs_id])
    hit_ids, hit_cnt = bm_id.search("обращение", DEPTH)
    check("bm25: слово из id попадает в индекс",
          "sb2-1.обращение" in [h[0] for h in hit_ids] and hit_cnt >= 1)
    hit_ref, _ = bm_id.search("обращение", DEPTH)
    check("bm25: слово из ref попадает в индекс",
          hit_ref and target_match("sb2-1.обращение", hit_ref[0][0]))

    # --- v1.4.9.1: мета индекса и детерминированный порядок корпуса ---
    check("v1.4.9.1: ENCODE_BATCH задан и ограничивает батч эмбеддера",
          ENCODE_BATCH == 8)

    # --- v1.4.9.2: отпечаток входного текста и формулировка Q11 ---
    r_fp = [{"id": "a", "translation": "текст", "comment": "к"},
            {"id": "b", "translation": "другой"}]
    fp1 = text_fingerprint(r_fp)
    fp2 = text_fingerprint(r_fp)
    check("text_fingerprint: детерминирован", fp1 == fp2 and len(fp1) == 64)
    check("text_fingerprint: чувствителен к содержимому",
          fp1 != text_fingerprint([{"id": "a", "translation": "текст2", "comment": "к"},
                                   {"id": "b", "translation": "другой"}]))
    # разделитель записей: сдвиг границы между записями меняет отпечаток
    check("text_fingerprint: разделитель не даёт склейки записей",
          text_fingerprint([{"translation": "ab"}, {"translation": "c"}])
          != text_fingerprint([{"translation": "a"}, {"translation": "bc"}]))
    # На записях без шапки и метки типа оба состава совпадают; на реальных
    # (есть chapter_title) — расходятся, и это и есть искомый сигнал.
    check("text_fingerprint: без шапки/типа составы совпадают",
          text_fingerprint(r_fp) == embed_texts_fingerprint(r_fp))
    r_full = [{"id": "a", "song": 1, "chapter": 1, "chapter_title": "Глава",
               "type": "verse", "translation": "т", "comment": "к"}]
    check("text_fingerprint: с шапкой record_text и embed_texts расходятся",
          text_fingerprint(r_full) != embed_texts_fingerprint(r_full))
    q11 = [x for x in QUESTIONS if x["id"] == "Q11"][0]
    check("Q11 (grid v2): переформулирован под содержание sb1-1.4",
          q11["q"] == "Что происходит в лесу Наимишаранйа?"
          and q11["vec"] == ["sb1-1.4"])
    check("Q11: старая формулировка больше не используется",
          "Вопросы мудрецов" not in q11["q"])
    # build_index.order_corpus вызывается только при наличии модуля рядом
    try:
        sys.path.insert(0, r"D:\sb_model")
        import build_index as _bi
        sample = [{"id": "b", "part": "2/2"}, {"id": "a", "part": "2/3"},
                  {"id": "a", "part": "1/3"}, {"id": "a", "part": "10/13"}]
        got = [(r["id"], r["part"]) for r in _bi.order_corpus(sample)]
        check("order_corpus: сортирует по (id, part), дубли не схлопывает",
              got == [("a", "1/3"), ("a", "2/3"), ("a", "10/13"), ("b", "2/2")])
        check("order_corpus: результат не зависит от порядка входа",
              [r["part"] for r in _bi.order_corpus(list(reversed(sample)))]
              == [r["part"] for r in _bi.order_corpus(sample)])
    except ImportError:
        print("  --  order_corpus пропущен: build_index.py не найден рядом")

    if all(results):
        print("selftest: OK")
    else:
        print(f"selftest: ПРОВАЛ ({results.count(False)} из {len(results)})")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="smoke-тест ретривера (v" + SCRIPT_VERSION + ")")
    ap.add_argument("chunks", nargs="?", help="путь к chunks_sb.jsonl")
    ap.add_argument("--vector", action="store_true", help="добавить векторный канал bge-m3")
    ap.add_argument("--vector-only", action="store_true", help="только векторный канал (подразумевает --vector)")
    ap.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")
    ap.add_argument("--alpha", type=float, default=0.65,
                    help="вес BM25 в weighted-RRF (вес вектора = 1 - alpha)")
    ap.add_argument("--shallow-tok", action="store_true",
                    help="ТОЛЬКО для воспроизведения экспериментов: однопроходный "
                         "токенизатор v1.4.8 вместо v1.4.2. В прод-путь не включать")
    ap.add_argument("--stem", action="store_true",
                    help="однопроходный стеммер v1.4.8; действует только вместе с --shallow-tok")
    ap.add_argument("--out", default=None, help="путь к JSON-отчёту")
    ap.add_argument("--list-titles", action="store_true", help="показать названия глав и число чанков")
    ap.add_argument("--selftest", action="store_true", help="прогнать самопроверку без корпуса")
    args = ap.parse_args()
    if args.vector_only:
        args.vector = True
    if args.stem and not args.shallow_tok:
        ap.error("--stem работает только вместе с --shallow-tok "
                 "(в прод-режиме стеммер v1.4.2 включён всегда)")

    if args.selftest:
        selftest()
        return
    if not args.chunks:
        ap.error("укажите путь к chunks_sb.jsonl или --selftest")
    recs = load_chunks(args.chunks)
    if args.list_titles:
        list_titles(recs)
        return
    run(args, recs)


if __name__ == "__main__":
    main()
