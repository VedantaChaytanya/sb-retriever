# build_index.py v1.5.0 — нормализация, стемминг, обогащение по типу, BM25 + сборка faiss-индекса
# Веданта / Шримад-Бхагаватам (песни 1-3)
# v1.5.0: канонический состав эмбеддера = chapter_title + translation + comment/comment_full
#         record_text импортируется из text_builder.py (единый источник)
import hashlib, json, math, os, re
from collections import Counter
from text_builder import record_text

NORM_VERSION = "v1.5.0"
ALIASES = {"матсья": "матсйа"}
DAY_FORMS = {"день": "дн", "дня": "дн", "дне": "дн", "днем": "дн", "дни": "дн"}
TYPE_LABELS = {"address": "обращение обращение мантра вступление"}
# слова, перед которыми НЕ склеиваем "X и" (иначе "конце дня" -> мусорные токены)
GLUE_STOP = {"дня", "чем", "все", "всё", "она", "они", "это", "того", "для", "как", "там", "так"}

def _normalize(text):
    text = text.lower().replace("ё", "е")
    for a, b in ALIASES.items():
        text = text.replace(a, b)
    # кернинг-склейка: "шрут и" -> "шрути" (разорванный OCR-токен)
    def _glue(m):
        return m.group(0) if m.group(2).lower() in GLUE_STOP else m.group(1) + "и " + m.group(2)
    text = re.sub(r"\b([а-я]{3,}) и ([а-я]+)", _glue, text)
    return text

def _stem(w):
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

STOP = set("и в во не на что как это для но а же ли бы или из у по до за то он она они оно мы вы мой твой свой о об от ко к с со при под над было был была были быть есть его её их".split())

def tokenize(text, deep=True):
    text = _normalize(text)
    words = re.findall(r"[а-я]+", text)
    out = []
    for w in words:
        if w in STOP or len(w) < 2:
            continue
        s = _stem(w)
        out.append(s)
        if deep and len(w) > 7:
            out.append(w[:4])  # подслег: пересечение по приставке/корню
    return out

def enrich_header(r):
    """Шапка 'Песнь N. Глава M. Название' — только с реальным названием главы."""
    t = r.get("chapter_title") or ""
    if not t:
        return f"песнь {r['song']} глава {r['chapter']}"
    return f"песнь {r['song']} глава {r['chapter']} {t.lower()}"

def enrich_type(r):
    """Обогащение строго по типу чанка, не по слову в тексте."""
    return TYPE_LABELS.get(r["type"], "")

def build_texts(records, use_header=True):
    texts, tokens = [], []
    for r in records:
        parts = [r.get("translation", ""), r.get("synonyms", ""), r.get("comment", "")]
        if use_header:
            parts.insert(0, enrich_header(r))
        lbl = enrich_type(r)
        if lbl:
            parts.append(lbl)
        t = tokenize(" ".join(p for p in parts if p))
        texts.append(t)
        tokens.append(t)
    return texts, tokens

def embed_texts(records, use_header=True):
    """Натуральный текст чанка для эмбеддера — БЕЗ стемминга.

    v1.5.0: использует канонический record_text из text_builder.py
    (chapter_title + translation + comment/comment_full).
    use_header сохранён для обратной совместимости — при False
    record_text вернёт только translation+comment (без chapter_title).
    """
    out = []
    for r in records:
        if use_header:
            # record_text включает chapter_title
            out.append(record_text(r))
        else:
            # фолбэк: translation + comment/comment_full без шапки
            parts = []
            t = r.get("translation") or ""
            if t.strip():
                parts.append(t.strip())
            c = r.get("comment") or ""
            if c.strip():
                parts.append(c.strip())
            else:
                cf = r.get("comment_full") or ""
                if cf.strip():
                    parts.append(cf.strip())
            out.append(" ".join(parts))
    return out

def embed_corpus(records, model_name="BAAI/bge-m3", out_prefix="index/sb",
                 use_header=True, batch_size=16):
    """Строит faiss-индекс + meta.jsonl. Требует: pip install sentence-transformers faiss-cpu"""
    from sentence_transformers import SentenceTransformer
    import faiss
    # Детерминированный порядок: сортировка по id, при равных id — по исходной
    # позиции (у корпуса есть дубли id: например sb1-1.4 встречается дважды,
    # поэтому одного id как ключа недостаточно). Индекс и мета пишутся в ЭТОМ
    # ЖЕ порядке, поэтому всегда сходятся.
    records = order_corpus(records)
    texts = embed_texts(records, use_header=use_header)
    # v1.5.0: отпечаток текста из record_text (канонический состав).
    fp = embed_text_fingerprint(texts)
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=True, batch_size=batch_size)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb.astype("float32"))
    os.makedirs(os.path.dirname(out_prefix + ".faiss") or ".", exist_ok=True)
    faiss.write_index(index, out_prefix + ".faiss")
    os.makedirs(os.path.dirname(out_prefix + "_meta.jsonl") or ".", exist_ok=True)
    with open(out_prefix + "_meta.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(records):
            f.write(json.dumps({"id": r["id"], "ref": r.get("ref", ""), "pos": i,
                                "text_fingerprint": fp,
                                "text_builder": "build_index.embed_texts(use_header=%s, v1.5.0: title+translation+comment)" % bool(use_header)},
                               ensure_ascii=False) + "\n")
    print(f"meta: {out_prefix}_meta.jsonl ({len(records)} строк, text_fingerprint={fp[:16]}…, "
          f"use_header={bool(use_header)})")
    return len(records), emb.shape[1]


def embed_text_fingerprint(texts):
    """SHA256 по списку текстов, ушедших в эмбеддер (с разделителем записей).

    v1.5.0: texts собраны через record_text из text_builder.py.
    """
    h = hashlib.sha256()
    for t in texts:
        h.update((t or "").encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def order_corpus(records):
    """Канонический порядок записей для индекса: (id, part).

    Гарантирует, что index/sb.faiss и index/sb_meta.jsonl совпадают между собой
    и не зависят от порядка строк во входном chunks_sb.jsonl.

    ВАЖНО: сортировать только по id НЕЛЬЗЯ. В корпусе есть дубли id (2680 строк
    против 1630 уникальных id; у sb1-1.1, например, 13 записей). Если вторичным
    ключом брать позицию в файле, то при другом порядке входа внутренний порядок
    группы изменится, и соответствие «вектор <-> чанк» поедет при неизменном
    списке id. Вторичный ключ — поле part ("N/M"); оно уникально внутри каждого
    id (проверено: 0 нарушений на всех 658 группах с дублями), поэтому порядок
    воспроизводим при любом порядке входа.
    """
    def part_key(r):
        head, _, tail = str(r.get("part") or "").partition("/")
        try:
            return (0, int(head), int(tail or 0))
        except ValueError:
            return (1, 0, 0)          # нечисловой part — в конец, детерминированно
    return sorted(records, key=lambda r: (str(r.get("id", "")), part_key(r)))

class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.docs = docs_tokens
        self.tf = [Counter(d) for d in docs_tokens]
        self.dl = [len(d) for d in docs_tokens]
        self.avgdl = sum(self.dl) / max(1, self.N)
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()}

    def search(self, query_tokens, top_k=10):
        q = [t for t in query_tokens if t in self.idf]
        scores = []
        for i in range(self.N):
            s, L = 0.0, self.dl[i]
            tf = self.tf[i]
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avgdl))
            scores.append(s)
        ranked = sorted(range(self.N), key=lambda i: -scores[i])
        return [(i, scores[i]) for i in ranked[:top_k * 3] if scores[i] > 0][:top_k * 3]

def propagate_titles(records):
    """Баг данных: chapter_title заполнен только у первых чанков главы.
    Пропагируем название на все чанки той же (song, chapter)."""
    titles = {}
    for r in records:
        t = r.get("chapter_title")
        if t:
            titles[(r["song"], r["chapter"])] = t
    n = 0
    for r in records:
        if not r.get("chapter_title"):
            t = titles.get((r["song"], r["chapter"]))
            if t:
                r["chapter_title"] = t
                n += 1
    return n

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="build_index: BM25-проверка или faiss-индекс")
    ap.add_argument("corpus")
    ap.add_argument("--vector", action="store_true")
    ap.add_argument("--out-prefix", default="index/sb")
    ap.add_argument("--model", default="BAAI/bge-m3")
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.corpus, encoding="utf-8") if l.strip()]
    n = propagate_titles(recs)
    print(f"corpus={len(recs)}  propagate_titles=+{n}")
    if args.vector:
        n2, dim = embed_corpus(recs, args.model, args.out_prefix)
        print(f"faiss: {n2} чанков, dim={dim} -> {args.out_prefix}.faiss + {args.out_prefix}_meta.jsonl")
    else:
        texts, _ = build_texts(recs)
        bm = BM25(texts)
        print(f"bm25 готов: {len(texts)} чанков, avgdl={bm.avgdl:.0f}")
