# text_builder.py — канонический состав текста для эмбеддера (v1.5.0)
#
# Состав: chapter_title + translation + (comment, если непуст, иначе comment_full).
# Транслит и synonyms НЕ входят.
#
# Импортуют: build_index.py (embed_texts), smoke_test.py (record_text, text_fingerprint).

def record_text(r):
    """Канонический текст чанка для эмбеддера.

    Приоритет: chapter_title + translation + comment (если непуст),
    иначе фолбэк на comment_full.
    """
    parts = []
    ct = r.get("chapter_title") or ""
    if ct.strip():
        parts.append(ct.strip())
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
    return " ".join(parts)
