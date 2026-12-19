
# -*- coding: utf-8 -*-
"""
sb_parser.py — парсер PDF издания «Шримад-Бхагаватам» (Бхактиведанта Бук Траст).

Извлекает структурированные чанки: ссылка «ШБ 1.2.34» (или диапазон «2.3.2-7»),
название главы, санскрит-транслит, пословный разбор (пары «термин - значение»),
литературный перевод, комментарий.

Опора на верстку издания (Times New Roman):
  - маркеры «ТЕКСТ N» / «ТЕКСТЫ X-Y» и «ГЛАВА N.» — BoldMT, кегль 16.5;
  - транслитерация стиха — чистый BoldItal;
  - синонимы: термин курсивом, значение BoldMT;
  - перевод — чистый BoldMT, первая строка абзаца с отступом ~14pt;
  - комментарий — обычный MT (курсив ссылок внутри не мешает);
  - колофон «Так заканчивается комментарий...» — чистый ItalicMT.
Строки PDF рвутся по выравниванию, поэтому сначала — реконструкция
визуальных строк по Y с восстановлением пробелов по зазорам спанов.
"""

import re
import fitz  # pymupdf

R = "TimesNewRomanPSMT"
B = "TimesNewRomanPS-BoldMT"
I = "TimesNewRomanPS-ItalicMT"
BI = "TimesNewRomanPS-BoldItal"

RE_MARKER = re.compile(r"^ТЕКСТЫ?\s+(\d+)(?:\s*[-–]\s*(\d+))?$")
RE_CHAPTER = re.compile(r"^ГЛАВА\s+(\d+)\.\s*(.*)$")
RE_COLOPHON = re.compile(r"^Так заканчивается комментарий", re.I)
RE_DIGITS = re.compile(r"^\d{1,4}$")


def visual_lines(page):
    items = []
    for bl in page.get_text("dict")["blocks"]:
        if bl.get("type") != 0:
            continue
        for ln in bl["lines"]:
            for s in ln["spans"]:
                if not s["text"].strip():
                    continue
                items.append((s["bbox"][1], s["bbox"][0], s["bbox"][2],
                              s["font"], round(s["size"], 1), s["text"]))
    items.sort()
    lines = []
    for y, x0, x1, f, sz, t in items:
        if lines and abs(lines[-1]["y"] - y) < 3:
            cur = lines[-1]
            sep = " " if x0 - cur["x1"] > 1.2 else ""
            cur["spans"].append((x0, f, sz, sep + t))
            cur["x1"] = max(cur["x1"], x1)
        else:
            lines.append({"y": y, "x0": x0, "x1": x1, "spans": [(x0, f, sz, t)]})
    for L in lines:
        L["text"] = re.sub(r"\s+", " ", "".join(t for _, _, _, t in L["spans"])).strip()
        L["fonts"] = {f for _, f, _, _ in L["spans"]}
        L["maxsize"] = max(sz for _, _, sz, _ in L["spans"])
        L["x0"] = min(x for x, _, _, _ in L["spans"])
        L["ends"] = L["text"][-1:] if L["text"] else ""
    return lines


def line_kind(L):
    F, t = L["fonts"], L["text"]
    if L["maxsize"] > 12 and F == {B}:
        if RE_MARKER.match(t):
            return "marker"
        if RE_CHAPTER.match(t):
            return "chapter"
        return "bigbold"
    if F == {BI}:
        return "bi"
    if F == {B}:
        return "pureB"
    if F == {I}:
        return "colophon" if RE_COLOPHON.match(t) else "italic"
    if I in F or BI in F:
        return "syn"
    return "plain"


def new_verse(ch_num, lo, hi, page):
    return {"ch": ch_num, "lo": lo, "hi": hi, "translit": [], "syn": [],
            "body": [], "comm": [], "pages": {page}, "state": "translit"}


def parse_file(path):
    doc = fitz.open(path)
    chapters = []
    cur_ch = None
    verse = None
    stats = {"markers": 0, "synB_fallback_cont": 0, "synB_to_body": 0,
             "digits_skipped": 0, "colophons": 0}

    def close_verse():
        nonlocal verse
        if verse is not None and cur_ch is not None:
            cur_ch["verses"].append(verse)
            verse = None

    for pno in range(doc.page_count):
        for L in visual_lines(doc[pno]):
            t = L["text"]
            kind = line_kind(L)
            page = pno + 1

            if kind == "marker":
                close_verse()
                stats["markers"] += 1
                m = RE_MARKER.match(t)
                lo = int(m.group(1))
                hi = int(m.group(2)) if m.group(2) else lo
                if cur_ch is None:
                    cur_ch = {"num": None, "title": "", "verses": []}
                    chapters.append(cur_ch)
                verse = new_verse(cur_ch["num"], lo, hi, page)
                continue
            if kind == "chapter":
                close_verse()
                m = RE_CHAPTER.match(t)
                cur_ch = {"num": int(m.group(1)), "title": m.group(2).strip(),
                          "verses": []}
                chapters.append(cur_ch)
                continue
            if cur_ch is None or verse is None:
                if kind == "bigbold" and cur_ch is not None:
                    cur_ch["title"] = (cur_ch["title"] + " " + t).strip()
                continue
            if kind == "bigbold":
                continue
            if RE_DIGITS.match(t):
                stats["digits_skipped"] += 1
                continue

            verse["pages"].add(page)
            st = verse["state"]

            if st == "translit":
                if kind == "bi":
                    verse["translit"].append(t)
                    continue
                verse["state"] = "syn"  # переобрабатываем строку ниже

            st = verse["state"]

            if st == "syn":
                if kind in ("syn", "bi"):
                    verse["syn"].append(t)
                    continue
                if kind == "pureB":
                    # продолжение значения или начало перевода
                    if L["x0"] >= 12 or L["ends"] not in ";-,–":
                        stats["synB_to_body"] += 1
                        verse["state"] = "body"
                        verse["body"].append(t)
                    else:
                        stats["synB_fallback_cont"] += 1
                        verse["syn"].append(t)
                    continue
                if kind == "plain":
                    verse["state"] = "comm"   # синонимов нет (теоретически)
                    verse["comm"].append(t)
                    continue
                # kind == 'italic' / 'colophon' — редкость, пропускаем
                continue

            if st == "body":
                if kind == "plain":
                    verse["state"] = "comm"
                    verse["comm"].append(t)
                elif kind == "colophon":
                    stats["colophons"] += 1
                    close_verse()
                else:
                    verse["body"].append(t)
                continue

            if st == "comm":
                if kind == "colophon":
                    stats["colophons"] += 1
                    close_verse()
                else:
                    verse["comm"].append(t)
                continue

    close_verse()
    return chapters, stats


if __name__ == "__main__":
    files = [("sb1.1.pdf", 1), ("sb1.2.pdf", 1), ("sb2.pdf", 2), ("sb3.1.pdf", 3)]
    total = 0
    for path, song in files:
        chapters, stats = parse_file(path)
        nv = sum(len(c["verses"]) for c in chapters)
        total += nv
        print(f"{path}: глав {len(chapters)}, стихов {nv}, маркеров {stats['markers']}, "
              f"колофонов {stats['colophons']}, синонимные-B: продолжение "
              f"{stats['synB_fallback_cont']} / перевод {stats['synB_to_body']}")
    print("ИТОГО стихов:", total)
