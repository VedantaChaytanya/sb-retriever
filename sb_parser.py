# -*- coding: utf-8 -*-
"""Парсер Шримад-Бхагаватам (русское издание BBT) из PDF в чанки для ретрива.

Типографика издания:
  маркер "ТЕКСТ N"      - TimesNewRomanPS-BoldMT, 15-16.5pt
  заголовок главы       - "ГЛАВА N. Название", BoldMT 15-18pt (возможно в 2 строки)
  транслитерация        - TimesNewRomanPS-BoldItal
  синонимы              - термин ItalicMT (с артефактами разрядки) + значение BoldMT
  перевод               - чистый BoldMT, красная строка x>=12, продолжения x=5
  комментарий           - TimesNewRomanPSMT, метка "КОММЕНТАРИЙ:"
  санскрит-цитаты в комм- BoldItal (остаются внутри комментария)
  колофон               - чистый ItalicMT, "Так заканчивается комментарий..."
"""
import pymupdf, re, json, os, sys, statistics

MARK_RE = re.compile(r'^ТЕКСТ(?:Ы)?\s*(\d+)(?:\s*[-\u2013\u2014]\s*(\d+))?\s*$')
GLAVA_RE = re.compile(r'^ГЛАВА\s+(\d+)\b\s*[.]?\s*(.*)$')
COLO_RE = re.compile(r'^Так\s+заканчивается', re.I)
LABEL_RE = re.compile(r'^К\s*О\s*М\s*М\s*Е\s*Н\s*Т\s*А\s*Р\s*И\s*Й\s*:\s*')
ADDRESS_RE = re.compile(r'^ОБРАЩЕНИЕ\s*$')

def fcls(f):
    if 'BoldItal' in f: return 'BI'
    if 'Ital' in f: return 'I'
    if 'Bold' in f: return 'B'
    return 'R'

def fix_sp(t):
    """Склейка разрядки: 'т е н е' -> 'тене', 'к аит авах' -> 'каитавах'."""
    if not t or not t.strip():
        return t
    toks = [x for x in t.split(' ') if x]
    if any(len(x) == 1 for x in toks):
        return ''.join(toks)
    return t

def page_lines(doc, pno):
    d = doc[pno].get_text('dict')
    raw = []
    for b in d['blocks']:
        if b['type'] != 0:
            continue
        for l in b['lines']:
            for s in l['spans']:
                t = s['text']
                if t.strip():
                    raw.append((s['bbox'][1], s['bbox'][0], s['bbox'][2], s['font'], s['size'], t))
    raw.sort(key=lambda r: (r[0], r[1]))
    rows = []
    cur_y = None
    for y0, x0, x1, f, sz, t in raw:
        if cur_y is None or y0 - cur_y > 3.5:
            rows.append([y0, [(x0, x1, f, sz, t)]])
            cur_y = y0
        else:
            rows[-1][1].append((x0, x1, f, sz, t))
    lines = []
    for y0, sps in rows:
        sps.sort(key=lambda s: s[0])
        parts = []; classes = set(); prev = None
        for x0, x1, f, sz, t in sps:
            if prev is not None and parts:
                if not parts[-1].endswith(' ') and not t.startswith(' ') and x0 - prev > 1.2:
                    parts.append(' ')
            parts.append(t)
            classes.add(fcls(f))
            prev = x1
        text = ''.join(parts)
        lines.append({'y': y0, 'x': sps[0][0], 'text': text, 'classes': classes,
                      'size': max(s[3] for s in sps), 'spans': sps})
    return lines

def _join(a, b):
    """Склейка фрагментов с пробелом там, где оба конца не пусты."""
    if not a: return b
    if not b: return a
    if a.endswith(' ') or b.startswith(' '): return a + b
    return a + ' ' + b

def parse_synonyms(atoms):
    """atoms: [(cls, text)] в порядке чтения -> [(term, value)]
    dash_seen: встречен одиночный дефис-спан — следующий курсивный
    фрагмент трактуем как значение (брак вёрстки, значение набрано
    курсивом), а не как новый термин."""
    pairs = []; term = None; val = None; on_new_line = False; dash_seen = False
    for cls, t in atoms:
        if not t or not t.strip():
            continue
        if cls == 'NL':
            on_new_line = True
            continue
        if cls in ('I', 'BI'):
            if val:
                pairs.append((term, val))
                term = val = None
                dash_seen = False
            if term is not None:
                if dash_seen:
                    # значение набрано курсивом (брак вёрстки)
                    val = _join(val, t)
                    dash_seen = False
                    on_new_line = False
                    continue
                ts = t.strip()
                if term.endswith('-'):
                    term = term.rstrip() + ts          # перенос: 'бхакти-' + 'йогах'
                elif len(ts) <= 1:
                    term = term.rstrip() + ts          # кернинг: 'а','т','р'
                elif on_new_line:
                    term = term.rstrip() + '-' + ts    # разрыв слова на границе строки
                else:
                    term = term.rstrip() + ts          # кернинг внутри строки: 'к аит авах'
            else:
                term = t
            on_new_line = False
        else:  # B / R
            tt = t.lstrip()
            if val is None:
                if tt.startswith('-'):
                    rest = tt[1:].lstrip()
                    if rest:
                        val = rest
                        dash_seen = False
                    else:
                        dash_seen = True   # дефис в конце строки/спана
                elif term is not None:
                    val = tt  # значение без тире (брак вёрстки)
                else:
                    term = _join(term, tt)
            else:
                val = _join(val, t)
            on_new_line = False
    if term is not None:
        pairs.append((term, val if val is not None else ''))
    out = []
    for term, val in pairs:
        term = re.sub(r'\s+', ' ', term).strip(' ;.,')
        val = re.sub(r'\s+', ' ', val).strip()
        if term:
            out.append((term, val))
    return out

def split_comment(text, limit=1500):
    """Резка длинного комментария: по границам предложений, сверхдлинные
    предложения без пунктуации режутся жёстко по словам."""
    if len(text) <= limit:
        return [text]
    pieces = []
    for s in re.split(r'(?<=[.!?…])(?=\s)', text):
        while len(s) > limit:
            cut = s.rfind(' ', 0, limit)
            if cut <= 0:
                cut = limit
            pieces.append(s[:cut])
            s = s[cut:].lstrip()
        pieces.append(s)
    parts, buf = [], ''
    for s in pieces:
        if buf and len(buf) + len(s) + 1 > limit:
            parts.append(buf.strip()); buf = s
        else:
            buf = (buf + ' ' + s).strip()
    if buf.strip():
        parts.append(buf.strip())
    return parts

FILES = [('sb1.1.pdf', 1), ('sb1.2.pdf', 1), ('sb2.pdf', 2), ('sb3.1.pdf', 3)]

def parse_file(fn, canto):
    doc = pymupdf.open(fn)
    verses = []; others = []; chapters = []
    cur = None; state = 'INIT'; chapter = 0; chapter_title = ''
    last_syn_text = ''
    ignored_chars = 0

    def flush():
        nonlocal cur, state, last_syn_text
        if cur is not None:
            syn = parse_synonyms(cur['syn_atoms'])
            verses.append({
                'canto': canto, 'chapter': chapter, 'verse': cur['verse'],
                'type': cur.get('type', 'verse'),
                'translit': ' '.join(x.strip() for x in cur['translit'] if x.strip()),
                'synonyms': syn,
                'translation': '\n\n'.join(p for p in cur['trans'] if p.strip()),
                'comment': '\n\n'.join(p for p in cur['comment'] if p.strip()),
                'colophon': ' '.join(x.strip() for x in cur['colophon'] if x.strip()),
                'pages': cur['pages'], 'file': fn,
            })
        cur = None; state = 'INIT_BEFORE_CH'; last_syn_text = ''

    def start_verse(a, b):
        nonlocal cur, state
        cur = {'verse': '' if a is None else (f'{a}' if not b else f'{a}-{b}'), 'type': 'verse', 'translit': [],
               'syn_atoms': [], 'trans': [], 'comment': [], 'colophon': [], 'pages': [],
               'tr_para': ''}
        state = 'TL'

    for pno in range(doc.page_count):
        for ln in page_lines(doc, pno):
            text = ln['text'].strip()
            if not text:
                continue
            cls = ln['classes']; size = ln['size']; x = ln['x']
            m = MARK_RE.match(text) if (cls == {'B'} and size >= 14) else None
            if m:
                flush(); start_verse(int(m.group(1)), m.group(2))
                continue
            if (state != 'AFTER_CH' and cls == {'B'} and 14 <= size <= 16.5
                    and ADDRESS_RE.match(text)):
                flush(); start_verse(None, None); cur['type'] = 'address'
                continue
            g = GLAVA_RE.match(text) if (cls == {'B'} and size >= 15) else None
            if g:
                flush()
                chapter = int(g.group(1)); chapter_title = g.group(2).strip()
                chapters.append((chapter, chapter_title))
                state = 'AFTER_CH'
                continue
            if state == 'AFTER_CH':
                if cls == {'B'} and size >= 15 and not MARK_RE.match(text):
                    chapter_title = (chapter_title + ' ' + text).strip()
                    chapters[-1] = (chapter, chapter_title)
                    continue
                if not (cls == {'B'} and size >= 14):
                    ignored_chars += len(text)
                    continue
                continue
            if state in ('INIT', 'INIT_BEFORE_CH'):
                continue
            if cur is not None and pno not in cur['pages']:
                cur['pages'].append(pno)

            if state == 'TL':
                if cls == {'BI'}:
                    cur['translit'].append(fix_sp(text))
                    continue
                if cls == {'R'} and x >= 40:
                    # брак вёрстки: строка транслита набрана обычным шрифтом
                    cur['translit'].append(text)
                    continue
                state = 'SYN'
            if state == 'SYN':
                if 'I' in cls or 'BI' in cls:
                    cur['syn_atoms'].append(('NL', ''))
                    for x0, x1, f, sz, t in ln['spans']:
                        fc = fcls(f)
                        if fc == 'BI' and t.lstrip().startswith('-'):
                            cur['syn_atoms'].append(('B', t))
                        elif fc in ('B', 'R'):
                            cur['syn_atoms'].append(('B', t))
                        else:
                            cur['syn_atoms'].append(('I', fix_sp(t) if fc == 'I' else t))
                    last_syn_text = text
                    continue
                if cls == {'B'}:
                    if x >= 12 or last_syn_text.endswith((';', '.')):
                        state = 'TR'
                    else:
                        cur['syn_atoms'].append(('NL', ''))
                        cur['syn_atoms'].append(('B', text))
                        last_syn_text = text
                        continue
                elif cls == {'R'}:
                    if x >= 40:
                        cur['translit'].append(text)
                        continue
                    cur['syn_atoms'].append(('NL', ''))
                    cur['syn_atoms'].append(('B', text))
                    last_syn_text = text
                    continue
                else:
                    others.append((fn, pno, round(ln['y']), 'SYN', sorted(cls), text[:60]))
                    continue
            if state == 'TR':
                if cls == {'B'}:
                    if x >= 12:
                        cur['trans'].append(text)
                    elif cur['trans']:
                        cur['trans'][-1] += ' ' + text
                    else:
                        cur['trans'].append(text)
                    continue
                if cls == {'I'}:
                    if COLO_RE.match(text):
                        state = 'COL'; cur['colophon'].append(text); continue
                    cur['comment'].append(text); continue
                if 'R' in cls:
                    state = 'CM'
                elif cls == {'BI'}:
                    others.append((fn, pno, round(ln['y']), 'TR-BI', sorted(cls), text[:60]))
                    continue
            if state == 'CM':
                if cls == {'I'}:
                    if COLO_RE.match(text):
                        state = 'COL'
                        cur['colophon'].append(text)
                    else:
                        cur['comment'].append(text)
                    continue
                if 'R' in cls:
                    if x >= 12:
                        cur['comment'].append(text)
                    elif cur['comment']:
                        cur['comment'][-1] += ' ' + text
                    else:
                        cur['comment'].append(text)
                    continue
                if cls == {'BI'}:
                    cur['comment'].append(text); continue
                if cls == {'B'}:
                    cur['comment'].append(text); continue
                others.append((fn, pno, round(ln['y']), 'CM', sorted(cls), text[:60]))
                continue
            if state == 'COL':
                if cls == {'I'}:
                    cur['colophon'].append(text); continue
                state = 'DONE'
                continue
            if state == 'DONE':
                ignored_chars += len(text)
                continue
    flush()
    doc.close()
    return verses, others, chapters, ignored_chars

def check_numbering(verses):
    """Непрерывность нумерации стихов внутри глав (с учётом диапазонов)."""
    bad = []
    by_ch = {}
    for v in verses:
        by_ch.setdefault((v['canto'], v['chapter']), []).append(v)
    for (c, ch), vs in by_ch.items():
        expect = 1
        for v in vs:
            if not v['verse']:
                continue
            if '-' in v['verse']:
                a, b = v['verse'].split('-'); a, b = int(a), int(b)
            else:
                a = b = int(v['verse'])
            if a != expect:
                bad.append((c, ch, v['verse'], expect))
            expect = b + 1
    return bad

def main():
    all_v = []; all_o = []; all_ch = {}
    for fn, canto in FILES:
        if not os.path.exists(fn):
            print(f'!! {fn} не найден'); continue
        verses, others, chapters, ignored = parse_file(fn, canto)
        all_v += verses
        all_o += others
        all_ch[fn] = chapters
        bad = check_numbering(verses)
        missing = {'tr': 0, 'syn': 0, 'trn': 0, 'cm': 0}
        for v in verses:
            missing['tr'] += not v['translit']; missing['syn'] += not v['synonyms']
            missing['trn'] += not v['translation']; missing['cm'] += not v['comment']
        lens = [len(v['comment']) for v in verses]
        print(f'== {fn} (песнь {canto}) ==')
        print(f'  стихов: {len(verses)}; глав: {len(chapters)} ({[c for c,_ in chapters]})')
        print(f'  нарушений нумерации: {len(bad)}; пропусков секций: {missing}')
        print(f'  строк-"other": {len(others)}; игнор. символов (синопсисы и пр.): {ignored}')
        if lens:
            print(f'  комментарий: медиана {int(statistics.median(lens))} зн., max {max(lens)}, без комментария {sum(1 for x in lens if x==0)}')
        for b in bad[:5]:
            print('   ! нумерация:', b)
    print()
    print('ВСЕГО стихов:', len(all_v))
    print('ВСЕГО строк-"other":', len(all_o))
    # примеры other
    for o in all_o[:15]:
        print('  ?', o)
    return all_v

if __name__ == '__main__':
    main()
