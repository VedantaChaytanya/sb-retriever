# -*- coding: utf-8 -*-
"""Сборщик чанков для ретрива из результата sb_parser.parse_file.

Формат чанка:
  id    - sb{песнь}-{глава}.{стих} / sb{песнь}-{глава}.{стих}.N (N-я часть комм.)
  ref   - человекочитаемая ссылка: ШБ {песнь}.{глава}.{стих}
  type  - verse / grouped (ТЕКСТЫ N-M) / address (ОБРАЩЕНИЕ)
  part  - 1..N для нарезанных комментариев, иначе 1
  text  - цельный текст чанка: транслит, пары, перевод, комментарий, колофон
"""
import json
from sb_parser import FILES, parse_file, check_numbering

CM_LIMIT = 1500

def chunk_id(v, part=None):
    base = f"sb{v['canto']}-{v['chapter']}.{v['verse']}" if v['verse'] else \
           f"sb{v['canto']}-{v['chapter']}.address"
    return base + (f".{part}" if part and part > 1 else '')

def ref_str(v):
    if not v['verse']:
        return f"Шримад-Бхагаватам, песнь {v['canto']}, глава {v['chapter']}: обращение"
    rng = f", стихи {v['verse']}" if '-' in v['verse'] else f", стих {v['verse']}"
    return f"Шримад-Бхагаватам, песнь {v['canto']}, глава {v['chapter']}{rng}"

def verse_text(v):
    parts = []
    if v['translit']:
        parts.append('ТРАНСЛИТ: ' + v['translit'])
    if v['synonyms']:
        parts.append('СЛОВАРЬ: ' + '; '.join(
            f"{t} — {val}" if val else t for t, val in v['synonyms']))
    if v['translation']:
        parts.append('ПЕРЕВОД: ' + v['translation'])
    if v['comment']:
        parts.append('КОММЕНТАРИЙ: ' + v['comment'])
    if v['colophon']:
        parts.append(v['colophon'])
    return '\n\n'.join(parts)

def build(out='chunks_sb.jsonl'):
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for fn, canto in FILES:
            verses, others, chapters, ignored = parse_file(fn, canto)
            bad = check_numbering(verses)
            for v in verses:
                full = verse_text(v)
                cm = v['comment']
                if len(cm) > CM_LIMIT:
                    # режем только комментарий, остальное целиком в первый чанк
                    from sb_parser import split_comment
                    parts = split_comment(cm, CM_LIMIT)
                    body = full.replace('КОММЕНТАРИЙ: ' + cm, '', 1).rstrip()
                    for i, p in enumerate(parts, 1):
                        rec = {
                            'id': chunk_id(v, i), 'ref': ref_str(v), 'type': v['type'],
                            'part': i, 'file': v['file'], 'pages': v['pages'],
                            'text': (body + '\n\nКОММЕНТАРИЙ: ' + p).strip()
                                    if i == 1 else 'КОММЕНТАРИЙ (продолжение): ' + p,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        n += 1
                else:
                    rec = {
                        'id': chunk_id(v), 'ref': ref_str(v), 'type': v['type'],
                        'part': 1, 'file': v['file'], 'pages': v['pages'],
                        'text': full,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    n += 1
            print(f'{fn}: стихов {len(verses)}, чанков +, разрывов нумерации {len(bad)}, other {len(others)}')
    print('ИТОГО чанков:', n, '->', out)
    return n

if __name__ == '__main__':
    build()
