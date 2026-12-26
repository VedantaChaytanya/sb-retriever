#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт применения переработки каналов к holdout-сетке.
Читает evaluation/holdout_sb_v1.json и artifacts/channel_criterion_v2_results.md,
применяет разметку каналов по v2_results, пишет обновлённый JSON.
"""
import json
import re
import os

# Путь к директории проекта
PROJECT_DIR = 'D:/sb_model'

# Загрузка holdout-сетки
with open(os.path.join(PROJECT_DIR, 'evaluation', 'holdout_sb_v1.json'), encoding='utf-8') as f:
    data = json.load(f)

questions = data['questions']

# Парсинг таблицы из channel_criterion_v2_results.md
# Ищем строки вида: | H01 | A | lex | шнур(DF=3, IDF=7.51) |
with open(os.path.join(PROJECT_DIR, 'artifacts', 'channel_criterion_v2_results.md'), encoding='utf-8') as f:
    md_content = f.read()

# Извлекаем таблицу вопросов
channel_map = {}
for line in md_content.split('\n'):
    # Ищем строки таблицы: | H01 | A | lex | ... |
    m = re.match(r'\|\s*(H\d+)\s*\|\s*(\w+)\s*\|\s*(lex|vec|both)\s*\|\s*(.+?)\s*\|', line)
    if m:
        qid = m.group(1)
        channel = m.group(2)
        markers = m.group(4).strip()
        channel_map[qid] = {
            'channel': channel,
            'markers': markers
        }

print(f"Найдено вопросов в v2_results: {len(channel_map)}")
print(f"Всего вопросов в сетке: {len(questions)}")

# Применяем изменения
changes = []
for q in questions:
    qid = q['id']
    if qid not in channel_map:
        print(f"  WARNING: {qid} не найден в v2_results")
        continue
    
    old_lex = list(q['lex'])
    old_vec = list(q['vec'])
    new_channel = channel_map[qid]['channel']
    markers = channel_map[qid]['markers']
    
    # Определяем новые lex/vec
    new_lex = None
    new_vec = None
    if new_channel == 'lex':
        new_lex = old_lex  # lex-чанк остаётся
        new_vec = []
    elif new_channel == 'vec':
        new_lex = []
        new_vec = old_vec  # vec-чанк остаётся
    elif new_channel == 'both':
        new_lex = old_lex  # lex-чанк остаётся
        new_vec = old_vec  # vec-чанк остаётся
    
    # Проверяем, изменилось ли что-то
    lex_changed = old_lex != new_lex
    vec_changed = old_vec != new_vec
    
    if lex_changed or vec_changed:
        old_desc = f"lex={old_lex}, vec={old_vec}"
        new_desc = f"lex={new_lex}, vec={new_vec}"
        reason = f"канал={new_channel}, маркеры={markers}"
        changes.append(f"{qid}: {old_desc} -> {new_desc} ({reason})")
    
    # Обновляем поле note
    q['note'] = f"Канал: {new_channel}. {markers}"
    q['lex'] = new_lex
    q['vec'] = new_vec

# Записываем обновлённый JSON
with open(os.path.join(PROJECT_DIR, 'evaluation', 'holdout_sb_v1.json'), 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"\n{'='*60}")
print(f"Записано вопросов: {len(questions)}")
print(f"Изменений: {len(changes)}")
print(f"{'='*60}")

# Счётчики по каналам
lex_only = sum(1 for q in questions if q['lex'] and not q['vec'])
vec_only = sum(1 for q in questions if q['vec'] and not q['lex'])
both = sum(1 for q in questions if q['lex'] and q['vec'])
empty = sum(1 for q in questions if not q['lex'] and not q['vec'])

print(f"\n=== КАНАЛЫ ===")
print(f"lex_only: {lex_only}")
print(f"vec_only: {vec_only}")
print(f"both: {both}")
print(f"empty: {empty}")

# Счётчики по стратам
strata = {}
for q in questions:
    s = q['strat']
    if s not in strata:
        strata[s] = {'lex': 0, 'vec': 0, 'both': 0}
    if q['lex'] and not q['vec']:
        strata[s]['lex'] += 1
    elif q['vec'] and not q['lex']:
        strata[s]['vec'] += 1
    elif q['lex'] and q['vec']:
        strata[s]['both'] += 1
    else:
        strata[s]['empty'] += 1

print(f"\n=== СТРАТЫ ===")
for s in sorted(strata):
    print(f"  {s}: {strata[s]}")

# Счётчики по сложности
diffs = {}
for q in questions:
    d = q['difficulty']
    diffs[d] = diffs.get(d, 0) + 1

print(f"\n=== СЛОЖНОСТЬ ===")
for d in sorted(diffs):
    print(f"  {d}: {diffs[d]}")

# Счётчики по песням
songs = {}
for q in questions:
    # Определяем песню по первому чанку в lex или vec
    cid = (q['lex'] + q['vec'])[0] if (q['lex'] or q['vec']) else '?'
    song = cid.split('-')[0] if cid != '?' else '?'
    songs[song] = songs.get(song, 0) + 1

print(f"\n=== ПЕСНИ ===")
for s in sorted(songs):
    print(f"  {s}: {songs[s]}")

# Сохраняем лог изменений
log_path = os.path.join(PROJECT_DIR, 'artifacts', 'holdout_rework_log.md')
with open(log_path, 'w', encoding='utf-8') as f:
    f.write("# Лог переработки holdout-сетки\n\n")
    f.write(f"Вопросов: {len(questions)}\n")
    f.write(f"Изменений: {len(changes)}\n\n")
    f.write("## Изменения разметки\n\n")
    for c in changes:
        f.write(f"- {c}\n")
    f.write(f"\n## Сводка\n\n")
    f.write(f"### Каналы\n")
    f.write(f"- lex_only: {lex_only}\n")
    f.write(f"- vec_only: {vec_only}\n")
    f.write(f"- both: {both}\n")
    f.write(f"- empty: {empty}\n\n")
    f.write(f"### Страты\n")
    for s in sorted(strata):
        f.write(f"- {s}: {strata[s]}\n")
    f.write(f"\n### Сложность\n")
    for d in sorted(diffs):
        f.write(f"- {d}: {diffs[d]}\n")
    f.write(f"\n### Песни\n")
    for s in sorted(songs):
        f.write(f"- {s}: {songs[s]}\n")

print(f"\nЛог сохранён: {log_path}")
