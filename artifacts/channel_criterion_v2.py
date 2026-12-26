#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Критерий каналов v2.2: дедупликация по стему с проверкой префиксного вложения.
Если один стем — префикс другого (≥3 симв), считаем одной лексемой.
"""
import sys, json, math, re
from collections import Counter

sys.path.insert(0, 'D:/sb_model')
from build_index import tokenize, _normalize, _stem

# Загрузка корпуса
corpus = []
with open('D:/sb_model/chunks_sb.jsonl', encoding='utf-8') as f:
    for line in f:
        corpus.append(json.loads(line))

N = len(corpus)
print(f"Корпус: {N} чанков")

# Подсчёт DF и IDF
doc_freq = Counter()
for r in corpus:
    text = (r.get("translation", "") or "") + " " + (r.get("comment", "") or "")
    tokens = set(tokenize(text))
    for t in tokens:
        doc_freq[t] += 1

idf = {}
for token, df in doc_freq.items():
    idf[token] = math.log((N + 1) / (df + 1)) + 1

# Стоп-лист
question_words = {
    'какой', 'какая', 'какое', 'какие', 'кого', 'чего', 'кому', 'чему',
    'кем', 'чём', 'о ком', 'о чём', 'где', 'куда', 'откуда', 'когда',
    'почему', 'зачем', 'как', 'что', 'чья', 'чьи', 'чей',
    'который', 'которая', 'которое', 'которые', 'кто', 'каков', 'какова',
}

service_words = {
    'в', 'во', 'не', 'на', 'как', 'это', 'для', 'но', 'а', 'же', 'ли',
    'бы', 'или', 'из', 'у', 'по', 'до', 'за', 'то', 'он', 'она', 'они',
    'оно', 'мы', 'вы', 'мой', 'твой', 'свой', 'о', 'об', 'от', 'ко', 'к',
    'с', 'со', 'при', 'под', 'над', 'было', 'был', 'была', 'были', 'быть',
    'есть', 'его', 'её', 'их',
}

stop_stems = set()
for w in list(question_words) + list(service_words):
    tokens = tokenize(w)
    stop_stems.update(tokens)
    stop_stems.add(w.lower())

print(f"Стоп-лист: {len(stop_stems)} элементов")

# Загрузка holdout-сетки
with open('D:/sb_model/evaluation/holdout_sb_v1.json', encoding='utf-8') as f:
    data = json.load(f)

questions = data['questions']

idf_threshold = 6.5
min_stem_len = 4

print(f"\n--- Критерий маркера: IDF > {idf_threshold} И длина >= {min_stem_len} ---")
print("--- Дедупликация: один стем — префикс другого (≥3 симв) = одна лексема ---")

results = []

for q in questions:
    qid = q['id']
    qtext = q['q'].lower()
    tokens = set(tokenize(qtext))
    
    content_tokens = tokens - stop_stems
    
    # Ищем маркеры-кандидаты
    raw_candidates = []
    for t in content_tokens:
        df = doc_freq.get(t, 0)
        candidate_idf = idf.get(t, 0)
        if candidate_idf > idf_threshold and len(t) >= min_stem_len:
            raw_candidates.append({
                'token': t,
                'df': df,
                'idf': candidate_idf,
                'stem': _stem(t)
            })
    
    # Дедупликация по стему: если один стем — префикс другого (≥3 симв), считаем одной лексемой
    # Берём кандидат с максимальным IDF для каждой группы
    unique_candidates = []
    used_indices = set()
    
    for i, c1 in enumerate(raw_candidates):
        if i in used_indices:
            continue
        # Ищем кандидатов, стем которых — префикс текущего или наоборот
        group = [c1]
        for j, c2 in enumerate(raw_candidates):
            if i == j or j in used_indices:
                continue
            stem1 = c1['stem']
            stem2 = c2['stem']
            # Проверяем префиксное вложение (минимум 3 символа)
            if len(stem1) >= 3 and len(stem2) >= 3:
                if stem1.startswith(stem2) or stem2.startswith(stem1):
                    group.append(c2)
        
        # В группе берём кандидат с максимальным IDF
        best = max(group, key=lambda x: x['idf'])
        unique_candidates.append(best)
        for c in group:
            idx = raw_candidates.index(c)
            used_indices.add(idx)
    
    n_candidates = len(unique_candidates)
    
    # Классификация
    if n_candidates == 0:
        channel = 'vec'
    elif n_candidates == 1:
        channel = 'lex'
    else:
        channel = 'both'
    
    results.append({
        'id': qid,
        'channel': channel,
        'candidates': unique_candidates,
        'qtext': q['q'],
        'strat': q['strat'],
        'category': q['category']
    })

# Итоги
lex_only = sum(1 for r in results if r['channel'] == 'lex')
vec_only = sum(1 for r in results if r['channel'] == 'vec')
both = sum(1 for r in results if r['channel'] == 'both')

print(f"\nlex_only: {lex_only}")
print(f"vec_only: {vec_only}")
print(f"both: {both}")

# По стратам
strata_channels = {}
for r in results:
    strat = r['strat']
    if strat not in strata_channels:
        strata_channels[strat] = {'lex': 0, 'vec': 0, 'both': 0}
    strata_channels[strat][r['channel']] += 1

print("\nПо стратам:")
for strat in sorted(strata_channels):
    print(f"  {strat}: {strata_channels[strat]}")

# Детальный вывод
print("\n=== ТАБЛИЦА ВОПРОСОВ (с дедупликацией по префиксу) ===")
for r in results:
    cand_str = ', '.join([f"{c['token']}(DF={c['df']}, IDF={c['idf']:.2f})" for c in r['candidates']]) if r['candidates'] else 'нет'
    print(f"  {r['id']}: {r['channel']:6} | {cand_str}")

# Сохранение результатов
with open('D:/sb_model/artifacts/channel_criterion_v2_results_data.json', 'w', encoding='utf-8') as f:
    json.dump({
        'formula': f'IDF = ln(({N}+1)/(DF+1)) + 1',
        'threshold_idf': idf_threshold,
        'min_stem_len': min_stem_len,
        'stoplist_size': len(stop_stems),
        'dedup_method': 'prefix_inclusion (>=3 chars)',
        'results': results,
        'counts': {'lex_only': lex_only, 'vec_only': vec_only, 'both': both}
    }, f, ensure_ascii=False, indent=2)
