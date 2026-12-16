# Проверка workflow

Кейс `ssh_bruteforce_success`. Модель — deepseek/deepseek-v4.1-flash.

## Обычный ответ

- Попытки шага 1 — OK
- Выполненные шаги — 1_classification, 2a_iocs, 2b_severity, 3_text
- Успех — True, LLM-вызовов — 4

## Одна ошибка

- Попытки шага 1 — schema, OK
- Выполненные шаги — 1_classification, 2a_iocs, 2b_severity, 3_text
- Успех — True, LLM-вызовов — 5

## Ошибки на всех попытках

- Попытки шага 1 — schema, schema, schema
- Выполненные шаги — разбор остановлен
- Успех — False, LLM-вызовов — 3
- Ошибка — шаг 1: результат не прошел проверку после 3 попыток (не соответствует схеме (поля, типы, ограничения)): incident_type: Input should be 'brute_force', 'web_attack', 'malware', 'phishing', 'data_exfiltration', 'benign' or 'unknown'; confidence: Input should be less than or equal to 1; comment: Extra inputs are not permitted