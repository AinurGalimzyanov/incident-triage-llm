# Сравнение режимов

Модель `deepseek/deepseek-v4.1-flash`, 16 кейсов, температура 0, до 2 повторов.
Время и токены на кейс включают повторы. Проценты считаются от всех кейсов.

Один запрос JSON Schema был повторён отдельно после временного ограничения OpenRouter. Время и токены отклонённого запроса исключены.

| Критерий | Prompt-only | JSON Schema |
|---|---|---|
| JSON корректен, 1-я попытка | 100% | 100% |
| Прошел Pydantic, 1-я попытка | 100% | 88% |
| Прошел Pydantic после retry | 100% | 100% |
| Повторных попыток всего | 0 | 2 |
| Среднее время, с | 3.1 | 4.7 |
| Токены на кейс: всего | 1843 | 2218 |
| Тип инцидента: accuracy | 100% | 100% |
| attack_succeeded: accuracy | 94% | 94% |

## Ошибки по кейсам

- Prompt-only, `edr_blocked_but_beacon` прошёл Pydantic. Тип malware, эталон malware. attack_succeeded=False, эталон [True, None].
- JSON Schema, `sqli_nginx_dump`, попытка 1 (schema) — reasoning: String should have at most 600 characters
- JSON Schema, `dns_tunnel_exfil`, попытка 1 (schema) — reasoning: String should have at most 600 characters
- JSON Schema, `edr_blocked_but_beacon` прошёл Pydantic. Тип malware, эталон malware. attack_succeeded=False, эталон [True, None].