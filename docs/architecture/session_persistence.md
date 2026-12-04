# Сессии и каноническое runtime-хранение

## Цель

`Session` — самодостаточная, возобновляемая и копируемая капсула рабочего состояния для внешнего контекста: защиты, обсуждения, эксперимента или обычной работы. Загрузка сессии должна восстанавливать уже введённые данные, промежуточный аналитический pipeline и созданные экспортные артефакты без обязательного повторного ввода или пересчёта.

Каноническое mutable runtime-хранилище — `data/generated/runtime.sqlite3`. JSON остаётся для fixture/interchange и однократного импорта старого `runtime_entities.json`.

## State graph

| Класс состояния | Что относится | Хранение |
|---|---|---|
| Global persistent | переиспользуемые ПО/ТО/расходы/`solution_components` и прочие runtime entities | `global_state` в SQLite |
| Session-owned | deep-copy entities, workflow position, candidate pools, параметры и результаты | `sessions.state_json` |
| Derived/computed | GA, AHP, Pareto, Hybrid, electricity, NPV и их provenance/validity | versioned JSON payload активной Session |
| Export artifacts | CSV/JSON/Markdown/HTML и другие уже созданные результаты | immutable BLOB + metadata в `export_artifacts` |
| Cache/projection | `ScopedCandidatePoolService`, catalog staging SQLite read-model | восстанавливаемая RAM/read-model, не source of truth |
| Preferences | тема, плотность, прочие UI settings | отдельные global settings; не Session |
| Secrets/environment | env, ключи, ОС-зависимые пути | никогда не сериализуются в Session |

Nested domain state намеренно не пере-нормализован: SQLite хранит relational core (identity, relations, revisions, export metadata) и versioned JSON payload с состоянием сессии. Pickle не используется.

## Изоляция

Глобальные сохранённые данные и жизненный цикл сессий разделены:

```text
create/import Session = deep snapshot(global/current data)
mutate(global) != mutate(existing sessions)
mutate(session) != mutate(global)
fork(S1) -> S2; future(S1) independent from future(S2)
```

Обратная синхронизация выполняется только явной операцией. Дублирование сессии копирует и state, и историю экспортных артефактов в новые строки с собственными identity.

## Revision / validity

У Session есть `revision` и `input_revision`.

- любое meaningful сохранение увеличивает `revision`;
- изменение исходных entities увеличивает `input_revision`;
- derived state хранит `validity`, `input_revision`, `produced_from_session_revision`, `parameters`, `provenance`, `produced_at`;
- изменение входов переводит существующие зависимые результаты в `stale`, но не удаляет их;
- UI и новый экспорт читают только `current` результаты.

Так сохраняется воспроизводимость старого результата, но устаревший расчёт не выдаётся за актуальный.

## Partial pipeline и restart

Сессия сохраняет не только итоговый Hybrid/DecisionReport, но и промежуточные стадии: scoped GA result, candidate pool, AHP/Pareto/Hybrid, energy profile/result, NPV basis/input/result и workflow position. RAM-кэш candidate pool восстанавливается из SQLite после запуска и переключения Session.

Следствие: сценарий `Data -> GA -> AHP -> закрыть приложение -> открыть Session -> продолжить` не требует повторного GA.

## Экспорт

Экспорт — immutable session-owned artifact. Для каждого файла SQLite хранит:

- type/kind и format;
- имя и время;
- revision Session на момент создания;
- SHA-256 payload;
- metadata/provenance;
- полный BLOB payload.

`data/generated/reports/<session-id>/` — только материализация. Если файл удалён, его можно восстановить из БД без исходного пути. Старые exports не меняются при дальнейшем редактировании Session.

## Legacy migration

При первом запуске с существующим `data/generated/runtime_entities.json`:

1. файл читается как legacy source;
2. entities атомарно импортируются в `global_state` и отдельную мигрированную Session;
3. hash/path записываются в `legacy_imports`;
4. тот же source больше не импортируется повторно;
5. приложение больше не пишет runtime JSON.

Исходный файл не удаляется автоматически и остаётся резервным legacy/interchange артефактом.

## Writable runtime root

Путь SQLite строится от существующего `writable_runtime_root()`. Поэтому source checkout и packaged/frozen запуск используют один контракт: writable runtime state не пытается записываться в read-only resource root.

## UX boundary

`QtAppPresenter` является session-context boundary. Экраны не ветвятся по Session ID: они получают активные entities/results через presenter/repository. Диалог «Сессии» предоставляет create/open/switch/rename/duplicate/delete, паспорт, историю активной сессии, контрольные снимки и переносимый экспорт/импорт. Заголовок окна показывает активную Session.

## P01: паспорт, история и резервирование

- Паспорт хранится в `sessions.state_json.project_passport`: организация, бюджет (₽), целевые рабочие места, комментарий. Название — существующее поле `sessions.name`; редактирование паспорта и имени атомарно. Бюджет и число мест пока справочные, не подменяют настройки оптимизации или риск-модели. В старых сессиях отсутствующие поля имеют пустые/нулевые значения.
- `session_history` хранит до 40 последних операций на сессию (before/after полного состояния и имени). Undo/Redo доступны после перезапуска, новая правка после Undo отбрасывает ветку Redo. `session_events` — отдельный журнал до 200 событий на сессию, сохраняющий сведения об отменённых правках, расчётах, создании снимков, экспорте и жизненном цикле. Это не бессрочный аудит.
- Изменение entities помечает зависимые результаты stale; Undo/Redo восстанавливает согласованный снимок inputs/results/validity, сохраняя исходные provenance и монотонность revision/input_revision. Навигация не отменяется; уже созданные экспортные артефакты не переписываются. Безусловно неизменившееся сохранение не образует шаг истории. Настройки «Планов» сохраняются одной операцией. Остальные операции имеют гранулярность транзакций сохранения (не нажатий клавиш).
- Дублирование, импорт и восстановление создают независимую сессию с новой историей. Глобальные данные, каталог staging и UI preferences не входят в Undo/Redo активной сессии.
- `session_checkpoints` и `checkpoint_exports` сохраняют состояние, имя, ревизии и BLOB экспортов независимо от существования исходной сессии. Автоматический снимок создаётся в той же транзакции перед удалением сессии, массовой заменой entities (в том числе демо/импортом) и resync из global. Хранятся последние 20 автоматических снимков на базу; ручные не вытесняются автоматически. Восстановление создаёт новую сессию, не перезаписывает существующую. История Undo и событий исходной сессии не копируется.
- Экспорт JSON/ZIP сохраняет переносимое состояние с паспортом, но не BLOB/историю/снимки. Для полной внешней копии в «Сессии → Снимки… → Копия базы…» используется `sqlite3.Connection.backup`, включая WAL, с integrity_check и атомарной заменой файла назначения. Такая копия включает все таблицы и позволяет восстановить базу целиком: закрыть приложение, сохранить текущий `runtime.sqlite3` и связанные `-wal`/`-shm`/`-journal` отдельно, поместить выбранную копию как `runtime.sqlite3` в writable runtime root (не оставлять sidecars от другой базы), затем открыть приложение. Не включает отдельные файлы каталога, настройки и внешние материалы.
- Миграция SQLite v1→v2 аддитивна: четыре новые таблицы и индексы, без изменения старых строк. Перед миграцией существующей v1 создаётся отдельный файл `runtime.pre-v2-<id>.sqlite3` рядом с базой. Старое приложение не откроет v2; для возврата к нему нужно использовать v1-копию. Не удалять её до проверки пользовательских сессий.
- Qt: «Ещё → История проекта» либо «Сессии → История…»; глобальные команды Ctrl+Alt+Z / Ctrl+Alt+Y не конфликтуют с локальным Ctrl+Z в редакторе текста. Перед навигацией, сменой сессии, Undo/Redo и закрытием сохраняются ожидающие автоматического пересчёта поля текущего экрана; при смене состояния session-owned экраны пересоздаются. Снимки и паспорт доступны из диалога «Сессии».


## P04: пространственный план

`spatial_plan` — опциональный versioned payload состояния сессии. Отсутствие ключа означает отсутствие сохранённого пространственного плана, а не пустой сохранённый чертёж. Транзакционное сохранение через RoomsPresenter использует историю и снимки P01; миграция SQLite не требуется. Старый `rooms_settings` остаётся отдельной количественной оценкой до P05. Подробнее: [пространственное ядро](spatial_plan.md).
