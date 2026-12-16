# MMS Views schema survey — 2026-12-15

Dev app `meibook-web-dev` read the MMS Views API through the vendored read-only client.
Only field names and JSON types were captured; no row values, API keys or business records are
recorded here. Anchor: `as_of_date = 2026-12-08`.

## Views observed

| View | Fields (JSON type) | Join key |
|---|---|---|
| `machines` | `machine_id` str; `machine_type_id`, `machine_type_name` null; `is_type_inferred`, `is_in_catalog`, `is_active` str; `shift_count` int; `last_data_at` str | `machine_id` |
| `machine-current-state` | `machine_id` str; `state_code`, `state_name`, `start_at`, `end_at`, `seconds_in_state` null in sampled row | `machine_id` |
| `downtime` | `machine_id`, `start_at`, `end_at`, `error_name`, `resolve_basis` str; `duration_sec` int; `error_level`, `is_auto_wo` null | `machine_id` + time |
| `downtime-reason-daily` | `data_date`, `machine_id`, `error_name`, `resolve_basis` str; `total_minutes` float; `occurrence_count` int | `machine_id` + date |
| `output-shift` | `day_date`, `machine_id`, `shift_id`, `shift_name` str; `qty`, `ok_qty`, `ng_qty`, `ng_ratio` int | `machine_id`, date, shift |
| `oee-daily` | `data_date`, `machine_id` str; `availability_pct`, `quality_pct`, `output_qty` int; `performance_pct` null | `machine_id` + date |
| `availability-daily` | `data_date`, `machine_id` str; `sec_status_0..4`, `observed_sec`, `offline_sec`, `running_sec`, `availability_pct` int; `coverage_pct` float | `machine_id` + date |
| `monitor-points` | `command_code`, `label_vi`, `spec_min_text`, `spec_max_text`, `latest_value_text`, `latest_updated_at` str; nullable label/prefix/kind/unit/source/min; `spec_max_num` int; `latest_value_num` float | `command_code` |
| `monitor-latest` | `machine_id`, `command_code`, `label_vi`, `value_text`, `created_at`, `is_out_of_spec` str; `value_num` int | `machine_id`, `command_code` |
| `monitor-out-of-spec` | `data_date`, `machine_id`, `command_code`, `label_vi` str; `out_of_spec_count`, `min_value` int; `max_value` float | `machine_id`, `command_code`, date |
| `pm-tasks` | `task_id`, `machine_id`, `machine_type_id`, `status_code`, `status_name`, `plan_date`, `has_pr`, `is_overdue` str; `progress_pct` int; `interlock_at` null | `task_id`, `machine_id` |
| `pm-overdue` | `week_start_date`, `machine_id` str; `year_num`, `week_num`, `overdue_task_count` int | `machine_id` + week |
| `pm-completion-monthly` | `month`, `machine_id`, `basis` str; `done_ok`, `done_pending`, `done_ng`, `overdue`, `other`, `completion_ok_pct` int | `machine_id` + month |
| `work-orders` | `wo_code`, `machine_id`, `machine_type_id`, `status_code`, `request_at`, `is_overdue`, `is_locked`, `is_daily_report` str; status/deadline/panel nullable | `wo_code`, `machine_id` |
| `wo-daily-reports` | `wo_code`, `machine_id`, `status_code`, `request_at` str; status/deadline/confirm/cancel fields nullable | `wo_code`, `machine_id` |
| `material-usage` | `month`, `task_id`, `machine_id`, `material_id`, `material_name` str; `qty` int; `item_unit`, `unit` null | `task_id`, `machine_id`, `material_id` |

`monitor-points` failed without a filter, matching the vendored warning; a `command_code` filter worked.
`downtime` and `monitor-latest` needed specific machine filters to return a sample.

## Linkability

- **MMS internal:** `machine_id` joins machine status, downtime, output, OEE, availability, monitor,
  PM, work orders and material usage. `task_id`, `wo_code` and `command_code` are secondary keys.
- **MMS ↔ MES:** no shared Lot, product, route, process or line key was observed. The MES snapshot has
  `lot_id`, `product_id`, `route_id`, `process_id`, but no `machine_id`. Machine impact on Lots
  needs an approved machine → process mapping plus time windows, or a source event table.
- **MMS ↔ WMS:** `material_id` may be a candidate for WMS `item_code`; it is not verified. Units in
  `material-usage` were null in samples, so quantities must not be compared or summed.
- **MMS ↔ HR:** no department or employee key was present in sampled rows; confirmation and cancel
  person fields were null.
- **MES ↔ WMS:** `production_lot_id` is the production reference. `item_lot_id` is a material
  lot and must not be substituted. Do not use the MES product code as a warehouse item code.

## Dev snapshot checks — 2026-12-16

Distinct, case-sensitive string intersections, not foreign keys. The MES counts use the filtered
views; WMS inventory uses `v_wms_current_balance_by_process_item`. MMS material codes are the union
of the October and November 2026 usage views, not the entire master. Machine comparison is scoped
to the 418 IDs observed on the first page (limit 500). No record values are included.

| Left (distinct) | Right (distinct) | Common codes |
|---|---|---:|
| MES lot_id (1,096) | WMS detail production_lot_id (26) | 10 |
| MES product_id (142) | WMS current item_code (3,280) | 0 |
| MES process_id (104) | WMS current process_id (85) | 0 |
| MMS material_id (17) | WMS current item_code (3,280) | 11 |
| MMS material_id (17) | MES product_id (142) | 0 |
| MMS machine_id (418) | MES process_id (104) | 0 |
| MMS machine_id (418) | WMS current process_id (85) | 0 |

Of 28 WMS detail rows carrying a production lot, 11 matched those 10 MES lots. None of the 11
WMS detail product IDs equalled the MES product of the corresponding lot. All 11 detail rows had
a matching header via `trans_id`, giving **two** distinct header item codes; both appeared in the
current balance view. These counts describe this snapshot only, not a guaranteed match rate.

## How Work uses the links

1. For a single explicit MES Lot and a WMS inventory question, validate the Lot against the MES
   view. Find WMS raw details by `production_lot_id`, join headers by `trans_id`, and query current
   stock by each distinct header `item_code` (up to four per plan, partial if truncated). No usable
   reference means **cannot reconcile**, not zero. The raw log does not establish a completed
   transaction, consumption, or inventory reserved for the Lot. Stock is per material and process.
2. `lookup_work_links(key="material_id", value=..., month="YYYY-MM")` checks the exact ID in
   MMS usage for that month and in WMS current balances. A match is provisional, not a verified
   unit conversion. The first 100 filtered MMS rows are sampled; a truncated negative is inconclusive.
   Employee permissions apply to cross-system checks; standalone guest MMS access is unchanged.
3. Machine state can be read independently using a user-specified machine. Do not derive a machine
   from a Lot or from a material-code coincidence. A machine/process mapping and time windows are
   still required. Ask data owners for a material master and unit dictionary before comparing quantities.
