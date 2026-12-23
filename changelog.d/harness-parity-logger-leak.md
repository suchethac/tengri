Fixed
- **Running a notebook in the harness-parity check no longer mutes tengri's cache logger.** The filter the spine notebooks install stayed on the process-wide logger, so `test_repair_reports_at_info_not_above` failed whenever it ran later in the same process (#4126).
