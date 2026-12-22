Removed
- **The second Q_H route in `Prediction._ensure_lines` is deleted (Refs #3547).** It cached `log_q_h_total` and `q_h_total` for backends that carry a `_qh_table` (CloudyCB19 only; every other backend wrote NaN) and nothing in `src/` read them. The public `pred.ionizing.log_q_h` (`derived["log_nion"]`) is the one route.
