# CLAUDE.md

## inekf_mini 已定版 (v1.0)

inekf_mini 已定版。沒有使用者明確要求，不得修改、重構、改名、加功能或改註解。發現問題只回報，不要動手。

- 範圍：`inekf_mini/` 底下的核心函式庫 (`RobotState`、correction、propagation、lie_group 等)。
- `src/contact_aided/` 的 `ContactAidedInEKF` 是應用層範例，不屬於核心，也不安裝 / 匯出。
- 慣例、量測模型、驗證方式見 `README.md`；驗證用 `test_inekf_math`、`test_contact_aided_inekf` (Monte Carlo NEES)。
