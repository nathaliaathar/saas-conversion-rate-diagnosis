# Data dictionary

Source file: `data/opportunities.csv`. **Created with ChatGPT.** It is not a real company's CRM export. 36,000 synthetic B2B opportunities, one row each, with created dates from 2025-01-01 to 2026-06-30. 28 columns. `competitor` is empty when there was no competitor (15,096 rows), and `loss_reason` is empty for every won deal (11,179 rows).

The rules behind the file are realistic (SMB converts above Enterprise, Partner above Outbound), and one change is hidden in 2026-Q2. The notebooks are not told what it is.

The diagnosis uses `converted`, the final outcome. The score does not. It predicts a win within 90 days of `created_date`, and it is fit only on deals whose 90-day window closed before 1 January 2026. `close_date` and `sales_cycle_days` are how that label is built. They are not model features.

**When is it known?** Creation means the column exists when the opportunity is opened, so a model may use it. During means it is filled in while the deal runs. Outcome means it is written when the deal closes.

| Column name | Description | Data type | When is it known? |
|---|---|---|---|
| `opportunity_id` | Unique opportunity id, `OPP-00001` to `OPP-36000` | Text (ID) | Creation |
| `created_date` | Date the opportunity was opened | Date | Creation |
| `quarter` | Quarter of `created_date`, for example `2026-Q2` | Categorical | Creation |
| `converted` | 1 if the deal closed won, 0 otherwise. The target | Binary | Outcome |
| `region` | `North America`, `EMEA`, `APAC` | Categorical | Creation |
| `territory` | 11 territories inside the regions, for example `DACH` | Categorical | Creation |
| `segment` | `SMB`, `Mid-Market`, `Enterprise` | Categorical | Creation |
| `channel` | `Inbound`, `Outbound`, `Partner`, `Product-Led` | Categorical | Creation |
| `source` | Source inside the channel, for example `Cold Outreach` | Categorical | Creation |
| `product` | `Analytics Cloud`, `Workflow Suite`, `Data Platform` | Categorical | Creation |
| `industry` | Five industries | Categorical | Creation |
| `sdr` | Sales development rep who sourced the deal, 18 names | Categorical | Creation |
| `acv` | Annual contract value in dollars, 4,000 to 250,000 | Numeric | Creation |
| `employee_count` | Customer headcount | Numeric | Creation |
| `company_size` | `Small`, `Medium`, `Large`. Repeats `segment` exactly | Categorical | Creation |
| `sales_rep` | Account executive on the deal | Categorical | During |
| `manager` | Sales manager | Categorical | During |
| `number_of_meetings` | Meetings held | Numeric | During |
| `number_of_contacts` | Contacts involved | Numeric | During |
| `demo_completed` | 1 if a demo happened | Binary | During |
| `trial_started` | 1 if a trial started | Binary | During |
| `discount_percentage` | Discount offered, in percent | Numeric | During |
| `competitor` | Competitor in the deal, if any | Categorical | During |
| `initial_stage` | Always `Discovery` | Categorical | Creation |
| `final_stage` | Last stage reached, including `Closed Won` | Categorical | Outcome |
| `close_date` | Date the deal closed | Date | Outcome |
| `sales_cycle_days` | Days from creation to close | Numeric | Outcome |
| `loss_reason` | Why a lost deal was lost | Categorical | Outcome |
