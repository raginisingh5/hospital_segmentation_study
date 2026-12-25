# Hospital Segmentation Study

Patient segmentation, clinical KPI profiling, and retention strategy analysis for a fictional network of four community clinics in Hyderabad (**Hyderabad Central Clinic**, **Banjara Hills Hospital**, **Secunderabad Health**, and **Hitec City Medical**) across **500,000 anonymized records** (2025–2026), rolled up to **44,999 unique patients** and **₹362.65 Crore** in cleaned net revenue.

Built as the capstone project for the **YuvaIntern Data Analyst Internship in Hyderabad** (23-Dec-2026 to 17-Feb-2027).

## Repository Contents

| File | Description |
| --- | --- |
| `01_generate_data.py` | Generates the synthetic 500,000-row clinic dataset with realistic data-quality flaws (OPD visits, lab tests, and inpatient admissions). |
| `02_data_cleaning_and_features.py` | Standardizes free-text diagnoses to ICD-10-style codes, parses DOB strings from the age column (25,099 rows), removes double-counted 18% GST (75,150 rows), and builds 44,999 patient profiles. |
| `03_segmentation_and_charts.py` | Computes RFM scores, runs K-Means clustering (`k = 2` to `6`), evaluates Elbow inertia and Silhouette scores, and builds the 2025 → 2026 migration matrix. |
| `segment_profile_table.csv` | Final numerical summary table across all four K-Means segments. |
| `elbow_and_silhouette.png` | Elbow Method (inertia) and Silhouette Score evaluation across `k = 2` to `6`. |
| `segment_migration_chart.png` | Year-over-year spend-tier transition heatmap comparing 2025 vs. 2026. |
| `eda_distributions.png` | 4-panel EDA chart showing Recency, Frequency, raw Monetary Value, and `log1p`-transformed Monetary Value. |
| `segment_share_comparison.png` | Comparison of patient base share (%) vs. revenue contribution (%) against the 5% minimum segment threshold. |

## Data Cleaning & Feature Engineering

- **Diagnosis standardization:** Mapped free-text entries (e.g., `high bp`, `HTN`, `sugar problem`) into standardized codes (`E11`, `I10`, `J06.9`, `M19.9`, `Z00.0`).
- **Age recovery:** Parsed `YYYY-MM-DD` DOB values against visit dates to calculate numeric ages, clipped to `[0, 105]`, and imputed missing values with the median.
- **GST correction:** Divided billing amounts by `1.18` on flagged records where 18% GST had been double-counted.
- **Skew & scaling:** Applied `log1p` transforms to skewed monetary and frequency features, followed by z-score standardization before clustering.

## Model Selection: K-Means (`k = 4`) vs. RFM Scoring

Rule-based RFM quartile scoring only captures recency, frequency, and spend, missing inpatient acuity. **K-Means (`k = 4`)** was selected because:
- Inertia drops sharply to `k = 4` (~4,020) before flattening.
- Silhouette scores peak around `k = 4` (~0.271) and `k = 5` (~0.272), dipping at `k = 3` (~0.238) and `k = 6` (~0.234).
- It isolates **High-Value Inpatients** (`10.01%` 30-day readmission rate) from **Frequent Care Seekers** (`0.05%` readmission rate).

## Segment Profile Summary (`segment_profile_table.csv`)

| Segment Name | Patients | % Base | Revenue (₹ Cr) | % Rev | Avg Recency | Avg Freq | Avg Spend (₹) | Avg ALOS | Bed Occ | Readmit % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequent Care Seekers | 21,826 | 48.50% | 222.23 | 61.28% | 45.61d | 12.29 | 1,01,818 | 4.29d | 79.02% | 0.05% |
| High-Value Inpatients | 7,768 | 17.26% | 91.20 | 25.15% | 57.83d | 11.81 | 1,17,402 | 4.03d | 79.08% | 10.01% |
| Standard OPD Patients | 4,927 | 10.95% | 29.02 | 8.00% | 200.13d | 8.22 | 58,902 | 3.10d | 64.35% | 0.37% |
| Low-Value / One-Time | 10,478 | 23.28% | 20.20 | 5.57% | 54.97d | 9.49 | 19,277 | 0.49d | 20.61% | 0.00% |

**Success criteria check:** Every segment is well above the **5%** minimum base threshold (smallest is **10.95%**), and segments separate clearly across spend, ALOS, bed occupancy, recency, and 30-day readmission rate.

## Recommended Actions

1. **Frequent Care Seekers (61.28% revenue):** Bundle annual chronic-care monitoring packages (Type 2 Diabetes & Hypertension).
2. **High-Value Inpatients (10.01% readmission):** Assign post-discharge care coordinators for 7-day and 21-day follow-ups and medication checks.
3. **Standard OPD Patients (200.13d avg recency):** Automate SMS/WhatsApp reminders for preventive checkups and lab panels.
4. **Low-Value / One-Time (23.28% base):** Offer low-cost follow-up lab discounts (e.g., 15% off within 60 days) to encourage repeat OPD visits.

## 2025 → 2026 Segment Stability

Cross-tabulating annual spend tiers shows roughly **24.4%–25.1%** same-tier retention along the diagonal and **~75%** cross-tier migration—expected for random synthetic sampling, and a useful quarterly watchlist metric in live hospital operations.

## How to Run

```bash
python 01_generate_data.py
python 02_data_cleaning_and_features.py
python 03_segmentation_and_charts.py
