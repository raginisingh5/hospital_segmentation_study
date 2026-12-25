import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
n_rows = 500_000
n_patients = 45_000

print("Generating 500,000 rows of Hyderabad hospital data...")

# 1. Core identifiers
patient_ids = np.random.randint(100001, 100001 + n_patients, size=n_rows)
hospitals = np.random.choice(
    ['Hyderabad Central Clinic', 'Banjara Hills Hospital', 'Secunderabad Health', 'Hitec City Medical'],
    size=n_rows, p=[0.30, 0.25, 0.25, 0.20]
)
departments = np.random.choice(
    ['General Medicine', 'Cardiology', 'Orthopedics', 'Pediatrics', 'Pathology', 'Gynecology'],
    size=n_rows, p=[0.30, 0.15, 0.15, 0.15, 0.15, 0.10]
)
visit_types = np.random.choice(
    ['OPD Visit', 'Admission', 'Lab Test'],
    size=n_rows, p=[0.55, 0.15, 0.30]
)

# 2. Dates across 2 years (2025 - 2026) for seasonality & migration analysis
start_date = pd.to_datetime('2025-01-01')
random_days = np.random.randint(0, 730, size=n_rows)
visit_dates = start_date + pd.to_timedelta(random_days, unit='D')

# 3. MESSY ISSUE 1: Free-text diagnoses instead of codes
diagnoses_raw = np.random.choice([
    'Type 2 Diabetes', 'T2DM', 'diabetes mellitus type ii', 'sugar problem',
    'Hypertension', 'high bp', 'HTN', 'blood pressure',
    'Viral Fever', 'fever/cold', 'Acute Viral URI',
    'Osteoarthritis', 'knee pain', 'joint pain',
    'Routine Lab Checkup', 'Annual Blood Test', 'Health Package'
], size=n_rows)

# 4. MESSY ISSUE 2: Age column with ~5% DOB strings mixed in
ages_numeric = np.random.randint(1, 90, size=n_rows).astype(str)
dob_mask = np.random.rand(n_rows) < 0.05
random_dob_years = np.random.randint(1940, 2020, size=dob_mask.sum())
random_dob_months = np.random.randint(1, 13, size=dob_mask.sum())
random_dob_days = np.random.randint(1, 29, size=dob_mask.sum())
dob_strings = [f"{y}-{m:02d}-{d:02d}" for y, m, d in zip(random_dob_years, random_dob_months, random_dob_days)]
ages_numeric[dob_mask] = dob_strings

# 5. Clinical metrics (ALOS, Readmission within 30 days, Bed Occupancy)
alos = np.where(visit_types == 'Admission', np.random.gamma(shape=2.0, scale=2.0, size=n_rows).round(1), 0.0)
readmitted_30d = np.where(visit_types == 'Admission', np.random.choice([0, 1], size=n_rows, p=[0.88, 0.12]), 0)
bed_occupancy_pct = np.where(visit_types == 'Admission', np.random.uniform(60, 98, size=n_rows).round(1), 0.0)

# 6. MESSY ISSUE 3: Billing amounts with ~15% having GST (18%) counted twice
base_bill = np.where(
    visit_types == 'Admission', np.random.lognormal(mean=10.2, sigma=0.7, size=n_rows),
    np.where(visit_types == 'OPD Visit', np.random.lognormal(mean=6.8, sigma=0.5, size=n_rows),
             np.random.lognormal(mean=7.2, sigma=0.4, size=n_rows))
).round(2)

gst_double_flag = np.random.rand(n_rows) < 0.15
billing_amount = np.where(gst_double_flag, base_bill * 1.18 * 1.18, base_bill * 1.18).round(2)

# Assemble DataFrame
df = pd.DataFrame({
    'record_id': [f"REC{i:07d}" for i in range(1, n_rows + 1)],
    'patient_id': patient_ids,
    'hospital': hospitals,
    'department': departments,
    'visit_type': visit_types,
    'visit_date': visit_dates,
    'age': ages_numeric,
    'diagnosis_raw': diagnoses_raw,
    'alos_days': alos,
    'bed_occupancy_pct': bed_occupancy_pct,
    'readmitted_30d': readmitted_30d,
    'billing_amount': billing_amount,
    'gst_double_counted_flag': gst_double_flag
})

# Save to CSV
df.to_csv('hospital_data_raw.csv', index=False)
print(f"Done! Saved {len(df):,} rows to 'hospital_data_raw.csv'.")
print(df.head())