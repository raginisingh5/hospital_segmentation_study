import pandas as pd
import numpy as np

print("Loading raw data...")
df = pd.read_csv('hospital_data_raw.csv')
df['visit_date'] = pd.to_datetime(df['visit_date'])
print(f"Loaded {len(df):,} rows.")

# ---------------------------------------------------------
# 1. FIX ISSUE 1: Standardize free-text diagnoses to codes
# ---------------------------------------------------------
diagnosis_map = {
    'Type 2 Diabetes': 'E11', 'T2DM': 'E11', 'diabetes mellitus type ii': 'E11', 'sugar problem': 'E11',
    'Hypertension': 'I10', 'high bp': 'I10', 'HTN': 'I10', 'blood pressure': 'I10',
    'Viral Fever': 'J06.9', 'fever/cold': 'J06.9', 'Acute Viral URI': 'J06.9',
    'Osteoarthritis': 'M19.9', 'knee pain': 'M19.9', 'joint pain': 'M19.9',
    'Routine Lab Checkup': 'Z00.0', 'Annual Blood Test': 'Z00.0', 'Health Package': 'Z00.0'
}
df['diagnosis_code'] = df['diagnosis_raw'].map(diagnosis_map).fillna('OTHER')
print("✓ Standardized free-text diagnoses into ICD-10 style codes.")

# ---------------------------------------------------------
# 2. FIX ISSUE 2: Convert DOB strings in 'age' to numeric age
# ---------------------------------------------------------
def clean_age(val, visit_date):
    try:
        return float(val)
    except ValueError:
        dob = pd.to_datetime(val, errors='coerce')
        if pd.isna(dob):
            return np.nan
        return round((visit_date - dob).days / 365.25)

# Vectorized approach for speed on 500k rows
age_numeric = pd.to_numeric(df['age'], errors='coerce')
dob_mask = age_numeric.isna()
dob_dates = pd.to_datetime(df.loc[dob_mask, 'age'], errors='coerce')
calculated_age = ((df.loc[dob_mask, 'visit_date'] - dob_dates).dt.days / 365.25).round()
age_numeric.loc[dob_mask] = calculated_age

# Fill any out-of-range/missing ages with median
age_numeric = age_numeric.clip(lower=0, upper=105)
df['age_clean'] = age_numeric.fillna(age_numeric.median()).astype(int)
print(f"✓ Fixed {dob_mask.sum():,} DOB entries inside the age column.")

# ---------------------------------------------------------
# 3. FIX ISSUE 3: Correct double-counted GST (18% applied twice)
# ---------------------------------------------------------
df['billing_clean'] = np.where(
    df['gst_double_counted_flag'],
    (df['billing_amount'] / 1.18).round(2),
    df['billing_amount']
)
print(f"✓ Corrected {df['gst_double_counted_flag'].sum():,} double-taxed billing records.")

# Save cleaned row-level dataset
df.to_csv('hospital_data_clean.csv', index=False)
print("Saved 'hospital_data_clean.csv'.")

# ---------------------------------------------------------
# 4. ENGINEER BEHAVIOURAL FEATURES PER PATIENT
# ---------------------------------------------------------
print("Engineering patient-level features (RFM, Growth, Seasonality, KPIs)...")
snapshot_date = df['visit_date'].max() + pd.Timedelta(days=1)
mid_date = pd.to_datetime('2026-01-01')

# Period-level spend for Growth calculation (2026 vs 2025)
spend_2025 = df[df['visit_date'] < mid_date].groupby('patient_id')['billing_clean'].sum()
spend_2026 = df[df['visit_date'] >= mid_date].groupby('patient_id')['billing_clean'].sum()

# Peak season flag (Monsoon/Winter: Jul–Dec often has higher fever/URI visits)
df['is_h2'] = df['visit_date'].dt.month >= 7

# Aggregate per patient
features = df.groupby('patient_id').agg(
    recency_days=('visit_date', lambda x: (snapshot_date - x.max()).days),
    frequency=('record_id', 'count'),
    monetary_value=('billing_clean', 'sum'),
    avg_bill=('billing_clean', 'mean'),
    avg_alos=('alos_days', lambda x: x[x > 0].mean() if (x > 0).any() else 0.0),
    avg_bed_occupancy=('bed_occupancy_pct', lambda x: x[x > 0].mean() if (x > 0).any() else 0.0),
    readmission_rate=('readmitted_30d', 'mean'),
    seasonality_h2_share=('is_h2', 'mean'),
    primary_hospital=('hospital', lambda x: x.mode()[0])
).reset_index()

# Add Growth (2026 spend - 2025 spend) / (2025 spend + 1)
features['spend_2025'] = features['patient_id'].map(spend_2025).fillna(0)
features['spend_2026'] = features['patient_id'].map(spend_2026).fillna(0)
features['revenue_growth'] = ((features['spend_2026'] - features['spend_2025']) / (features['spend_2025'] + 100)).round(3)

features.to_csv('patient_features.csv', index=False)
print(f"Done! Saved {len(features):,} patient profiles to 'patient_features.csv'.")
print(features.head())