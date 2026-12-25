import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading patient features...")
df = pd.read_csv('patient_features.csv')

# ---------------------------------------------------------
# 1. HANDLE SKEW (LOG TRANSFORM) & SCALE FEATURES (Pure NumPy)
# ---------------------------------------------------------
model_cols = ['recency_days', 'frequency', 'monetary_value', 'avg_alos', 'readmission_rate']
df_model = df[model_cols].copy()

df_model['monetary_value'] = np.log1p(df_model['monetary_value'].clip(lower=0))
df_model['frequency'] = np.log1p(df_model['frequency'].clip(lower=0))

X = df_model.values.astype(float)
X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)

# Pure NumPy K-Means function (bypasses blocked sklearn DLL)
def kmeans_numpy(X, k, max_iters=100, seed=42):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), size=k, replace=False)]
    for _ in range(max_iters):
        # Compute Euclidean distance to each centroid
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.array([
            X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i]
            for i in range(k)
        ])
        if np.allclose(centroids, new_centroids, atol=1e-4):
            break
        centroids = new_centroids
    inertia = np.sum((X - centroids[labels]) ** 2)
    return labels, centroids, inertia

def silhouette_score_numpy(X, labels):
    unique_labels = np.unique(labels)
    dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    scores = []
    for i in range(len(X)):
        same = (labels == labels[i])
        same[i] = False
        a = dists[i, same].mean() if np.any(same) else 0.0
        b = min(dists[i, labels == lbl].mean() for lbl in unique_labels if lbl != labels[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))

# ---------------------------------------------------------
# 2. METHOD 1: RFM-STYLE SCORING
# ---------------------------------------------------------
df['R_score'] = pd.qcut(df['recency_days'].rank(method='first'), 4, labels=[4, 3, 2, 1]).astype(int)
df['F_score'] = pd.qcut(df['frequency'].rank(method='first'), 4, labels=[1, 2, 3, 4]).astype(int)
df['M_score'] = pd.qcut(df['monetary_value'].rank(method='first'), 4, labels=[1, 2, 3, 4]).astype(int)
df['RFM_total'] = df['R_score'] + df['F_score'] + df['M_score']

def rfm_label(score):
    if score >= 10:
        return 'High-Value Regulars'
    elif score >= 8:
        return 'Loyal Moderate Spend'
    elif score >= 6:
        return 'Occasional Visitors'
    else:
        return 'Low-Engagement / At-Risk'

df['rfm_segment'] = df['RFM_total'].apply(rfm_label)
print("\nRFM Segment Distribution (%):")
print((df['rfm_segment'].value_counts(normalize=True) * 100).round(2))

# ---------------------------------------------------------
# 3. METHOD 2: K-MEANS CLUSTERING (ELBOW & SILHOUETTE)
# ---------------------------------------------------------
sample_idx = np.random.default_rng(42).choice(len(X_scaled), size=1500, replace=False)
X_sample = X_scaled[sample_idx]

inertias = []
sil_scores = []
k_range = range(2, 7)

print("\nEvaluating K-Means (k=2 to 6)...")
for k in k_range:
    labels, _, inertia = kmeans_numpy(X_sample, k)
    sil = silhouette_score_numpy(X_sample, labels)
    inertias.append(inertia)
    sil_scores.append(sil)
    print(f"  k={k}: Inertia={inertia:,.0f}, Silhouette Score={sil:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(k_range), inertias, marker='o')
axes[0].set_title('Elbow Method (Inertia)')
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('Inertia')

axes[1].plot(list(k_range), sil_scores, marker='o', color='green')
axes[1].set_title('Silhouette Score by k')
axes[1].set_xlabel('Number of Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
plt.tight_layout()
plt.savefig('elbow_and_silhouette.png', dpi=150)
plt.close()
print("Saved 'elbow_and_silhouette.png'.")

# Fit final K-Means with k=4 on full dataset
best_k = 4
labels_full, _, _ = kmeans_numpy(X_scaled, best_k)
df['cluster'] = labels_full

cluster_order = df.groupby('cluster')['monetary_value'].mean().sort_values(ascending=False).index
name_map = {
    cluster_order[0]: 'High-Value Inpatients',
    cluster_order[1]: 'Frequent Care Seekers',
    cluster_order[2]: 'Standard OPD Patients',
    cluster_order[3]: 'Low-Value / One-Time'
}
df['kmeans_segment'] = df['cluster'].map(name_map)

# ---------------------------------------------------------
# 4. SEGMENT PROFILE TABLE
# ---------------------------------------------------------
total_revenue = df['monetary_value'].sum()
profile = df.groupby('kmeans_segment').agg(
    patients=('patient_id', 'count'),
    pct_base=('patient_id', lambda x: round(len(x) / len(df) * 100, 2)),
    total_revenue=('monetary_value', 'sum'),
    pct_revenue=('monetary_value', lambda x: round(x.sum() / total_revenue * 100, 2)),
    avg_recency_days=('recency_days', 'mean'),
    avg_frequency=('frequency', 'mean'),
    avg_spend=('monetary_value', 'mean'),
    avg_alos=('avg_alos', 'mean'),
    avg_bed_occupancy=('avg_bed_occupancy', 'mean'),
    readmission_rate_pct=('readmission_rate', lambda x: round(x.mean() * 100, 2))
).round(2).sort_values('total_revenue', ascending=False)

profile.to_csv('segment_profile_table.csv')
print("\n=== K-Means Segment Profile Table ===")
print(profile[['patients', 'pct_base', 'pct_revenue', 'avg_spend', 'avg_alos', 'readmission_rate_pct']])

# ---------------------------------------------------------
# 5. STRETCH REQUIREMENT: SEGMENT MIGRATION (2025 vs 2026)
# ---------------------------------------------------------
df['seg_2025'] = pd.qcut(df['spend_2025'].rank(method='first'), 4,
                         labels=['Low-Value', 'Standard', 'Frequent', 'High-Value'])
df['seg_2026'] = pd.qcut(df['spend_2026'].rank(method='first'), 4,
                         labels=['Low-Value', 'Standard', 'Frequent', 'High-Value'])

migration = pd.crosstab(df['seg_2025'], df['seg_2026'], normalize='index') * 100
stayed_pct = (df['seg_2025'] == df['seg_2026']).mean() * 100
print(f"\nSegment Stability (2025 -> 2026): {stayed_pct:.1f}% stayed in the same tier; {100 - stayed_pct:.1f}% migrated.")

plt.figure(figsize=(8, 6))
sns.heatmap(migration, annot=True, fmt='.1f', cmap='Blues', cbar_kws={'label': '% of 2025 Segment'})
plt.title('Segment Migration Matrix (2025 vs 2026)')
plt.xlabel('2026 Segment')
plt.ylabel('2025 Segment')
plt.tight_layout()
plt.savefig('segment_migration_chart.png', dpi=150)
plt.close()
print("Saved 'segment_migration_chart.png'.")

df.to_csv('patient_segments_final.csv', index=False)
print("\nDone! All charts and tables saved.")