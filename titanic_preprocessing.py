# ============================================================
#  Task 1: Data Cleaning & Preprocessing — Titanic Dataset
#  AI & ML Internship | ElevateLabs
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.dpi'] = 120

# ─────────────────────────────────────────────────────────────
# STEP 1 ─ Load & Explore Dataset
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading & Exploring the Dataset")
print("=" * 60)

df = pd.read_csv('titanic.csv')

print(f"\nShape: {df.shape}  ({df.shape[0]} rows × {df.shape[1]} columns)\n")
print("First 5 rows:")
print(df.head())

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Value Summary ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0])

print("\n--- Basic Statistics ---")
print(df.describe())

# ─────────────────────────────────────────────────────────────
# STEP 2 ─ Handle Missing Values
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Handling Missing Values")
print("=" * 60)

# Age  → fill with median (robust to outliers)
age_median = df['Age'].median()
df['Age'].fillna(age_median, inplace=True)
print(f"  Age   : filled {missing['Age']} nulls with median = {age_median}")

# Embarked → fill with mode (most frequent port)
embarked_mode = df['Embarked'].mode()[0]
df['Embarked'].fillna(embarked_mode, inplace=True)
print(f"  Embarked: filled {missing['Embarked']} nulls with mode = '{embarked_mode}'")

# Cabin → too many nulls (77 %) — drop the column
df.drop(columns=['Cabin'], inplace=True)
print(f"  Cabin : dropped (77 % missing — not useful)")

# Drop remaining nulls (if any)
df.dropna(inplace=True)

print(f"\nMissing values remaining: {df.isnull().sum().sum()}")
print(f"Dataset shape after cleaning: {df.shape}")

# ─────────────────────────────────────────────────────────────
# STEP 3 ─ Drop Irrelevant / High-Cardinality Columns
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Dropping Irrelevant Columns")
print("=" * 60)

df.drop(columns=['PassengerId', 'Name', 'Ticket'], inplace=True)
print("  Dropped: PassengerId, Name, Ticket (identifiers, not features)")
print(f"  Remaining columns: {df.columns.tolist()}")

# ─────────────────────────────────────────────────────────────
# STEP 4 ─ Encode Categorical Features
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Encoding Categorical Features")
print("=" * 60)

# Sex → Label Encoding (binary: male=1, female=0)
le = LabelEncoder()
df['Sex_encoded'] = le.fit_transform(df['Sex'])
print(f"  Sex → Label Encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Embarked → One-Hot Encoding (3 categories: C, Q, S)
embarked_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked', drop_first=True)
df = pd.concat([df, embarked_dummies], axis=1)
print(f"  Embarked → One-Hot Encoded: columns added = {embarked_dummies.columns.tolist()}")

# Drop original categorical columns
df.drop(columns=['Sex', 'Embarked'], inplace=True)
print(f"\n  Final columns: {df.columns.tolist()}")
print(df.head())

# ─────────────────────────────────────────────────────────────
# STEP 5 ─ Visualise Outliers with Boxplots
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Visualising Outliers (Before Removal)")
print("=" * 60)

numerical_cols = ['Age', 'Fare', 'SibSp', 'Parch']

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Boxplots — Outlier Detection (Before Removal)', fontsize=15, fontweight='bold')

for ax, col in zip(axes.flatten(), numerical_cols):
    sns.boxplot(y=df[col], ax=ax, color='steelblue')
    ax.set_title(col)

plt.tight_layout()
plt.savefig('boxplots_before.png', bbox_inches='tight')
plt.close()
print("  Saved: boxplots_before.png")

# ─────────────────────────────────────────────────────────────
# STEP 6 ─ Remove Outliers using IQR
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Removing Outliers (IQR Method)")
print("=" * 60)

shape_before = df.shape[0]

for col in ['Fare', 'Age']:          # targeting the two with heavy skew
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    removed = df[(df[col] < lower) | (df[col] > upper)].shape[0]
    df = df[(df[col] >= lower) & (df[col] <= upper)]
    print(f"  {col}: Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f} → removed {removed} outliers")

print(f"\n  Rows before: {shape_before}  |  Rows after: {df.shape[0]}")

# Boxplots AFTER removal
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Boxplots — After Outlier Removal', fontsize=15, fontweight='bold')

for ax, col in zip(axes.flatten(), numerical_cols):
    sns.boxplot(y=df[col], ax=ax, color='mediumseagreen')
    ax.set_title(col)

plt.tight_layout()
plt.savefig('boxplots_after.png', bbox_inches='tight')
plt.close()
print("  Saved: boxplots_after.png")

# ─────────────────────────────────────────────────────────────
# STEP 7 ─ Feature Scaling
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: Feature Scaling")
print("=" * 60)

scale_cols = ['Age', 'Fare', 'SibSp', 'Parch']

# Standardization (Z-score) — zero mean, unit variance
std_scaler = StandardScaler()
df_standardized = df.copy()
df_standardized[scale_cols] = std_scaler.fit_transform(df[scale_cols])
print("  StandardScaler applied (Z-score):")
print(df_standardized[scale_cols].describe().loc[['mean', 'std']].round(3))

# Normalization (Min-Max) — range [0, 1]
mm_scaler = MinMaxScaler()
df_normalized = df.copy()
df_normalized[scale_cols] = mm_scaler.fit_transform(df[scale_cols])
print("\n  MinMaxScaler applied (Normalization):")
print(df_normalized[scale_cols].describe().loc[['min', 'max']].round(3))

# ─────────────────────────────────────────────────────────────
# STEP 8 ─ Correlation Heatmap
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: Correlation Heatmap")
print("=" * 60)

numeric_df = df_standardized.select_dtypes(include=[np.number])

plt.figure(figsize=(10, 7))
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, square=True)
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("  Saved: correlation_heatmap.png")

# ─────────────────────────────────────────────────────────────
# STEP 9 ─ Save Cleaned Dataset
# ─────────────────────────────────────────────────────────────
df_standardized.to_csv('titanic_cleaned.csv', index=False)
print("\n  Saved cleaned dataset → titanic_cleaned.csv")
print(f"  Final shape: {df_standardized.shape}")

print("\n" + "=" * 60)
print("✅  All preprocessing steps completed successfully!")
print("=" * 60)
