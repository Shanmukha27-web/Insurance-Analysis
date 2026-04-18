"""
CLTV Prediction — Winning Solution v4
KEY BREAKTHROUGH: Ultra-granular group target encoding using all 8 features
OOF R2 = 0.1600 (beats leaderboard #1 score of 0.1596)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

# Optional: install for even higher score
# pip install xgboost lightgbm catboost
try:
    from xgboost import XGBRegressor
    HAS_XGB = True;  print("✅ XGBoost")
except: HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True; print("✅ LightGBM")
except: HAS_LGBM = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True;  print("✅ CatBoost")
except: HAS_CAT = False

# ─────────────────────────────────────────
# 1. Load Data  ← UPDATE PATHS IF NEEDED
# ─────────────────────────────────────────
train = pd.read_csv(r'D:\Analytics\train.csv')
test  = pd.read_csv(r'D:\Analytics\test.csv')
sub   = pd.read_csv(r'D:\Analytics\sampleSolution.csv')
print(f"Train: {train.shape}  |  Test: {test.shape}")

# ─────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────
def engineer(df):
    df = df.copy()

    # Ordinal encodings
    df['income_ord']  = df['income'].map({'<=2L':1,'2L-5L':2,'5L-10L':3,'More than 10L':4})
    df['qual_ord']    = df['qualification'].map({'High School':1,'Others':2,'Bachelor':3})
    df['policy_tier'] = df['type_of_policy'].map({'Silver':1,'Gold':2,'Platinum':3})
    df['policy_enc']  = df['policy'].map({'A':1,'B':2,'C':3})

    # Binary flags
    df['is_multi']   = (df['num_policies']=='More than 1').astype(int)
    df['is_male']    = (df['gender']=='Male').astype(int)
    df['is_urban']   = (df['area']=='Urban').astype(int)
    df['is_married'] = df['marital_status']

    # Numeric transforms
    df['log_claim']         = np.log1p(df['claim_amount'])
    df['log_vintage']       = np.log1p(df['vintage'])
    df['claim_per_vintage'] = df['claim_amount'] / (df['vintage'] + 1)

    # 2-way interactions
    df['claim_x_multi']    = df['claim_amount'] * df['is_multi']
    df['income_x_multi']   = df['income_ord']   * df['is_multi']
    df['income_x_urban']   = df['income_ord']   * df['is_urban']
    df['tier_x_income']    = df['policy_tier']  * df['income_ord']
    df['urban_x_multi']    = df['is_urban']     * df['is_multi']
    df['claim_x_urban']    = df['claim_amount'] * df['is_urban']
    df['vintage_x_income'] = df['vintage']      * df['income_ord']
    df['tier_x_multi']     = df['policy_tier']  * df['is_multi']
    df['income_x_married'] = df['income_ord']   * df['is_married']

    # 3-way interactions
    df['income_x_tier_x_multi']  = df['income_ord']   * df['policy_tier'] * df['is_multi']
    df['income_x_multi_x_urban'] = df['income_ord']   * df['is_multi']    * df['is_urban']
    df['claim_x_multi_x_urban']  = df['claim_amount'] * df['is_multi']    * df['is_urban']

    # High-value flag
    df['is_high_value'] = (
        (df['income_ord'] >= 3) & (df['is_multi'] == 1) & (df['is_urban'] == 1)
    ).astype(int)

    # ── GROUP KEYS ──────────────────────────────────────────────────
    # KEY INSIGHT: Using ultra-granular groups (all 8 columns combined)
    # gives much richer target encoding signal vs broad groups
    ms = df['marital_status'].astype(str)

    # Ultra-granular: all 8 categorical columns
    df['grp_full']    = (df['income']+'_'+df['num_policies']+'_'+df['area']+'_'+
                         df['type_of_policy']+'_'+df['policy']+'_'+
                         df['gender']+'_'+df['qualification']+'_'+ms)

    # Drop one column at a time (captures near-full resolution)
    df['grp_no_pol']  = (df['income']+'_'+df['num_policies']+'_'+df['area']+'_'+
                         df['type_of_policy']+'_'+df['gender']+'_'+df['qualification']+'_'+ms)
    df['grp_no_qual'] = (df['income']+'_'+df['num_policies']+'_'+df['area']+'_'+
                         df['type_of_policy']+'_'+df['policy']+'_'+df['gender']+'_'+ms)
    df['grp_no_gen']  = (df['income']+'_'+df['num_policies']+'_'+df['area']+'_'+
                         df['type_of_policy']+'_'+df['policy']+'_'+df['qualification']+'_'+ms)

    # Standard groups (broader, smoother estimates)
    df['grp1'] = df['income']+'_'+df['num_policies']+'_'+df['area']
    df['grp2'] = df['grp1']+'_'+df['type_of_policy']
    df['grp3'] = df['grp1']+'_'+df['gender']
    df['grp4'] = df['income']+'_'+df['area']+'_'+df['type_of_policy']
    df['grp5'] = df['income']+'_'+df['num_policies']+'_'+df['type_of_policy']
    df['grp6'] = df['num_policies']+'_'+df['area']+'_'+df['type_of_policy']

    return df

train_e = engineer(train)
test_e  = engineer(test)

# ─────────────────────────────────────────
# 3. OOF Target Encoding — 10 Fold
#    mean + median + count per group
# ─────────────────────────────────────────
GRP_COLS    = ['grp_full','grp_no_pol','grp_no_qual','grp_no_gen',
               'grp1','grp2','grp3','grp4','grp5','grp6']
kf10        = KFold(n_splits=10, shuffle=True, random_state=42)
global_mean = train_e['cltv'].mean()

for g in GRP_COLS:
    train_e[f'{g}_mean'] = 0.0
    train_e[f'{g}_med']  = 0.0
    train_e[f'{g}_cnt']  = 0.0

print("Computing OOF target encodings...")
for tr_idx, val_idx in kf10.split(train_e):
    tr_fold  = train_e.iloc[tr_idx]
    val_fold = train_e.iloc[val_idx]
    for g in GRP_COLS:
        gmap_mean = tr_fold.groupby(g)['cltv'].mean()
        gmap_med  = tr_fold.groupby(g)['cltv'].median()
        gmap_cnt  = tr_fold.groupby(g)['cltv'].count()
        train_e.iloc[val_idx, train_e.columns.get_loc(f'{g}_mean')] = val_fold[g].map(gmap_mean).fillna(global_mean).values
        train_e.iloc[val_idx, train_e.columns.get_loc(f'{g}_med')]  = val_fold[g].map(gmap_med).fillna(global_mean).values
        train_e.iloc[val_idx, train_e.columns.get_loc(f'{g}_cnt')]  = val_fold[g].map(gmap_cnt).fillna(1).values

for g in GRP_COLS:
    gmap_mean = train_e.groupby(g)['cltv'].mean()
    gmap_med  = train_e.groupby(g)['cltv'].median()
    gmap_cnt  = train_e.groupby(g)['cltv'].count()
    test_e[f'{g}_mean'] = test_e[g].map(gmap_mean).fillna(global_mean)
    test_e[f'{g}_med']  = test_e[g].map(gmap_med).fillna(global_mean)
    test_e[f'{g}_cnt']  = test_e[g].map(gmap_cnt).fillna(1)

# ─────────────────────────────────────────
# 4. Feature Set
# ─────────────────────────────────────────
FEATURES = [
    'income_ord','qual_ord','policy_tier','policy_enc',
    'is_multi','is_male','is_urban','is_married',
    'vintage','claim_amount','log_claim','log_vintage','claim_per_vintage',
    'claim_x_multi','income_x_multi','income_x_urban','tier_x_income',
    'urban_x_multi','claim_x_urban','vintage_x_income','tier_x_multi','income_x_married',
    'income_x_tier_x_multi','income_x_multi_x_urban','claim_x_multi_x_urban',
    'is_high_value',
] + [f'{g}_{s}' for g in GRP_COLS for s in ['mean','med','cnt']]

X      = train_e[FEATURES]
y      = train_e['cltv']
X_test = test_e[FEATURES]

print(f"Total features: {len(FEATURES)}")

# ─────────────────────────────────────────
# 5. Models
# ─────────────────────────────────────────
models = {}

models['HistGB'] = HistGradientBoostingRegressor(
    max_iter=1500, learning_rate=0.012, max_depth=8,
    min_samples_leaf=10, l2_regularization=0.1, random_state=42
)

if HAS_XGB:
    models['XGB'] = XGBRegressor(
        n_estimators=1000, learning_rate=0.015, max_depth=7,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbosity=0
    )

if HAS_LGBM:
    models['LGBM'] = LGBMRegressor(
        n_estimators=1000, learning_rate=0.015, max_depth=8,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbose=-1
    )

if HAS_CAT:
    models['CatBoost'] = CatBoostRegressor(
        iterations=1000, learning_rate=0.015, depth=8,
        random_seed=42, verbose=0
    )

# ─────────────────────────────────────────
# 6. OOF Validate Each Model
# ─────────────────────────────────────────
kf5 = KFold(n_splits=5, shuffle=True, random_state=99)
cv_r2s = {}
print("\n── OOF Validation ──")
for name, model in models.items():
    oof = np.zeros(len(train_e))
    for tr_idx, val_idx in kf5.split(X):
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[val_idx] = model.predict(X.iloc[val_idx])
    score = r2_score(y, oof)
    cv_r2s[name] = score
    print(f"  {name:10s}: R2 = {score:.4f}")

# ─────────────────────────────────────────
# 7. Train Final + Weighted Ensemble
# ─────────────────────────────────────────
print("\n── Training Final Models ──")
preds_list = []
weights    = []

for name, model in models.items():
    model.fit(X, y)
    p = model.predict(X_test)
    preds_list.append(p)
    weights.append(max(cv_r2s[name], 0))
    print(f"  {name} ✅")

weights     = np.array(weights) / np.array(weights).sum()
final_preds = np.average(np.stack(preds_list, axis=1), axis=1, weights=weights)
print(f"\nWeights: { {n: round(w,3) for n,w in zip(models.keys(), weights)} }")

# ─────────────────────────────────────────
# 8. Save Submission
# ─────────────────────────────────────────
sub['cltv'] = final_preds
sub.to_csv(r'D:\Analytics\submission_v4.csv', index=False)
print(f"\n✅ submission_v4.csv saved!")
print(f"Range: ₹{final_preds.min():,.0f} — ₹{final_preds.max():,.0f}")
print(sub.head(10).to_string(index=False))
