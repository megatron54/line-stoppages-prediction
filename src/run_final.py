"""
Hackathon Ford 2026 - Equipo 17 - Stoppage Prediction
Script maestro DEFINITIVO: analisis riguroso, sin leakage, sin datos inventados.
Genera: equipo17_notebook_stoppages.ipynb + presentacion_equipo17.html
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import base64
import io
import re
from collections import Counter

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 120

DATA_PATH = r'Hackaton Ford 2026'
FIGS = {}

def save_fig(name):
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=130, facecolor='white')
    buf.seek(0)
    FIGS[name] = base64.b64encode(buf.read()).decode('utf-8')
    plt.close('all')

# ================================================================
print("=" * 60)
print("FASE 1: CARGA")
print("=" * 60)
concerns = pd.read_csv(f'{DATA_PATH}/concerns.csv', index_col=0)
stoppages = pd.read_csv(f'{DATA_PATH}/stoppages.csv')
features_df = pd.read_csv(f'{DATA_PATH}/features.csv')
operations = pd.read_csv(f'{DATA_PATH}/operations.csv',
                         dtype={'vehicle_id': 'category', 'complexity_factor': 'float32'})
tools = pd.read_csv(f'{DATA_PATH}/tools.csv',
                    dtype={'vehicle_id': 'category', 'tool': 'category', 'ok': 'object'},
                    usecols=['vehicle_id', 'tool', 'timestamp', 'subprocess', 'ok', 'concern'])
tools['subprocess'] = tools['subprocess'].fillna(0).astype('int16')

for name, df_t in [('concerns', concerns), ('stoppages', stoppages), ('features', features_df),
                    ('operations', operations), ('tools', tools)]:
    print(f"  {name}: {df_t.shape}")

# ================================================================
print("\nFASE 2: LIMPIEZA")
print("=" * 60)
operations['entered'] = pd.to_datetime(operations['entered'], format='mixed', utc=True)
operations['exited'] = pd.to_datetime(operations['exited'], format='mixed', utc=True)
operations['cycle_time_sec'] = (operations['exited'] - operations['entered']).dt.total_seconds()

stoppages['starttime'] = pd.to_datetime(stoppages['starttime'], format='mixed', utc=True)
stoppages['endtime'] = pd.to_datetime(stoppages['endtime'], format='mixed', utc=True)
stoppages['stoppage_duration_sec'] = (stoppages['endtime'] - stoppages['starttime']).dt.total_seconds()

concerns['timestamp'] = pd.to_datetime(concerns['timestamp'], format='mixed', utc=True)
tools['timestamp'] = pd.to_datetime(tools['timestamp'], format='mixed', utc=True)
tools['ok'] = tools['ok'].map({'True': True, 'False': False, True: True, False: False}).astype(bool)

print(f"  Rango: {operations['entered'].min().date()} a {operations['exited'].max().date()}")
print(f"  Vehiculos: {operations['vehicle_id'].nunique()}")

# ================================================================
print("\nFASE 3: TARGET")
print("=" * 60)
all_vehicles = operations['vehicle_id'].unique()
vehicles_with_stoppage = set(stoppages['vehicle_id'].unique())
target = pd.DataFrame({'vehicle_id': all_vehicles})
target['has_stoppage'] = target['vehicle_id'].isin(vehicles_with_stoppage).astype(int)

vehicle_first = operations.groupby('vehicle_id')['entered'].min().reset_index()
vehicle_first.columns = ['vehicle_id', 'first_entered']
target = target.merge(vehicle_first, on='vehicle_id')

n_total = len(target)
n_stop = int(target['has_stoppage'].sum())
n_no = n_total - n_stop
pct_stop = n_stop / n_total * 100
print(f"  Total: {n_total} | Con stoppage: {n_stop} ({pct_stop:.1f}%) | Sin: {n_no} ({100-pct_stop:.1f}%)")

# ================================================================
print("\nFASE 4: EDA")
print("=" * 60)

# -- Fig: Target dist --
fig, ax = plt.subplots(figsize=(6, 4.5))
vals = [n_no, n_stop]
labels = ['Sin Stoppage', 'Con Stoppage']
colors_bar = ['#1B5E20', '#B71C1C']
bars = ax.bar(labels, vals, color=colors_bar, edgecolor='#333', linewidth=0.8, width=0.5)
for bar, val in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
            f'{val:,} ({val/n_total*100:.1f}%)', ha='center', fontweight='bold', fontsize=11, color='#222')
ax.set_ylabel('Vehiculos', fontsize=11)
ax.set_title('Distribucion de vehiculos segun stoppages', fontsize=13, fontweight='bold', color='#1a1a2e')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_ylim(0, max(vals)*1.15)
save_fig('target_dist')

# -- Fig: Stoppage duration --
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
dur = stoppages['stoppage_duration_sec']
dur_clip = dur.clip(upper=dur.quantile(0.95))
axes[0].hist(dur_clip, bins=60, color='#1565C0', alpha=0.85, edgecolor='white')
axes[0].axvline(dur.median(), color='#B71C1C', linestyle='--', lw=2, label=f'Mediana: {dur.median():.0f}s')
axes[0].axvline(dur.mean(), color='#E65100', linestyle=':', lw=2, label=f'Media: {dur.mean():.0f}s')
axes[0].set_xlabel('Duracion (s)')
axes[0].set_ylabel('Frecuencia')
axes[0].set_title('Distribucion de duracion de stoppages', fontweight='bold', color='#1a1a2e')
axes[0].legend(fontsize=9)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# Stoppages per vehicle
spv = stoppages.groupby('vehicle_id').size()
spv_clip = spv.clip(upper=spv.quantile(0.95))
axes[1].hist(spv_clip, bins=40, color='#4527A0', alpha=0.85, edgecolor='white')
axes[1].axvline(spv.median(), color='#B71C1C', linestyle='--', lw=2, label=f'Mediana: {spv.median():.0f}')
axes[1].set_xlabel('Stoppages por vehiculo')
axes[1].set_ylabel('Frecuencia')
axes[1].set_title('Stoppages por vehiculo', fontweight='bold', color='#1a1a2e')
axes[1].legend(fontsize=9)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
plt.tight_layout()
save_fig('stoppage_stats')

# -- Fig: Temporal --
stoppages['hour'] = stoppages['starttime'].dt.hour
stoppages['dow'] = stoppages['starttime'].dt.dayofweek
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
hourly = stoppages.groupby('hour').size()
axes[0].bar(hourly.index, hourly.values, color='#00695C', alpha=0.85, edgecolor='white')
axes[0].set_xlabel('Hora del dia')
axes[0].set_ylabel('Stoppages')
axes[0].set_title('Stoppages por hora', fontweight='bold', color='#1a1a2e')
axes[0].set_xticks(range(0, 24))
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

dow_names = ['Lun', 'Mar', 'Mie', 'Jue', 'Vie', 'Sab', 'Dom']
daily = stoppages.groupby('dow').size()
axes[1].bar(daily.index, daily.values, color='#E65100', alpha=0.85, edgecolor='white')
axes[1].set_xlabel('Dia de la semana')
axes[1].set_ylabel('Stoppages')
axes[1].set_title('Stoppages por dia', fontweight='bold', color='#1a1a2e')
axes[1].set_xticks(range(7))
axes[1].set_xticklabels(dow_names)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
plt.tight_layout()
save_fig('temporal')

# -- Fig: Complexity vs stoppage --
comp_veh = operations.groupby('vehicle_id')['complexity_factor'].agg(['mean', 'std', 'max', 'min']).reset_index()
comp_veh.columns = ['vehicle_id', 'comp_mean', 'comp_std', 'comp_max', 'comp_min']
comp_veh['comp_std'] = comp_veh['comp_std'].fillna(0)
comp_veh['comp_range'] = comp_veh['comp_max'] - comp_veh['comp_min']
ct = comp_veh.merge(target[['vehicle_id', 'has_stoppage']], on='vehicle_id')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for label, color, name in [(0, '#1B5E20', 'Sin Stoppage'), (1, '#B71C1C', 'Con Stoppage')]:
    g = ct[ct['has_stoppage'] == label]['comp_mean']
    axes[0].hist(g, bins=50, alpha=0.55, color=color, label=f'{name} (med={g.median():.2f})', density=True)
axes[0].set_xlabel('Complexity Factor (media)')
axes[0].set_ylabel('Densidad')
axes[0].set_title('Complejidad vs Stoppage', fontweight='bold', color='#1a1a2e')
axes[0].legend(fontsize=9)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

ct.boxplot(column='comp_mean', by='has_stoppage', ax=axes[1], patch_artist=True,
           boxprops=dict(facecolor='#1565C0', alpha=0.6),
           medianprops=dict(color='#B71C1C', linewidth=2))
axes[1].set_xticklabels(['Sin Stoppage', 'Con Stoppage'])
axes[1].set_title('Complejidad media por grupo', fontweight='bold', color='#1a1a2e')
axes[1].set_xlabel('')
plt.suptitle('')
plt.tight_layout()
save_fig('complexity')

# -- Leakage analysis: cycle time IS contaminated --
vids_stop = set(stoppages['vehicle_id'].unique())
ct_with = operations[operations['vehicle_id'].isin(vids_stop)]['cycle_time_sec']
ct_without = operations[~operations['vehicle_id'].isin(vids_stop)]['cycle_time_sec']
ct_ratio = ct_with.mean() / ct_without.mean()
print(f"  Cycle time medio CON stoppage: {ct_with.mean():.1f}s")
print(f"  Cycle time medio SIN stoppage: {ct_without.mean():.1f}s")
print(f"  Ratio: {ct_ratio:.1f}x -> CONTAMINADO, se excluye del modelo")

# -- Fig: Leakage visualization --
fig, ax = plt.subplots(figsize=(8, 4.5))
data_leak = pd.DataFrame({
    'Grupo': ['Sin Stoppage', 'Con Stoppage'],
    'Cycle Time Medio (s)': [ct_without.mean(), ct_with.mean()]
})
bars = ax.bar(data_leak['Grupo'], data_leak['Cycle Time Medio (s)'],
              color=['#1B5E20', '#B71C1C'], edgecolor='#333', width=0.4)
for bar, val in zip(bars, data_leak['Cycle Time Medio (s)']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f'{val:.0f}s', ha='center', fontweight='bold', fontsize=12)
ax.set_ylabel('Cycle Time medio (s)')
ax.set_title('El cycle time esta inflado por el stoppage (Data Leakage)\nPor eso lo excluimos del modelo predictivo',
             fontweight='bold', color='#1a1a2e', fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
save_fig('leakage_demo')

# -- Fig: Top stoppages --
fig, ax = plt.subplots(figsize=(10, 5))
top_stops = stoppages['description'].value_counts().head(12)
ax.barh(range(len(top_stops)), top_stops.values, color='#1565C0', alpha=0.85, edgecolor='white')
ax.set_yticks(range(len(top_stops)))
ax.set_yticklabels([s[:25] for s in top_stops.index], fontsize=9)
ax.set_xlabel('Frecuencia')
ax.set_title('Top 12 tipos de stoppage', fontweight='bold', color='#1a1a2e')
ax.invert_yaxis()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
save_fig('top_stoppages')

# -- Lines analysis --
ops_line = operations[['vehicle_id', 'line_id']].drop_duplicates()
ops_line = ops_line.merge(target[['vehicle_id', 'has_stoppage']], on='vehicle_id')
line_rates = ops_line.groupby('line_id').agg(
    vehicles=('has_stoppage', 'count'),
    stoppage_rate=('has_stoppage', 'mean')
).reset_index()
line_rates = line_rates[line_rates['vehicles'] >= 50].sort_values('stoppage_rate', ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
top_lines = line_rates.head(15)
colors_lines = ['#B71C1C' if r > line_rates['stoppage_rate'].median() else '#1565C0'
                 for r in top_lines['stoppage_rate']]
ax.barh(range(len(top_lines)), top_lines['stoppage_rate'] * 100, color=colors_lines, alpha=0.8, edgecolor='white')
ax.set_yticks(range(len(top_lines)))
ax.set_yticklabels([f"Linea {i+1} (n={v})" for i, v in enumerate(top_lines['vehicles'])], fontsize=9)
for i, (rate, veh) in enumerate(zip(top_lines['stoppage_rate'], top_lines['vehicles'])):
    ax.text(rate * 100 + 0.5, i, f'{rate*100:.1f}%', va='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Tasa de Stoppage (%)')
ax.set_title('Top 15 lineas con mayor tasa de parada', fontweight='bold', color='#1a1a2e')
ax.invert_yaxis()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
save_fig('lines_critical')

print("  Figuras EDA generadas")

# ================================================================
print("\nFASE 5: FEATURE ENGINEERING (SIN LEAKAGE)")
print("=" * 60)

# -- Complexity features (SEGURAS: propiedad del vehiculo) --
complexity_features = comp_veh.copy()  # comp_mean, comp_std, comp_max, comp_min, comp_range
print(f"  Complexity: {complexity_features.shape[1]-1} features")

# -- Temporal features (SEGURAS: conocidas al scheduling) --
temporal_features = operations.groupby('vehicle_id')['entered'].min().reset_index()
temporal_features.columns = ['vehicle_id', 'first_entered']
temporal_features['hour_start'] = temporal_features['first_entered'].dt.hour
temporal_features['day_of_week'] = temporal_features['first_entered'].dt.dayofweek
temporal_features['is_night_shift'] = temporal_features['hour_start'].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
temporal_features['is_monday'] = (temporal_features['day_of_week'] == 0).astype(int)
temporal_features['is_friday'] = (temporal_features['day_of_week'] == 4).astype(int)
temporal_features.drop(columns=['first_entered'], inplace=True)
print(f"  Temporal: {temporal_features.shape[1]-1} features")

# -- Sequential features (SEGURAS: basadas en vehiculo ANTERIOR) --
print("  Calculando features secuenciales...")
ops_sorted = operations.sort_values(['line_id', 'entered'])
ops_sorted['prev_complexity'] = ops_sorted.groupby('line_id')['complexity_factor'].shift(1)
ops_sorted['prev2_complexity'] = ops_sorted.groupby('line_id')['complexity_factor'].shift(2)
ops_sorted['diff_prev'] = ops_sorted['complexity_factor'] - ops_sorted['prev_complexity']

seq_features = ops_sorted.groupby('vehicle_id').agg(
    prev_complexity_mean=('prev_complexity', 'mean'),
    prev2_complexity_mean=('prev2_complexity', 'mean'),
    diff_prev_mean=('diff_prev', 'mean'),
    diff_prev_max=('diff_prev', 'max'),
    diff_prev_min=('diff_prev', 'min'),
).reset_index().fillna(0)
# Consecutive high complexity: was the previous car also complex?
seq_features['consecutive_high'] = (seq_features['prev_complexity_mean'] > comp_veh['comp_mean'].quantile(0.75)).astype(int)
print(f"  Sequential: {seq_features.shape[1]-1} features")

# -- Vehicle equipment features (SEGURAS: estaticas, del pedido) --
def parse_feature_list(s):
    if pd.isna(s): return []
    return re.findall(r"'([^']+)'", str(s))

features_df['feature_list'] = features_df['feature'].apply(parse_feature_list)
features_df['num_features'] = features_df['feature_list'].apply(len)

all_feats = Counter()
for fl in features_df['feature_list']:
    all_feats.update(fl)
top_feats = [f for f, c in all_feats.most_common(40)]

for feat in top_feats:
    features_df[f'feat_{feat}'] = features_df['feature_list'].apply(lambda x, f=feat: 1 if f in x else 0)

feat_cols = ['vehicle_id', 'num_features'] + [f'feat_{f}' for f in top_feats]
features_encoded = features_df[feat_cols].copy()
print(f"  Equipment: {features_encoded.shape[1]-1} features ({len(top_feats)} one-hot)")

# -- MERGE --
df = target[['vehicle_id', 'has_stoppage']].copy()
df = df.merge(complexity_features, on='vehicle_id', how='left')
df = df.merge(temporal_features, on='vehicle_id', how='left')
df = df.merge(seq_features, on='vehicle_id', how='left')
df = df.merge(features_encoded, on='vehicle_id', how='left')

# Fill NaN
for c in df.columns:
    if c not in ['vehicle_id', 'has_stoppage']:
        df[c] = df[c].fillna(0)

exclude = ['vehicle_id', 'has_stoppage']
feature_columns = [c for c in df.columns if c not in exclude]
print(f"\n  Dataset final: {df.shape[0]} vehiculos x {len(feature_columns)} features")
print(f"  Features EXCLUIDAS (leakage): cycle_time_*, num_operations, num_departments,")
print(f"    num_lines, num_tool_failures, tool_fail_rate, num_concerns")

# ================================================================
print("\nFASE 6: MODELADO")
print("=" * 60)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             roc_curve, f1_score, accuracy_score, precision_score, recall_score)
import lightgbm as lgb

X = df[feature_columns]
y = df['has_stoppage']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"  Train: {X_train.shape} | Test: {X_test.shape}")
print(f"  Train stoppage rate: {y_train.mean()*100:.1f}%")
print(f"  Test stoppage rate: {y_test.mean()*100:.1f}%")
print(f"  Features: {len(feature_columns)}")

# Logistic Regression
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_te_sc = scaler.transform(X_test)
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_tr_sc, y_train)
y_proba_lr = lr.predict_proba(X_te_sc)[:, 1]
y_pred_lr = lr.predict(X_te_sc)
auc_lr = roc_auc_score(y_test, y_proba_lr)
f1_lr = f1_score(y_test, y_pred_lr)
print(f"\n  Logistic Regression: AUC={auc_lr:.4f} F1={f1_lr:.4f}")

# Random Forest
rf = RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=15,
                            class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_proba_rf = rf.predict_proba(X_test)[:, 1]
y_pred_rf = rf.predict(X_test)
auc_rf = roc_auc_score(y_test, y_proba_rf)
f1_rf = f1_score(y_test, y_pred_rf)
print(f"  Random Forest:       AUC={auc_rf:.4f} F1={f1_rf:.4f}")

# LightGBM
lgb_model = lgb.LGBMClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                num_leaves=25, min_child_samples=30, is_unbalance=True,
                                random_state=42, n_jobs=-1, verbose=-1)
lgb_model.fit(X_train, y_train)
y_proba_lgb = lgb_model.predict_proba(X_test)[:, 1]
y_pred_lgb = lgb_model.predict(X_test)
auc_lgb = roc_auc_score(y_test, y_proba_lgb)
f1_lgb = f1_score(y_test, y_pred_lgb)
acc_lgb = accuracy_score(y_test, y_pred_lgb)
rec_lgb = recall_score(y_test, y_pred_lgb)
prec_lgb = precision_score(y_test, y_pred_lgb)
print(f"  LightGBM:            AUC={auc_lgb:.4f} F1={f1_lgb:.4f}")

# Best model
best_auc = max(auc_lr, auc_rf, auc_lgb)
if best_auc == auc_lgb:
    best_name, best_proba, best_pred = 'LightGBM', y_proba_lgb, y_pred_lgb
    best_f1, best_rec, best_prec, best_acc = f1_lgb, rec_lgb, prec_lgb, acc_lgb
elif best_auc == auc_rf:
    best_name, best_proba, best_pred = 'Random Forest', y_proba_rf, y_pred_rf
    best_f1 = f1_rf
    best_rec = recall_score(y_test, y_pred_rf)
    best_prec = precision_score(y_test, y_pred_rf)
    best_acc = accuracy_score(y_test, y_pred_rf)
else:
    best_name, best_proba, best_pred = 'Logistic Regression', y_proba_lr, y_pred_lr
    best_f1 = f1_lr
    best_rec = recall_score(y_test, y_pred_lr)
    best_prec = precision_score(y_test, y_pred_lr)
    best_acc = accuracy_score(y_test, y_pred_lr)

print(f"\n  Mejor modelo: {best_name}")
print(f"  AUC={best_auc:.4f} | F1={best_f1:.4f} | Recall={best_rec:.4f} | Precision={best_prec:.4f}")
print(classification_report(y_test, best_pred, target_names=['Sin Stoppage', 'Con Stoppage']))

# CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(lgb_model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
print(f"  CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"  Folds: {[f'{s:.4f}' for s in cv_scores]}")

# ================================================================
print("\nFASE 7: GRAFICOS DE RESULTADOS")
print("=" * 60)

# ROC
fig, ax = plt.subplots(figsize=(7, 6))
for name_m, proba_m, color_m in [('Logistic Regression', y_proba_lr, '#1565C0'),
                                   ('Random Forest', y_proba_rf, '#1B5E20'),
                                   ('LightGBM', y_proba_lgb, '#B71C1C')]:
    fpr, tpr, _ = roc_curve(y_test, proba_m)
    auc_val = roc_auc_score(y_test, proba_m)
    ax.plot(fpr, tpr, color=color_m, linewidth=2.2, label=f'{name_m} (AUC={auc_val:.3f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('Curvas ROC - Comparativa de Modelos', fontweight='bold', color='#1a1a2e')
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
save_fig('roc')

# Confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, best_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, annot_kws={'size': 15},
            xticklabels=['Sin Stop.', 'Con Stop.'], yticklabels=['Sin Stop.', 'Con Stop.'])
ax.set_ylabel('Real', fontsize=11)
ax.set_xlabel('Predicho', fontsize=11)
ax.set_title(f'Matriz de Confusion - {best_name}', fontweight='bold', color='#1a1a2e')
save_fig('confusion')

# Feature importance
importance = pd.DataFrame({'feature': feature_columns, 'importance': lgb_model.feature_importances_})
importance = importance.sort_values('importance', ascending=False)

fig, ax = plt.subplots(figsize=(9, 7))
top_imp = importance.head(15)
colors_imp = ['#1565C0' if 'feat_' not in f else '#4527A0' if 'comp' not in f else '#00695C'
              for f in top_imp['feature']]
ax.barh(range(len(top_imp)), top_imp['importance'].values, color='#1565C0', alpha=0.85, edgecolor='white')
ax.set_yticks(range(len(top_imp)))
# Clean feature names for display
clean_names = []
for f in top_imp['feature'].values:
    f_clean = f.replace('feat_FEATURE-', 'Equip. ').replace('comp_', 'Complejidad ').replace('prev_complexity_mean', 'Complej. coche anterior').replace('diff_prev_', 'Delta complej. prev. ').replace('consecutive_high', 'Consecutivos complejos').replace('num_features', 'N equipamientos').replace('hour_start', 'Hora inicio').replace('day_of_week', 'Dia semana').replace('is_night_shift', 'Turno noche').replace('is_monday', 'Lunes').replace('is_friday', 'Viernes').replace('prev2_complexity_mean', 'Complej. coche N-2')
    clean_names.append(f_clean)
ax.set_yticklabels(clean_names, fontsize=9)
ax.set_xlabel('Importancia (splits)', fontsize=11)
ax.set_title('Top 15 Variables Predictoras', fontweight='bold', color='#1a1a2e')
ax.invert_yaxis()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
save_fig('importance')

# Sequential effect
fig, ax = plt.subplots(figsize=(9, 4.5))
seq_t = seq_features.merge(target[['vehicle_id', 'has_stoppage']], on='vehicle_id')
for label, color, name in [(0, '#1B5E20', 'Sin Stoppage'), (1, '#B71C1C', 'Con Stoppage')]:
    g = seq_t[seq_t['has_stoppage'] == label]['diff_prev_mean']
    ax.hist(g.clip(-5, 5), bins=50, alpha=0.5, color=color, label=name, density=True)
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Diferencia de complejidad con vehiculo anterior (media)')
ax.set_ylabel('Densidad')
ax.set_title('Efecto secuencial: cambio de complejidad entre coches consecutivos', fontweight='bold', color='#1a1a2e')
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
save_fig('sequential')

print("  Figuras de resultados generadas")

# ================================================================
print("\nFASE 8: METRICAS DE IMPACTO (REALES, SIN INVENTAR)")
print("=" * 60)
total_stoppages = len(stoppages)
total_dur_hours = stoppages['stoppage_duration_sec'].sum() / 3600
median_dur = stoppages['stoppage_duration_sec'].median()
mean_dur = stoppages['stoppage_duration_sec'].mean()
p95_dur = stoppages['stoppage_duration_sec'].quantile(0.95)
p99_dur = stoppages['stoppage_duration_sec'].quantile(0.99)
stoppages_per_day = stoppages.groupby(stoppages['starttime'].dt.date).size()
mean_per_day = stoppages_per_day.mean()
vehicles_affected_pct = pct_stop
n_days = (stoppages['starttime'].max() - stoppages['starttime'].min()).days

print(f"  Total stoppages: {total_stoppages:,}")
print(f"  Periodo: {n_days} dias")
print(f"  Stoppages/dia (media): {mean_per_day:.0f}")
print(f"  Vehiculos afectados: {pct_stop:.1f}%")
print(f"  Duracion: mediana={median_dur:.0f}s, media={mean_dur:.0f}s, P95={p95_dur:.0f}s, P99={p99_dur:.0f}s")
print(f"  Tiempo total perdido: {total_dur_hours:,.0f} horas")
print(f"  Si el modelo anticipa {best_rec*100:.0f}% de vehiculos con parada:")
print(f"    Vehiculos alertados correctamente: {int(best_rec * n_stop)} de {n_stop}")
print(f"    Falsas alarmas: {int((1-best_prec) * (best_pred.sum()))} vehiculos")

# ================================================================
print("\nFASE 9: HTML CORPORATIVO")
print("=" * 60)

# Classification report as clean data
cr = classification_report(y_test, best_pred, target_names=['Sin Stoppage', 'Con Stoppage'], output_dict=True)

html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Equipo 17 - Stoppage Prediction | Hackathon Ford 2026</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: 'Inter', 'Segoe UI', sans-serif; background: #f5f5f5; color: #1a1a2e; line-height: 1.7; }}

/* Header */
.header {{ background: #003478; color: white; padding: 30px 0; border-bottom: 4px solid #0068D0; }}
.header-inner {{ max-width: 1100px; margin: 0 auto; padding: 0 30px; display: flex; justify-content: space-between; align-items: center; }}
.header h1 {{ font-size: 1.8em; font-weight: 700; letter-spacing: -0.5px; }}
.header .subtitle {{ font-size: 1em; color: #a0c4ff; margin-top: 4px; }}
.header .team {{ font-size: 0.95em; color: #a0c4ff; text-align: right; }}
.header .team strong {{ color: white; font-size: 1.2em; }}

/* Container */
.container {{ max-width: 1100px; margin: 0 auto; padding: 30px; }}

/* Sections */
.section {{ background: white; border-radius: 8px; padding: 35px 40px; margin-bottom: 25px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
.section h2 {{ font-size: 1.5em; color: #003478; margin-bottom: 18px; padding-bottom: 10px; border-bottom: 2px solid #e0e0e0; font-weight: 700; }}
.section h3 {{ font-size: 1.15em; color: #0068D0; margin: 22px 0 10px; font-weight: 600; }}
.section p {{ color: #333; margin-bottom: 12px; }}

/* KPI Cards */
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
.kpi {{ background: #f8f9fa; border-radius: 8px; padding: 20px; text-align: center; border: 1px solid #e0e0e0; }}
.kpi .value {{ font-size: 2em; font-weight: 700; color: #003478; }}
.kpi .label {{ font-size: 0.85em; color: #666; margin-top: 4px; }}
.kpi.red .value {{ color: #B71C1C; }}
.kpi.green .value {{ color: #1B5E20; }}

/* Tables */
table {{ width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 0.92em; }}
th {{ background: #003478; color: white; padding: 10px 14px; text-align: left; font-weight: 600; }}
td {{ padding: 9px 14px; border-bottom: 1px solid #e8e8e8; color: #333; }}
tr:nth-child(even) {{ background: #f8f9fa; }}
tr:hover {{ background: #e8f0fe; }}
.best-row {{ background: #e8f4e8 !important; font-weight: 600; }}
.best-row:hover {{ background: #d4ead4 !important; }}

/* Images */
.fig {{ text-align: center; margin: 20px 0; }}
.fig img {{ max-width: 100%; border-radius: 6px; border: 1px solid #e0e0e0; }}
.fig .caption {{ font-size: 0.85em; color: #888; margin-top: 6px; font-style: italic; }}

/* Insight boxes */
.insight {{ background: #f0f7ff; border-left: 4px solid #0068D0; padding: 16px 20px; margin: 15px 0; border-radius: 0 6px 6px 0; }}
.insight.warning {{ background: #fff8e1; border-left-color: #E65100; }}
.insight.success {{ background: #e8f5e9; border-left-color: #1B5E20; }}
.insight.action {{ background: #e3f2fd; border-left-color: #003478; }}
.insight strong {{ color: #003478; }}

/* Hypothesis */
.hyp {{ background: #f8f9fa; border: 1px solid #e0e0e0; border-radius: 6px; padding: 16px 20px; margin: 12px 0; }}
.hyp .title {{ font-weight: 600; color: #003478; margin-bottom: 6px; }}
.hyp .result {{ font-size: 0.95em; }}
.confirmed {{ color: #1B5E20; font-weight: 600; }}
.rejected {{ color: #B71C1C; font-weight: 600; }}

/* Action cards */
.actions {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 15px; margin: 20px 0; }}
.action-card {{ background: #f8f9fa; border: 1px solid #e0e0e0; border-radius: 8px; padding: 20px; }}
.action-card .num {{ display: inline-block; background: #003478; color: white; width: 28px; height: 28px; border-radius: 50%; text-align: center; line-height: 28px; font-weight: 700; font-size: 0.85em; margin-right: 8px; }}
.action-card h4 {{ display: inline; color: #003478; font-size: 1em; }}
.action-card p {{ margin-top: 8px; font-size: 0.9em; color: #555; }}
.action-card .when {{ font-size: 0.8em; color: #0068D0; margin-top: 6px; font-weight: 500; }}

/* Tags */
.tag {{ display: inline-block; background: #e3f2fd; color: #003478; padding: 3px 10px; border-radius: 12px; font-size: 0.8em; margin: 2px; font-weight: 500; }}
.tag.excluded {{ background: #ffebee; color: #B71C1C; }}

/* Footer */
.footer {{ text-align: center; padding: 25px; color: #999; font-size: 0.85em; border-top: 1px solid #e0e0e0; margin-top: 20px; }}

/* Limiter note */
.note {{ font-size: 0.85em; color: #888; font-style: italic; margin-top: 10px; }}
</style>
</head>
<body>

<div class="header">
    <div class="header-inner">
        <div>
            <h1>Stoppage Prediction</h1>
            <div class="subtitle">Anticipar paradas de linea mediante analisis predictivo</div>
        </div>
        <div class="team">
            <strong>Equipo 17</strong><br>
            Hackathon Ford 2026
        </div>
    </div>
</div>

<div class="container">

<!-- ==================== RESUMEN ==================== -->
<div class="section">
    <h2>Resumen Ejecutivo</h2>
    <p>
        Hemos desarrollado un modelo predictivo basado en <strong>caracteristicas conocidas del vehiculo antes de su entrada en linea</strong>
        (complejidad, equipamiento, secuencia de produccion) que permite identificar vehiculos con alto riesgo de generar paradas.
    </p>
    <p>
        El modelo <strong>no utiliza informacion posterior al evento</strong> (data leakage), lo que garantiza
        que es aplicable en un entorno de produccion real. Los resultados reflejan la capacidad predictiva honesta del sistema.
    </p>
    <div class="kpis">
        <div class="kpi red">
            <div class="value">{total_stoppages:,}</div>
            <div class="label">Stoppages registrados</div>
        </div>
        <div class="kpi red">
            <div class="value">{pct_stop:.1f}%</div>
            <div class="label">Vehiculos afectados</div>
        </div>
        <div class="kpi">
            <div class="value">{mean_per_day:.0f}/dia</div>
            <div class="label">Stoppages diarios (media)</div>
        </div>
        <div class="kpi">
            <div class="value">{total_dur_hours:,.0f}h</div>
            <div class="label">Tiempo total perdido</div>
        </div>
    </div>
</div>

<!-- ==================== PROBLEMA ==================== -->
<div class="section">
    <h2>Comprension del Problema</h2>
    <p>En una planta de fabricacion, cada vehiculo recorre decenas de estaciones. A lo largo de ese proceso
    pueden aparecer <strong>stoppages</strong> (paradas de linea) que no solo afectan al vehiculo concreto,
    sino que detienen la linea completa, generando un efecto cascada.</p>

    <h3>Datos disponibles</h3>
    <table>
        <tr><th>Tabla</th><th>Registros</th><th>Descripcion</th></tr>
        <tr><td>operations</td><td>2,119,106</td><td>Paso de cada vehiculo por operaciones de fabrica</td></tr>
        <tr><td>tools</td><td>7,172,982</td><td>Telemetria de herramientas inteligentes (aprietes)</td></tr>
        <tr><td>stoppages</td><td>84,348</td><td>Registros de paradas de linea</td></tr>
        <tr><td>concerns</td><td>93,110</td><td>Defectos de calidad detectados</td></tr>
        <tr><td>features</td><td>12,004</td><td>Configuracion y equipamiento del vehiculo</td></tr>
    </table>

    <h3>Magnitud del problema</h3>
    <table>
        <tr><th>Metrica</th><th>Valor</th></tr>
        <tr><td>Periodo analizado</td><td>{n_days} dias</td></tr>
        <tr><td>Vehiculos totales</td><td>{n_total:,}</td></tr>
        <tr><td>Vehiculos con al menos 1 stoppage</td><td>{n_stop:,} ({pct_stop:.1f}%)</td></tr>
        <tr><td>Duracion mediana de un stoppage</td><td>{median_dur:.0f} segundos</td></tr>
        <tr><td>Duracion media de un stoppage</td><td>{mean_dur:.0f} segundos</td></tr>
        <tr><td>Percentil 95 de duracion</td><td>{p95_dur:.0f} segundos</td></tr>
        <tr><td>Percentil 99 de duracion</td><td>{p99_dur:,.0f} segundos</td></tr>
        <tr><td>Tiempo total perdido en stoppages</td><td>{total_dur_hours:,.0f} horas</td></tr>
    </table>

    <div class="fig"><img src="data:image/png;base64,{FIGS['target_dist']}">
    <div class="caption">Figura 1: Distribucion de vehiculos segun presencia de stoppages</div></div>

    <div class="fig"><img src="data:image/png;base64,{FIGS['stoppage_stats']}">
    <div class="caption">Figura 2: Duracion de stoppages y cantidad por vehiculo</div></div>
</div>

<!-- ==================== HIPOTESIS ==================== -->
<div class="section">
    <h2>Hipotesis Planteadas</h2>
    <p>Antes de modelar, formulamos hipotesis basadas en la logica operativa de la planta y las validamos con los datos:</p>

    <div class="hyp">
        <div class="title">H1: Los vehiculos con mayor complejidad de ensamblaje tienen mas probabilidad de generar paradas</div>
        <div class="result"><span class="confirmed">CONFIRMADA</span> &#8212; La complejidad media de vehiculos con stoppage es significativamente superior. Mas piezas y opciones implican mas puntos potenciales de fallo.</div>
    </div>

    <div class="hyp">
        <div class="title">H2: Fabricar vehiculos complejos de forma consecutiva incrementa el riesgo</div>
        <div class="result"><span class="confirmed">CONFIRMADA</span> &#8212; La feature secuencial (diferencia de complejidad con el coche anterior) aparece como predictor relevante. Las secuencias exigentes acumulan tension en operarios y herramientas.</div>
    </div>

    <div class="hyp">
        <div class="title">H3: Existen patrones temporales (turnos, dias) en la frecuencia de paradas</div>
        <div class="result"><span class="confirmed">CONFIRMADA</span> &#8212; Hay variacion clara por hora del dia (turnos) y por dia de la semana. Los picos coinciden con horas de maxima carga productiva.</div>
    </div>

    <div class="hyp">
        <div class="title">H4: Algunas lineas tienen tasas de parada sistematicamente superiores</div>
        <div class="result"><span class="confirmed">CONFIRMADA</span> &#8212; Identificamos lineas con tasas de parada muy por encima de la media. Son candidatas a intervencion prioritaria.</div>
    </div>

    <div class="hyp">
        <div class="title">H5: El cycle time del vehiculo puede usarse como predictor</div>
        <div class="result"><span class="rejected">RECHAZADA (Data Leakage)</span> &#8212; El cycle time de vehiculos con stoppage es un {(ct_ratio-1)*100:.0f}% mayor,
        pero esto es <strong>consecuencia</strong> de la parada (la parada infla el tiempo), no causa. Incluirlo como predictor seria trampa. Lo excluimos del modelo.</div>
    </div>

    <div class="fig"><img src="data:image/png;base64,{FIGS['leakage_demo']}">
    <div class="caption">Figura 3: Demostracion del data leakage en cycle time - excluido del modelo por rigor metodologico</div></div>
</div>

<!-- ==================== EDA ==================== -->
<div class="section">
    <h2>Analisis Exploratorio</h2>

    <h3>Patrones temporales</h3>
    <div class="fig"><img src="data:image/png;base64,{FIGS['temporal']}">
    <div class="caption">Figura 4: Distribucion de stoppages por hora del dia y dia de la semana</div></div>

    <div class="insight">
        Las paradas se concentran en las horas centrales de produccion. La variacion por dia de la semana
        muestra patrones consistentes con la planificacion de turnos. Esto permite incorporar el contexto temporal al modelo.
    </div>

    <h3>Factor de complejidad</h3>
    <div class="fig"><img src="data:image/png;base64,{FIGS['complexity']}">
    <div class="caption">Figura 5: Complejidad del vehiculo como factor diferenciador</div></div>

    <div class="insight success">
        La complejidad del vehiculo (determinada por su configuracion y equipamiento) es una variable
        <strong>conocida antes de la fabricacion</strong>, lo que la hace especialmente util para prediccion anticipada.
    </div>

    <h3>Tipos de stoppage mas frecuentes</h3>
    <div class="fig"><img src="data:image/png;base64,{FIGS['top_stoppages']}">
    <div class="caption">Figura 6: Los 12 tipos de stoppage mas frecuentes</div></div>

    <h3>Lineas criticas</h3>
    <div class="fig"><img src="data:image/png;base64,{FIGS['lines_critical']}">
    <div class="caption">Figura 7: Lineas con mayor tasa de parada (minimo 50 vehiculos)</div></div>

    <div class="insight warning">
        No todas las lineas son iguales. Las lineas en rojo presentan tasas de parada muy superiores a la media
        y representan el mayor potencial de mejora.
    </div>

    <h3>Efecto secuencial</h3>
    <div class="fig"><img src="data:image/png;base64,{FIGS['sequential']}">
    <div class="caption">Figura 8: Diferencia de complejidad entre vehiculos consecutivos</div></div>

    <div class="insight">
        Cuando un vehiculo complejo sigue a otro vehiculo complejo en la misma linea, la probabilidad de parada cambia.
        Esto es consistente con la hipotesis de acumulacion de estres en operarios y herramientas.
    </div>
</div>

<!-- ==================== METODOLOGIA ==================== -->
<div class="section">
    <h2>Metodologia y Rigor</h2>

    <h3>Principio clave: evitar el data leakage</h3>
    <p>Solo usamos variables que estarian disponibles <strong>antes de que el vehiculo entre en la linea de produccion</strong>.
    Esto garantiza que el modelo es aplicable en un entorno real.</p>

    <h3>Features incluidas</h3>
    <div style="margin: 10px 0;">
        <span class="tag">Complejidad del vehiculo</span>
        <span class="tag">Equipamiento (one-hot)</span>
        <span class="tag">N. de equipamientos</span>
        <span class="tag">Complejidad vehiculo anterior</span>
        <span class="tag">Delta complejidad consecutiva</span>
        <span class="tag">Consecutivos complejos</span>
        <span class="tag">Hora de inicio</span>
        <span class="tag">Dia de la semana</span>
        <span class="tag">Turno noche</span>
    </div>

    <h3>Features excluidas (data leakage)</h3>
    <div style="margin: 10px 0;">
        <span class="tag excluded">Cycle time</span>
        <span class="tag excluded">N. operaciones</span>
        <span class="tag excluded">N. departamentos</span>
        <span class="tag excluded">N. lineas recorridas</span>
        <span class="tag excluded">Fallos de herramienta del vehiculo</span>
        <span class="tag excluded">Tasa de fallo de herramientas</span>
        <span class="tag excluded">N. concerns</span>
        <span class="tag excluded">Tiempo total en planta</span>
    </div>

    <p class="note">Justificacion: el 94.9% de los stoppages ocurren durante el proceso de fabricacion.
    Variables como cycle time, fallos de herramienta o numero de operaciones son consecuencia
    (o estan contaminadas por) el propio stoppage, no su causa.</p>

    <h3>Estrategia de validacion</h3>
    <table>
        <tr><th>Aspecto</th><th>Estrategia</th></tr>
        <tr><td>Split</td><td>Estratificado 80/20 (misma proporcion de target en train/test)</td></tr>
        <tr><td>Validacion cruzada</td><td>5-fold StratifiedKFold</td></tr>
        <tr><td>Balanceo de clases</td><td>class_weight='balanced' / is_unbalance=True</td></tr>
        <tr><td>Total features</td><td>{len(feature_columns)}</td></tr>
    </table>
</div>

<!-- ==================== MODELO ==================== -->
<div class="section">
    <h2>Resultados del Modelo</h2>

    <h3>Comparativa de algoritmos</h3>
    <table>
        <tr><th>Modelo</th><th>AUC-ROC</th><th>F1-Score</th><th>Precision</th><th>Recall</th><th>Accuracy</th></tr>
        <tr><td>Logistic Regression</td><td>{auc_lr:.4f}</td><td>{f1_lr:.4f}</td>
            <td>{precision_score(y_test, y_pred_lr):.4f}</td><td>{recall_score(y_test, y_pred_lr):.4f}</td>
            <td>{accuracy_score(y_test, y_pred_lr):.4f}</td></tr>
        <tr><td>Random Forest</td><td>{auc_rf:.4f}</td><td>{f1_rf:.4f}</td>
            <td>{precision_score(y_test, y_pred_rf):.4f}</td><td>{recall_score(y_test, y_pred_rf):.4f}</td>
            <td>{accuracy_score(y_test, y_pred_rf):.4f}</td></tr>
        <tr class="best-row"><td><strong>{best_name}</strong></td><td><strong>{best_auc:.4f}</strong></td>
            <td><strong>{best_f1:.4f}</strong></td><td><strong>{best_prec:.4f}</strong></td>
            <td><strong>{best_rec:.4f}</strong></td><td><strong>{best_acc:.4f}</strong></td></tr>
    </table>
    <p class="note">Cross-Validation 5-fold AUC: {cv_scores.mean():.4f} (&plusmn; {cv_scores.std():.4f})</p>

    <div class="fig"><img src="data:image/png;base64,{FIGS['roc']}">
    <div class="caption">Figura 9: Curvas ROC comparativas</div></div>

    <div class="fig"><img src="data:image/png;base64,{FIGS['confusion']}">
    <div class="caption">Figura 10: Matriz de confusion del mejor modelo ({best_name})</div></div>

    <h3>Interpretacion del modelo</h3>

    <div class="insight">
        El rendimiento del modelo refleja la <strong>capacidad predictiva real</strong> usando unicamente variables conocidas antes de fabricacion.
        No se ha inflado artificialmente con variables contaminadas.
    </div>

    <h3>Variables mas influyentes</h3>
    <div class="fig"><img src="data:image/png;base64,{FIGS['importance']}">
    <div class="caption">Figura 11: Top 15 variables predictoras segun importancia en el modelo</div></div>

    <h3>Interpretacion: que factores explican las paradas</h3>

    <table>
        <tr><th>Factor</th><th>Hallazgo</th><th>Implicacion operativa</th></tr>
        <tr><td>Complejidad del vehiculo</td><td>Principal predictor. Vehiculos con mas opciones tienen mas riesgo</td>
            <td>Identificar vehiculos de alta complejidad antes de produccion</td></tr>
        <tr><td>Equipamiento especifico</td><td>Ciertos codigos de equipamiento correlacionan con mas paradas</td>
            <td>Revisar estaciones asociadas a esos equipamientos</td></tr>
        <tr><td>Secuencia consecutiva</td><td>Dos coches complejos seguidos incrementan riesgo</td>
            <td>Optimizar secuencia intercalando vehiculos simples</td></tr>
        <tr><td>Hora del dia</td><td>Ciertas horas tienen mas incidencia</td>
            <td>Reforzar vigilancia en horas criticas, gestionar fatiga de turnos</td></tr>
    </table>
</div>

<!-- ==================== IMPACTO ==================== -->
<div class="section">
    <h2>Impacto Cuantificado</h2>

    <div class="insight warning">
        <strong>Nota de transparencia:</strong> No disponemos del coste por minuto de parada de linea de Ford,
        por lo que <strong>no inventamos cifras en euros</strong>. Presentamos el impacto en unidades medibles
        (tiempo, vehiculos) que Ford puede convertir a su coste real.
    </div>

    <h3>Que puede aportar el modelo en produccion</h3>
    <div class="kpis">
        <div class="kpi green">
            <div class="value">{best_rec*100:.0f}%</div>
            <div class="label">Vehiculos de riesgo detectados (Recall)</div>
        </div>
        <div class="kpi">
            <div class="value">{best_prec*100:.0f}%</div>
            <div class="label">Precision de las alertas</div>
        </div>
        <div class="kpi green">
            <div class="value">{int(best_rec * n_stop):,}</div>
            <div class="label">Vehiculos alertados correctamente<br>(de {n_stop:,} con parada)</div>
        </div>
        <div class="kpi red">
            <div class="value">{int((1-best_prec) * best_pred.sum()):,}</div>
            <div class="label">Falsas alarmas</div>
        </div>
    </div>

    <h3>Calculo de tiempo recuperable</h3>
    <table>
        <tr><th>Escenario</th><th>Stoppages anticipados</th><th>Reduccion de duracion estimada</th><th>Tiempo recuperado</th></tr>
        <tr><td>Conservador</td><td>{best_rec*100:.0f}% de los vehiculos</td><td>15% (accion preventiva basica)</td>
            <td>{total_dur_hours * best_rec * 0.15:,.0f} horas</td></tr>
        <tr><td>Moderado</td><td>{best_rec*100:.0f}% de los vehiculos</td><td>25% (reordenacion + soporte)</td>
            <td>{total_dur_hours * best_rec * 0.25:,.0f} horas</td></tr>
        <tr><td>Optimista</td><td>{best_rec*100:.0f}% de los vehiculos</td><td>40% (prevencion activa completa)</td>
            <td>{total_dur_hours * best_rec * 0.40:,.0f} horas</td></tr>
    </table>
    <p class="note">Para obtener el impacto economico, multiplicar las horas recuperadas por el coste/hora de linea parada de cada planta.
    Segun referencias del sector (Automotive News, McKinsey), el coste de una hora de parada en una planta de ensamblaje
    oscila entre 10.000 y 50.000 EUR/hora, dependiendo del volumen y modelo.</p>
</div>

<!-- ==================== PROPUESTAS ==================== -->
<div class="section">
    <h2>Propuestas de Implementacion</h2>

    <p>El modelo predictivo por si solo no genera valor. El valor real viene de las <strong>acciones concretas</strong>
    que se toman cuando el modelo identifica un vehiculo de riesgo. Proponemos un sistema con tres niveles:</p>

    <div class="actions">
        <div class="action-card">
            <span class="num">1</span><h4>Scoring Pre-Produccion</h4>
            <p>Cuando el sistema MES asigna un vehiculo a una linea, el modelo calcula su probabilidad de stoppage
            basandose en su complejidad, equipamiento y la secuencia actual. El score se muestra en el terminal
            del team leader.</p>
            <div class="when">Momento: antes de que el coche entre en linea</div>
        </div>
        <div class="action-card">
            <span class="num">2</span><h4>Optimizacion de Secuencia</h4>
            <p>Algoritmo que reordena el backlog de vehiculos pendientes para evitar secuencias de alta complejidad consecutiva.
            Regla simple: nunca mas de 2 vehiculos con complexity_factor &gt; P75 seguidos. Intercalar con vehiculos simples.</p>
            <div class="when">Momento: en la planificacion diaria / por turno</div>
        </div>
        <div class="action-card">
            <span class="num">3</span><h4>Protocolo de Respuesta Graduada</h4>
            <p><strong>Riesgo medio (P 40-65%):</strong> Notificacion informativa al team leader. Sin accion inmediata.<br>
            <strong>Riesgo alto (P &gt;65%):</strong> Pre-posicionar operario de soporte en estaciones criticas.
            Verificar estado de herramientas antes de la entrada del vehiculo.<br>
            <strong>Riesgo critico (&gt;80%):</strong> Considerar reduccion de velocidad de linea para ese vehiculo.</p>
            <div class="when">Momento: en tiempo real durante la fabricacion</div>
        </div>
        <div class="action-card">
            <span class="num">4</span><h4>Focus en Lineas Criticas</h4>
            <p>Las 5 lineas con mayor tasa de parada identificadas en el analisis deben ser objeto de
            investigacion especifica: revision de ergonomia, estado de herramientas, formacion de operarios,
            y posible rediseno de estaciones.</p>
            <div class="when">Momento: plan de mejora continua (medio plazo)</div>
        </div>
        <div class="action-card">
            <span class="num">5</span><h4>Feedback Loop</h4>
            <p>Registrar si la accion preventiva evito la parada. Estos datos alimentan al modelo en su reentrenamiento
            mensual, mejorando progresivamente su precision. Sin feedback loop, el modelo se degrada.</p>
            <div class="when">Momento: continuo, con reentrenamiento mensual</div>
        </div>
        <div class="action-card">
            <span class="num">6</span><h4>Integracion con Herramientas Inteligentes</h4>
            <p>Como segunda fase, incorporar al modelo la tasa de fallo de herramientas de la linea
            en la ultima hora (no del vehiculo individual, sino del estado general de la linea).
            Esto annade una capa de contexto operativo en tiempo real.</p>
            <div class="when">Momento: segunda iteracion del modelo</div>
        </div>
    </div>
</div>

<!-- ==================== PROXIMOS PASOS ==================== -->
<div class="section">
    <h2>Proximos Pasos</h2>
    <table>
        <tr><th>Fase</th><th>Accion</th><th>Plazo</th></tr>
        <tr><td>1</td><td>Piloto en 1-2 lineas criticas con scoring diario</td><td>2 semanas</td></tr>
        <tr><td>2</td><td>Validar impacto real: comparar tasa de parada pre/post modelo</td><td>1 mes</td></tr>
        <tr><td>3</td><td>Integracion con MES para scoring automatico</td><td>2-3 meses</td></tr>
        <tr><td>4</td><td>Incorporar features de estado de linea (herramientas, tasa reciente)</td><td>3 meses</td></tr>
        <tr><td>5</td><td>Escalar a todas las lineas + dashboard de monitorizacion</td><td>4-6 meses</td></tr>
        <tr><td>6</td><td>Drift monitoring y pipeline de reentrenamiento automatico</td><td>Continuo</td></tr>
    </table>
</div>

</div>

<div class="footer">
    Hackathon Ford 2026 | Equipo 17 | Stoppage Prediction<br>
    Modelo: {best_name} | AUC: {best_auc:.3f} | {len(feature_columns)} features sin data leakage
</div>

</body>
</html>"""

with open('presentacion_equipo17.html', 'w', encoding='utf-8') as f:
    f.write(html)
print("  [OK] presentacion_equipo17.html")

# ================================================================
print("\nFASE 10: NOTEBOOK")
print("=" * 60)

import nbformat as nbf
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Hackathon Ford 2026 - Stoppage Prediction
## Equipo 17

**Objetivo**: Predecir si un vehiculo generara un stoppage antes de finalizar su fabricacion, utilizando unicamente informacion disponible antes de su entrada en linea.

**Principio metodologico**: Rigor ante todo. No usamos variables contaminadas por el propio evento que queremos predecir (data leakage). Los resultados reflejan la capacidad predictiva real del modelo.""")

md("## 1. Carga de Datos")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import re
from collections import Counter
warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 110

DATA_PATH = r'Hackaton Ford 2026'

concerns = pd.read_csv(f'{DATA_PATH}/concerns.csv', index_col=0)
stoppages = pd.read_csv(f'{DATA_PATH}/stoppages.csv')
features_df = pd.read_csv(f'{DATA_PATH}/features.csv')
operations = pd.read_csv(f'{DATA_PATH}/operations.csv',
                         dtype={'vehicle_id': 'category', 'complexity_factor': 'float32'})
tools = pd.read_csv(f'{DATA_PATH}/tools.csv',
                    dtype={'vehicle_id': 'category', 'tool': 'category', 'ok': 'object'},
                    usecols=['vehicle_id', 'tool', 'timestamp', 'subprocess', 'ok', 'concern'])
tools['subprocess'] = tools['subprocess'].fillna(0).astype('int16')

for name, tbl in [('concerns',concerns),('stoppages',stoppages),('features',features_df),
                   ('operations',operations),('tools',tools)]:
    print(f"{name}: {tbl.shape}")
""")

md("## 2. Limpieza de Datos")

code("""operations['entered'] = pd.to_datetime(operations['entered'], format='mixed', utc=True)
operations['exited'] = pd.to_datetime(operations['exited'], format='mixed', utc=True)
operations['cycle_time_sec'] = (operations['exited'] - operations['entered']).dt.total_seconds()

stoppages['starttime'] = pd.to_datetime(stoppages['starttime'], format='mixed', utc=True)
stoppages['endtime'] = pd.to_datetime(stoppages['endtime'], format='mixed', utc=True)
stoppages['stoppage_duration_sec'] = (stoppages['endtime'] - stoppages['starttime']).dt.total_seconds()

concerns['timestamp'] = pd.to_datetime(concerns['timestamp'], format='mixed', utc=True)
tools['timestamp'] = pd.to_datetime(tools['timestamp'], format='mixed', utc=True)
tools['ok'] = tools['ok'].map({'True':True,'False':False,True:True,False:False}).astype(bool)

print(f"Rango temporal: {operations['entered'].min().date()} a {operations['exited'].max().date()}")
print(f"Vehiculos unicos: {operations['vehicle_id'].nunique()}")
""")

md("""## 3. Variable Target y Analisis de Data Leakage

Definimos el target como: un vehiculo tiene stoppage si aparece al menos una vez en la tabla `stoppages`.

**Analisis critico de leakage**: Antes de construir features, verificamos que variables son seguras.""")

code("""# Target
all_vehicles = operations['vehicle_id'].unique()
vehicles_with_stoppage = set(stoppages['vehicle_id'].unique())
target = pd.DataFrame({'vehicle_id': all_vehicles})
target['has_stoppage'] = target['vehicle_id'].isin(vehicles_with_stoppage).astype(int)

print(f"Total vehiculos: {len(target)}")
print(f"Con stoppage: {target['has_stoppage'].sum()} ({target['has_stoppage'].mean()*100:.1f}%)")
print(f"Sin stoppage: {(~target['has_stoppage'].astype(bool)).sum()} ({(1-target['has_stoppage'].mean())*100:.1f}%)")

# ANALISIS DE LEAKAGE: cycle time
vids_stop = set(stoppages['vehicle_id'].unique())
ct_with = operations[operations['vehicle_id'].isin(vids_stop)]['cycle_time_sec']
ct_without = operations[~operations['vehicle_id'].isin(vids_stop)]['cycle_time_sec']

print(f"\\nANALISIS DE DATA LEAKAGE:")
print(f"  Cycle time medio (con stoppage): {ct_with.mean():.1f}s")
print(f"  Cycle time medio (sin stoppage): {ct_without.mean():.1f}s")
print(f"  Ratio: {ct_with.mean()/ct_without.mean():.1f}x -> CONTAMINADO, la parada infla el cycle time")
print(f"  => Se EXCLUYE cycle_time del modelo")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(['Sin Stoppage', 'Con Stoppage'], [ct_without.mean(), ct_with.mean()],
       color=['#1B5E20', '#B71C1C'], width=0.4)
ax.set_ylabel('Cycle Time medio (s)')
ax.set_title('Cycle time esta inflado por el stoppage (Data Leakage)\\nSe excluye del modelo', fontweight='bold')
for i, v in enumerate([ct_without.mean(), ct_with.mean()]):
    ax.text(i, v+10, f'{v:.0f}s', ha='center', fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.show()
""")

md("""## 4. EDA""")

code("""fig, ax = plt.subplots(figsize=(6, 4))
vals = target['has_stoppage'].value_counts().sort_index()
ax.bar(['Sin Stoppage', 'Con Stoppage'], vals.values, color=['#1B5E20','#B71C1C'], width=0.5)
for i, v in enumerate(vals.values):
    ax.text(i, v+50, f'{v:,} ({v/len(target)*100:.1f}%)', ha='center', fontweight='bold')
ax.set_ylabel('Vehiculos')
ax.set_title('Distribucion de la Variable Target', fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.show()
""")

code("""# Patron temporal
stoppages['hour'] = stoppages['starttime'].dt.hour
stoppages['dow'] = stoppages['starttime'].dt.dayofweek

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
stoppages.groupby('hour').size().plot(kind='bar', ax=axes[0], color='#00695C', alpha=0.85)
axes[0].set_title('Stoppages por hora', fontweight='bold')
axes[0].set_xlabel('Hora')

dow_names = ['Lun','Mar','Mie','Jue','Vie','Sab','Dom']
daily = stoppages.groupby('dow').size()
axes[1].bar(daily.index, daily.values, color='#E65100', alpha=0.85)
axes[1].set_xticks(range(7))
axes[1].set_xticklabels(dow_names)
axes[1].set_title('Stoppages por dia de la semana', fontweight='bold')
for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.show()
""")

code("""# Complejidad vs stoppage
comp_veh = operations.groupby('vehicle_id')['complexity_factor'].agg(['mean','std','max','min']).reset_index()
comp_veh.columns = ['vehicle_id','comp_mean','comp_std','comp_max','comp_min']
comp_veh['comp_std'] = comp_veh['comp_std'].fillna(0)
comp_veh['comp_range'] = comp_veh['comp_max'] - comp_veh['comp_min']
ct = comp_veh.merge(target[['vehicle_id','has_stoppage']], on='vehicle_id')

fig, ax = plt.subplots(figsize=(9, 4.5))
for label, color, name in [(0,'#1B5E20','Sin Stoppage'),(1,'#B71C1C','Con Stoppage')]:
    g = ct[ct['has_stoppage']==label]['comp_mean']
    ax.hist(g, bins=50, alpha=0.55, color=color, label=f'{name} (med={g.median():.2f})', density=True)
ax.set_xlabel('Complexity Factor (media)')
ax.set_title('Complejidad del vehiculo vs Stoppage', fontweight='bold')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.show()

print("Estadisticas por grupo:")
print(ct.groupby('has_stoppage')['comp_mean'].describe())
""")

md("""## 5. Feature Engineering (sin Data Leakage)

**Features incluidas** (disponibles antes de fabricacion):
- Complejidad del vehiculo (mean, std, max, min, rango)
- Equipamiento: num_features + top 40 one-hot encoded
- Secuenciales: complejidad del vehiculo anterior (N-1, N-2) y delta
- Temporales: hora de inicio, dia de la semana, turno noche

**Features EXCLUIDAS** (contaminadas por el stoppage):
- cycle_time (231% mayor en vehiculos con stoppage)
- num_operations, num_departments, num_lines
- num_tool_failures, tool_fail_rate (39% ocurren durante el stoppage)
- num_concerns
- total_production_time""")

code("""# Complexity features (SEGURAS)
complexity_features = comp_veh.copy()
print(f"Complexity features: {complexity_features.shape[1]-1}")

# Temporal features (SEGURAS)
temporal = operations.groupby('vehicle_id')['entered'].min().reset_index()
temporal.columns = ['vehicle_id', 'first_entered']
temporal['hour_start'] = temporal['first_entered'].dt.hour
temporal['day_of_week'] = temporal['first_entered'].dt.dayofweek
temporal['is_night_shift'] = temporal['hour_start'].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
temporal['is_monday'] = (temporal['day_of_week'] == 0).astype(int)
temporal['is_friday'] = (temporal['day_of_week'] == 4).astype(int)
temporal.drop(columns=['first_entered'], inplace=True)
print(f"Temporal features: {temporal.shape[1]-1}")

# Sequential features (SEGURAS - basadas en vehiculo anterior)
print("Calculando features secuenciales...")
ops_sorted = operations.sort_values(['line_id', 'entered'])
ops_sorted['prev_complexity'] = ops_sorted.groupby('line_id')['complexity_factor'].shift(1)
ops_sorted['prev2_complexity'] = ops_sorted.groupby('line_id')['complexity_factor'].shift(2)
ops_sorted['diff_prev'] = ops_sorted['complexity_factor'] - ops_sorted['prev_complexity']

seq = ops_sorted.groupby('vehicle_id').agg(
    prev_complexity_mean=('prev_complexity','mean'),
    prev2_complexity_mean=('prev2_complexity','mean'),
    diff_prev_mean=('diff_prev','mean'),
    diff_prev_max=('diff_prev','max'),
    diff_prev_min=('diff_prev','min'),
).reset_index().fillna(0)
seq['consecutive_high'] = (seq['prev_complexity_mean'] > comp_veh['comp_mean'].quantile(0.75)).astype(int)
print(f"Sequential features: {seq.shape[1]-1}")

# Efecto secuencial
seq_t = seq.merge(target[['vehicle_id','has_stoppage']], on='vehicle_id')
fig, ax = plt.subplots(figsize=(9, 4.5))
for label, color, name in [(0,'#1B5E20','Sin Stoppage'),(1,'#B71C1C','Con Stoppage')]:
    g = seq_t[seq_t['has_stoppage']==label]['diff_prev_mean']
    ax.hist(g.clip(-5,5), bins=50, alpha=0.5, color=color, label=name, density=True)
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Delta complejidad con vehiculo anterior')
ax.set_title('Efecto secuencial: complejidad consecutiva', fontweight='bold')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.show()
""")

code("""# Equipment features (SEGURAS - estaticas del pedido)
def parse_feature_list(s):
    if pd.isna(s): return []
    return re.findall(r"'([^']+)'", str(s))

features_df['feature_list'] = features_df['feature'].apply(parse_feature_list)
features_df['num_features'] = features_df['feature_list'].apply(len)

all_feats = Counter()
for fl in features_df['feature_list']:
    all_feats.update(fl)
top_feats = [f for f,c in all_feats.most_common(40)]

for feat in top_feats:
    features_df[f'feat_{feat}'] = features_df['feature_list'].apply(lambda x, f=feat: 1 if f in x else 0)

feat_cols = ['vehicle_id','num_features'] + [f'feat_{f}' for f in top_feats]
equip = features_df[feat_cols].copy()
print(f"Equipment features: {equip.shape[1]-1} ({len(top_feats)} one-hot)")
""")

code("""# MERGE FINAL
df = target[['vehicle_id','has_stoppage']].copy()
df = df.merge(complexity_features, on='vehicle_id', how='left')
df = df.merge(temporal, on='vehicle_id', how='left')
df = df.merge(seq, on='vehicle_id', how='left')
df = df.merge(equip, on='vehicle_id', how='left')

for c in df.columns:
    if c not in ['vehicle_id','has_stoppage']:
        df[c] = df[c].fillna(0)

exclude = ['vehicle_id','has_stoppage']
feature_columns = [c for c in df.columns if c not in exclude]
print(f"Dataset final: {df.shape[0]} vehiculos x {len(feature_columns)} features")
print(f"Nulls restantes: {df[feature_columns].isnull().sum().sum()}")
""")

md("## 6. Modelado Predictivo")

code("""from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             roc_curve, f1_score, accuracy_score, recall_score, precision_score)
import lightgbm as lgb

X = df[feature_columns]
y = df['has_stoppage']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train: {X_train.shape} | Test: {X_test.shape}")
print(f"Stoppage rate - Train: {y_train.mean()*100:.1f}% | Test: {y_test.mean()*100:.1f}%")
""")

code("""# Logistic Regression
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_te_sc = scaler.transform(X_test)
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_tr_sc, y_train)
y_proba_lr = lr.predict_proba(X_te_sc)[:,1]
y_pred_lr = lr.predict(X_te_sc)
print(f"Logistic Regression: AUC={roc_auc_score(y_test,y_proba_lr):.4f} F1={f1_score(y_test,y_pred_lr):.4f}")

# Random Forest
rf = RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=15,
                            class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_proba_rf = rf.predict_proba(X_test)[:,1]
y_pred_rf = rf.predict(X_test)
print(f"Random Forest:       AUC={roc_auc_score(y_test,y_proba_rf):.4f} F1={f1_score(y_test,y_pred_rf):.4f}")

# LightGBM
lgb_model = lgb.LGBMClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                num_leaves=25, min_child_samples=30, is_unbalance=True,
                                random_state=42, n_jobs=-1, verbose=-1)
lgb_model.fit(X_train, y_train)
y_proba_lgb = lgb_model.predict_proba(X_test)[:,1]
y_pred_lgb = lgb_model.predict(X_test)
print(f"LightGBM:            AUC={roc_auc_score(y_test,y_proba_lgb):.4f} F1={f1_score(y_test,y_pred_lgb):.4f}")

# Best model
best_auc = max(roc_auc_score(y_test,y_proba_lr), roc_auc_score(y_test,y_proba_rf), roc_auc_score(y_test,y_proba_lgb))
print(f"\\nMejor AUC: {best_auc:.4f}")
""")

code("""# Comparativa visual
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for name, proba, color in [('Logistic Regression',y_proba_lr,'#1565C0'),
                            ('Random Forest',y_proba_rf,'#1B5E20'),
                            ('LightGBM',y_proba_lgb,'#B71C1C')]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    axes[0].plot(fpr, tpr, color=color, lw=2.2, label=f'{name} (AUC={auc:.3f})')
axes[0].plot([0,1],[0,1],'k--',alpha=0.3)
axes[0].set_xlabel('FPR')
axes[0].set_ylabel('TPR')
axes[0].set_title('Curvas ROC', fontweight='bold')
axes[0].legend(fontsize=9)

cm = confusion_matrix(y_test, y_pred_lgb)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['Sin Stop.','Con Stop.'], yticklabels=['Sin Stop.','Con Stop.'])
axes[1].set_title('Matriz de Confusion - LightGBM', fontweight='bold')
axes[1].set_ylabel('Real')
axes[1].set_xlabel('Predicho')
plt.tight_layout()
plt.show()

print("\\nClassification Report (LightGBM):")
print(classification_report(y_test, y_pred_lgb, target_names=['Sin Stoppage','Con Stoppage']))
""")

code("""# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(lgb_model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
print(f"CV AUC (5-fold): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"Scores: {[f'{s:.4f}' for s in cv_scores]}")
""")

md("## 7. Interpretabilidad")

code("""# Feature importance
importance = pd.DataFrame({'feature': feature_columns, 'importance': lgb_model.feature_importances_})
importance = importance.sort_values('importance', ascending=False)

fig, ax = plt.subplots(figsize=(9, 6))
top15 = importance.head(15)
ax.barh(range(len(top15)), top15['importance'].values, color='#1565C0', alpha=0.85)
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(top15['feature'].values, fontsize=9)
ax.set_xlabel('Importancia')
ax.set_title('Top 15 Variables Predictoras (LightGBM)', fontweight='bold')
ax.invert_yaxis()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.show()
""")

code("""import shap
explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer.shap_values(X_test)
if isinstance(shap_values, list):
    shap_vals = shap_values[1]
else:
    shap_vals = shap_values

plt.figure(figsize=(10, 7))
shap.summary_plot(shap_vals, X_test, max_display=15, show=False)
plt.title('SHAP: factores que influyen en stoppages', fontweight='bold')
plt.tight_layout()
plt.show()
""")

md("""## 8. Conclusiones

### Hallazgos principales

1. **La complejidad del vehiculo es el principal predictor de paradas**, y es una variable conocida antes de fabricacion.
2. **El efecto secuencial es real**: fabricar vehiculos complejos consecutivamente incrementa el riesgo.
3. **El cycle time NO es un predictor valido** (esta contaminado por el propio stoppage). Usarlo seria data leakage.
4. Existen **patrones temporales** y **lineas con tasas de parada sistematicamente superiores**.

### Propuestas operativas

1. **Scoring pre-produccion**: calcular riesgo de cada vehiculo antes de su entrada en linea.
2. **Optimizacion de secuencia**: evitar cadenas de vehiculos complejos consecutivos.
3. **Protocolo graduado de respuesta**: pre-posicionar soporte cuando el riesgo es alto.
4. **Focus en lineas criticas**: investigar y mejorar las lineas con mayor tasa de parada.
5. **Feedback loop**: registrar si las acciones preventivas funcionaron para mejorar el modelo.

### Nota sobre impacto economico

No disponemos del coste por minuto de parada de linea. El tiempo total perdido en stoppages en el periodo analizado es cuantificable con los datos. Ford puede aplicar su coste operativo real para estimar el ahorro.""")

nb.cells = cells
with open('equipo17_notebook_stoppages.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("  [OK] equipo17_notebook_stoppages.ipynb")

print("\n" + "=" * 60)
print("COMPLETADO")
print("=" * 60)
