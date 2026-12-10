# =====================================================================
# Twinning literature data: linear regression + year-wise analysis
# Google Colab ready. Step 1: run this cell, upload linear_regression.xlsx when asked.
# =====================================================================
import pandas as pd, numpy as np, matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

try:
    from google.colab import files
    up = files.upload()
    FILE = list(up.keys())[0]
except Exception:
    FILE = 'linear_regression.xlsx'      # local fallback

# ---------------- STEP 1: load -----------------------------------------
df = pd.read_excel(FILE)
P  = ['Pheno_Suppression', 'Pheno_Modification', 'Pheno_Mechanism']
NAMES = {'Pheno_Suppression':'Suppression', 'Pheno_Modification':'Modification',
         'Pheno_Mechanism':'Mechanistic debate'}
COL = {'Pheno_Suppression':'#d62728', 'Pheno_Modification':'#1f77b4', 'Pheno_Mechanism':'#2ca02c'}
print('Raw rows:', len(df))

# ---------------- STEP 2: clean ----------------------------------------
c = df.dropna(subset=P + ['Pheno_Count'])          # drop rows with no phenomenon labels
c = c[c.Year <= 2026].copy()                       # drop impossible years (e.g. 2043, 2084)
print('Rows used:', len(c), '| Year range:', c.Year.min(), '-', c.Year.max())
assert (c[P].sum(axis=1) == c.Pheno_Count).all()   # Pheno_Count = sum of the 3 flags

# ---------------- STEP 3: simple linear regression ---------------------
# Pheno_Count = b0 + b1 * phenomenon   (one regression per phenomenon)
y = c['Pheno_Count']
rows, models = [], {}
for p in P:
    m = sm.OLS(y, sm.add_constant(c[p])).fit()
    models[p] = m
    rows.append(dict(Phenomenon=NAMES[p], Intercept=m.params['const'], Slope=m.params[p],
                     R2=m.rsquared, r=np.sqrt(m.rsquared)*np.sign(m.params[p]),
                     p_value=m.pvalues[p], RMSE=np.sqrt(m.mse_resid)))
reg = pd.DataFrame(rows).round(4)
print('\nSIMPLE REGRESSION RESULTS\n', reg.to_string(index=False))

# ---------------- STEP 4: multiple regression (standardised) ----------
Xs = (c[P] - c[P].mean()) / c[P].std()
ys = (y - y.mean()) / y.std()
ms = sm.OLS(ys, sm.add_constant(Xs)).fit()
print('\nSTANDARDISED BETAS (all three together), R2 =', round(ms.rsquared, 3))
print(ms.params.drop('const').rename(NAMES).round(3))
print('\nCorrelation between phenomena:\n', c[P].rename(columns=NAMES).corr().round(3))

# ---------------- FIGURE 1: scatter + regression lines ----------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
rng = np.random.default_rng(0)
for a, p in zip(ax, P):
    xj = c[p] + rng.normal(0, 0.04, len(c)); yj = y + rng.normal(0, 0.06, len(c))
    a.scatter(xj, yj, alpha=.45, color=COL[p], s=22)
    xx = np.array([0, 1]); m = models[p]
    a.plot(xx, m.params['const'] + m.params[p]*xx, 'k-', lw=2)
    a.set_title(f"{NAMES[p]}\nR² = {m.rsquared:.3f}, slope = {m.params[p]:.2f}")
    a.set_xlabel('Present (1) / absent (0)  [jittered]'); a.set_xticks([0, 1]); a.set_yticks([1, 2, 3])
ax[0].set_ylabel('Pheno_Count (total phenomena per paper)')
plt.tight_layout(); plt.savefig('fig1_regression_lines.png', dpi=300); plt.show()

# ---------------- FIGURE 2: predictive power (R2) ----------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].bar([NAMES[p] for p in P], [models[p].rsquared for p in P], color=[COL[p] for p in P])
for i, p in enumerate(P): ax[0].text(i, models[p].rsquared + .01, f"{models[p].rsquared:.3f}", ha='center')
ax[0].set_ylabel('R²'); ax[0].set_title('Variance in Pheno_Count explained')
ax[1].bar([NAMES[p] for p in P], [np.sqrt(models[p].mse_resid) for p in P], color=[COL[p] for p in P])
ax[1].set_ylabel('RMSE (lower = better)'); ax[1].set_title('Prediction error')
plt.tight_layout(); plt.savefig('fig2_R2_RMSE.png', dpi=300); plt.show()

# ---------------- FIGURE 3: residual plots ------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, p in zip(ax, P):
    m = models[p]
    a.scatter(m.fittedvalues + rng.normal(0, .01, len(c)), m.resid, alpha=.45, color=COL[p], s=20)
    a.axhline(0, color='k', lw=1); a.set_title(NAMES[p] + ' residuals'); a.set_xlabel('Fitted')
ax[0].set_ylabel('Residual'); plt.tight_layout(); plt.savefig('fig3_residuals.png', dpi=300); plt.show()

# ---------------- STEP 5: year-wise analysis ---------------------------
yearly = c.groupby('Year')[P].sum()
yearly = yearly.reindex(range(int(c.Year.min()), int(c.Year.max()) + 1), fill_value=0)
yearly['Papers'] = c.groupby('Year').size().reindex(yearly.index, fill_value=0)
yearly.to_csv('yearly_counts.csv')

# FIGURE 4: yearly counts (lines) + cumulative
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for p in P:
    ax[0].plot(yearly.index, yearly[p], marker='o', ms=3, color=COL[p], label=NAMES[p])
    ax[1].plot(yearly.index, yearly[p].cumsum(), lw=2, color=COL[p], label=NAMES[p])
ax[0].set_title('Papers per year by phenomenon'); ax[1].set_title('Cumulative papers')
for a in ax: a.set_xlabel('Year'); a.set_ylabel('Number of papers'); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('fig4_yearwise.png', dpi=300); plt.show()

# FIGURE 5: stacked by period
bins = [1949, 1999, 2009, 2014, 2019, 2026]
labels = ['≤1999', '2000–09', '2010–14', '2015–19', '2020–24']
c['Period'] = pd.cut(c.Year, bins, labels=labels)
per = c.groupby('Period', observed=True)[P].sum().rename(columns=NAMES)
per.plot(kind='bar', stacked=False, color=[COL[p] for p in P], figsize=(8, 4.5), rot=0)
plt.ylabel('Papers'); plt.title('Phenomena studied by period'); plt.tight_layout()
plt.savefig('fig5_period.png', dpi=300); plt.show()
print('\nBY PERIOD\n', per)

# ---------------- STEP 6: trend regression (Year as predictor) ---------
# (a) paper-level: is a phenomenon more/less likely to be studied as years go by?
# (b) yearly totals (2000+): count per year ~ Year
print('\nTREND TESTS')
trend = []
for p in P:
    m = sm.OLS(c[p], sm.add_constant(c['Year'])).fit()
    sl, ic, r, pv, se = stats.linregress(yearly.loc[2000:].index, yearly.loc[2000:, p])
    trend.append(dict(Phenomenon=NAMES[p], share_slope_per_yr=m.params['Year'], share_p=m.pvalues['Year'],
                      share_R2=m.rsquared, count_slope_2000plus=sl, count_p_2000plus=pv))
print(pd.DataFrame(trend).round(4).to_string(index=False))
print('\nTOTAL papers by phenomenon:\n', c[P].sum().rename(NAMES))
print('Share of papers (%):\n', (c[P].mean()*100).round(1).rename(NAMES))

# ---------------- STEP 7: uncertainty (CV + bootstrap) -> FIGURE 6 -----
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
rng2 = np.random.default_rng(42); unc = []
for p in P:
    X = c[[p]].values; yy = y.values
    r2s, maes = [], []
    for rep in range(20):                                   # 5-fold CV repeated 20 times
        pr = cross_val_predict(LinearRegression(), X, yy, cv=KFold(5, shuffle=True, random_state=rep))
        r2s.append(r2_score(yy, pr)); maes.append(mean_absolute_error(yy, pr))
    bs = []
    for _ in range(5000):                                   # bootstrap R2 (5000 resamples)
        i = rng2.integers(0, len(c), len(c))
        if X[i, 0].std() > 0: bs.append(np.corrcoef(X[i, 0], yy[i])[0, 1] ** 2)
    lo, hi = np.percentile(bs, [2.5, 97.5]); m = models[p]; ci = m.conf_int().loc[p]
    unc.append(dict(Phenomenon=NAMES[p], R2=m.rsquared, R2_lo=lo, R2_hi=hi, CV_R2=np.mean(r2s),
                    CV_MAE=np.mean(maes), slope=m.params[p], slope_lo=ci[0], slope_hi=ci[1]))
unc = pd.DataFrame(unc); print('\nUNCERTAINTY\n', unc.round(3).to_string(index=False))
unc.to_csv('uncertainty_results.csv', index=False)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for i, r in unc.iterrows():
    col = COL[P[i]]; ax.bar(i, r.R2, color=col, alpha=.85)
    ax.errorbar(i, r.R2, yerr=[[r.R2 - r.R2_lo], [r.R2_hi - r.R2]], color='k', capsize=6)
    ax.scatter(i, r.CV_R2, marker='D', color='k', zorder=5, label='5-fold CV R² (mean of 20 repeats)' if i == 0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels(unc.Phenomenon); ax.set_ylabel('R²')
ax.set_title('R² with 95% bootstrap CI and cross-validated R²'); ax.legend(loc='upper right')
plt.tight_layout(); plt.savefig('fig6_uncertainty.png', dpi=300); plt.show()

# Save results
reg.to_csv('regression_results.csv', index=False)
try:
    for f in ['fig1_regression_lines.png','fig2_R2_RMSE.png','fig3_residuals.png','fig4_yearwise.png',
              'fig5_period.png','fig6_uncertainty.png','uncertainty_results.csv','regression_results.csv','yearly_counts.csv']:
        files.download(f)
except Exception: pass
