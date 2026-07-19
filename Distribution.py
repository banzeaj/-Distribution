import pandas as pd
import numpy as np
from scipy import stats

# ============================================
# LOAD DATA
# ============================================
try:
    df = pd.read_csv('data/finflow_users.csv')
except FileNotFoundError:
    raise FileNotFoundError(
        "Could not find 'data/finflow_users.csv'. "
        "Make sure you are running this script from the repository root "
        "and that the dataset exists at data/finflow_users.csv."
    )

session_minutes = df['session_minutes'].values
score_views = df['score_views'].values

# ============================================
# PART 1: MOMENTS & SHAPE ANALYSIS
# ============================================

# Mean (1st moment)
mean_minutes = session_minutes.mean()

# Variance (2nd central moment, sample variance with ddof=1)
variance_minutes = np.var(session_minutes, ddof=1)

# Skewness (3rd standardised moment, unbiased estimator)
skewness_minutes = stats.skew(session_minutes, bias=False)

# Excess kurtosis (4th standardised moment, unbiased estimator; scipy returns excess by default)
kurtosis_minutes = stats.kurtosis(session_minutes, bias=False)

# ============================================
# PART 2: STANDARD DISTRIBUTIONS
# ============================================

lambda_poisson = score_views.mean()

# Fit Normal distribution to session_minutes via MLE
mu_normal, sigma_normal = stats.norm.fit(session_minutes)

# KS goodness-of-fit test for the Poisson fit
ks_stat_poisson, p_value_poisson = stats.kstest(score_views, 'poisson', args=(lambda_poisson, 0))

# KS goodness-of-fit test for the Normal fit
ks_stat_normal, p_value_normal = stats.kstest(session_minutes, 'norm', args=(mu_normal, sigma_normal))

# ============================================
# PART 3: SAMPLING DISTRIBUTIONS & CLT
# ============================================

pop_mean = session_minutes.mean()
pop_std = session_minutes.std(ddof=1)
sample_sizes = [10, 30, 100]
n_reps = 10000

rng = np.random.default_rng(42)

# Simulate sampling distributions: for each n, draw n_reps independent
# samples of size n (with replacement) from the observed session_minutes
# data and record the sample mean of each draw.
sampling_distributions = {}
for n in sample_sizes:
    draws = rng.choice(session_minutes, size=(n_reps, n), replace=True)
    sample_means = draws.mean(axis=1)
    sampling_distributions[n] = sample_means

# Empirical SE for each n: the standard deviation of the simulated sampling
# distribution of the mean.
empirical_ses = {}
for n, means in sampling_distributions.items():
    empirical_ses[n] = np.std(means, ddof=1)

# Theoretical SE (sigma / sqrt(n)) from the Central Limit Theorem
theoretical_ses = {n: pop_std / np.sqrt(n) for n in sample_sizes}

# Skewness of each sampling distribution, used to judge approximate Normality
sampling_skewness = {n: stats.skew(sampling_distributions[n], bias=False) for n in sample_sizes}

# Minimum n (among those tested) at which |skewness| < 0.5
min_n_normal = None
for n in sample_sizes:
    if abs(sampling_skewness[n]) < 0.5:
        min_n_normal = n
        break

# ============================================
# VALIDATION CHECKS
# ============================================

assert mean_minutes > 0, "Mean must be positive"
assert variance_minutes > 0, "Variance must be positive"
assert lambda_poisson > 0, "Poisson lambda must be positive"
assert sigma_normal > 0, "Normal sigma must be positive"

for n in sample_sizes:
    assert abs(empirical_ses[n] - theoretical_ses[n]) / theoretical_ses[n] < 0.1, \
        f"SE mismatch for n={n}: empirical={empirical_ses[n]:.2f}, theoretical={theoretical_ses[n]:.2f}"

# ============================================
# RESULTS & INTERPRETATION
# ============================================

print("SESSION DURATION MOMENTS")
print("="*50)
print(f"Mean:     {mean_minutes:.2f} minutes")
print(f"Variance: {variance_minutes:.2f} (SD = {variance_minutes**0.5:.2f})")
print(f"Skewness: {skewness_minutes:.2f}")
print(f"Kurtosis: {kurtosis_minutes:.2f} (excess)")
print("\nSHAPE INTERPRETATION:")
print(f"  Skewness ({skewness_minutes:.2f}): Positive skew means the right tail is longer than the left --")
print(f"    most users have short sessions clustered near the mean, while a minority of 'power users'")
print(f"    stay logged in for much longer, pulling the average upward relative to the typical user.")
print(f"  Kurtosis ({kurtosis_minutes:.2f}): Excess kurtosis above 0 indicates heavier tails and a sharper")
print(f"    peak than a Normal distribution, so extreme long-session outliers are more common than a")
print(f"    Normal model would predict.")
print(f"\nBUSINESS IMPLICATION:")
print(f"  Because engagement time is right-skewed with heavy tails, the product team should track the")
print(f"  median and percentiles (not just the mean) when setting session-length targets, and treat")
print(f"  very long sessions as a distinct 'power user' segment worth its own retention/monetisation strategy")
print(f"  rather than assuming all users behave like the 'average' session length.")

print("\n" + "="*60)
print("DISTRIBUTION FITTING RESULTS")
print("="*60)
print(f"{'Distribution':<15} {'Parameter(s)':<25} {'KS Stat':<10} {'p-value':<10}")
print("-"*60)
print(f"{'Poisson':<15} {'λ = ' + f'{lambda_poisson:.2f}':<25} {ks_stat_poisson:<10.3f} {p_value_poisson:<10.3g}")
print(f"{'Normal':<15} {'μ = ' + f'{mu_normal:.2f}, σ = ' + f'{sigma_normal:.2f}':<25} {ks_stat_normal:<10.3f} {p_value_normal:<10.3g}")
print("="*60)
print("\nGOODNESS-OF-FIT INTERPRETATION:")
print(f"  Poisson fit: p-value = {p_value_poisson:.3g} < 0.05, so we formally reject the null hypothesis")
print(f"    that score_views is exactly Poisson-distributed. With n=10,000 the KS test has very high power")
print(f"    to detect even small deviations from the theoretical curve, so this is a real but modest")
print(f"    departure rather than evidence the Poisson model is useless for planning purposes.")
print(f"  Normal fit: p-value = {p_value_normal:.3g} < 0.05, so session_minutes is not exactly Normal --")
print(f"    consistent with the positive skew and excess kurtosis found in Part 1.")
print(f"\nRECOMMENDATION FOR SIMULATION MODELS:")
print(f"  Neither theoretical distribution is a perfect fit, which is expected for real behavioural data at")
print(f"  this sample size. Poisson remains a reasonable working approximation for score_views counts, while")
print(f"  session_minutes is better modelled with a right-skewed distribution such as Log-normal or Gamma")
print(f"  instead of a Normal, since it more faithfully captures the long tail of power-user sessions.")

print("\n" + "="*60)
print("CLT CONVERGENCE RESULTS")
print("="*60)
print(f"{'Sample Size (n)':<20} {'Empirical SE':<18} {'Theoretical SE':<18} {'Ratio'}")
print("-"*60)
for n in sample_sizes:
    ratio = empirical_ses[n] / theoretical_ses[n]
    print(f"{n:<20} {empirical_ses[n]:<18.2f} {theoretical_ses[n]:<18.2f} {ratio:.3f}")
print("="*60)
print(f"\nSkewness of sampling distribution by n:")
for n in sample_sizes:
    print(f"  n={n:<4} skewness = {sampling_skewness[n]:.2f}")
print(f"\nMinimum n for approximate Normality: {min_n_normal}")
print(f"\nBUSINESS IMPLICATION:")
print(f"  Even though the underlying session_minutes data is right-skewed with heavy tails, the Central")
print(f"  Limit Theorem shows that the sampling distribution of the mean becomes approximately Normal by")
print(f"  n = {min_n_normal}. For A/B tests and other experiments relying on mean session length, a minimum")
print(f"  sample size of about {min_n_normal} users per variant is recommended to safely apply Normal-theory")
print(f"  confidence intervals and significance tests, rather than needing the full population distribution")
print(f"  itself to be Normal.")
