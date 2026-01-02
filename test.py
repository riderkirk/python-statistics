import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# commute_times
commute_times = np.array([17, 16, 20, 24, 22, 15, 21, 15, 17, 22])

print("longest commute was", commute_times.max())         # 24
print("average commute was", commute_times.mean())        # 18.9
print("shortest commute was", commute_times.min())        # 15

# change the 24 to 18 (index 3 in R is index 3 in Python too here)
commute_times[3] = 18
print("new average is", commute_times.mean())             # 18.3

# how many commutes 20 or more
print("commutes >= 20:", int((commute_times >= 20).sum()))   # 4

# percent less than 17
pct_lt_17 = 100 * (commute_times < 17).sum() / len(commute_times)
print(f"{pct_lt_17}% of commutes were less than 17 minutes")  # 30.0%

# bill
bill = np.array([46, 33, 39, 37, 46, 30, 48, 32, 49, 35, 30, 48])

print("total amount spent was", bill.sum())   # 473
print("smallest amount spent was", bill.min()) # 30
print("largest amount spent was", bill.max())  # 49

print("spent over $40 in", int((bill > 40).sum()), "months")  # 5
print("spent over $40 in", 100*(bill>40).sum()/len(bill), "% of months")  # 41.666...

# random normal histograms
# in Python you get different histograms because draws are different each time
x = np.random.normal(size=100)
plt.hist(x)
plt.title("Histogram of first 100 N(0,1) draws")
plt.show()

x = np.random.normal(size=100)
plt.hist(x)
plt.title("Histogram of second 100 N(0,1) draws — different again")
plt.show()

# o_ring_failures (with NA handling)
o_ring_failures = np.array([0,1,0, np.nan,0,0,0,0,0,1,1,1,0,0,3,0,0,0,0,0,2,0,1], dtype=float)
# frequency table (exclude NaN)
vals, counts = np.unique(o_ring_failures[~np.isnan(o_ring_failures)], return_counts=True)
table = dict(zip(vals.astype(int), counts.astype(int)))
print("o_ring failures table:", table)
# mean excluding NA
print("mean:", float(np.nanmean(o_ring_failures)))   # 0.454545...

# reproducible uniform draws
np.random.seed(2025)
x = np.random.uniform(0, 10, size=10)
print("runif max:", x.max())   # ~9.642384192500572
print("runif min:", x.min())   # ~1.354881636779618

# normal outliers (2 standard deviations away)
np.random.seed(2025)
x = np.random.normal(loc=100, scale=10, size=100)
outliers = x[(x < 80) | (x > 120)]
print("values more than 2 sd from mean:", outliers)
print("count:", len(outliers))   # 3 (in this seed)

# coin tosses (sample with replacement)
np.random.seed(2025)
coin = ['head', 'tail']
tosses = np.random.choice(coin, size=50, replace=True)
print("heads count:", int((tosses == 'head').sum()))  # 26 with this seed

# dice rolls
np.random.seed(2025)
rolls = np.random.choice(np.arange(1,7), size=100, replace=True)
print("sixes rolled:", int((rolls == 6).sum()))      # 18 with this seed

# lottery sample (sample without replacement)
np.random.seed(2025)
numbers = np.random.choice(np.arange(1,50), size=6, replace=False)
print("lottery numbers:", numbers)
print("largest:", numbers.max(), "smallest:", numbers.min())

# normal quantiles and probabilities 
# qnorm(0.05) in R is the 5th percentile of standard normal -> use scipy.stats.norm.ppf
print("qnorm(0.05) (z*):", stats.norm.ppf(0.05))     # ~ -1.645

# difference in two qnorm calls (example you did)
print("qnorm(0.525):", stats.norm.ppf(0.525))
print("qnorm(0.475):", stats.norm.ppf(0.475))

# probability that Normal(0,2) > 1.5
print("P(Z > 1.5) for N(0,2):", 1 - stats.norm.cdf(1.5, loc=0, scale=2))

# exponential histogram and median 
np.random.seed(2025)
x = np.random.exponential(scale=10, size=100)   # rate=1/10 => scale=10
plt.hist(x)
plt.title("Exponential(1/10) draws")
plt.show()
print("median:", np.median(x))   # ~6.155

# card sample
np.random.seed(2025)
deck = [r + s for s in ['h','c','d','s'] for r in ['A','2','3','4','5','6','7','8','9','10','J','Q','K']]
hand = np.random.choice(deck, size=5, replace=False)
print("5-card hand:", hand)
# check for pair example:
ranks = [card[:-1] for card in hand]
from collections import Counter
cnts = Counter(ranks)
pairs = [r for r,c in cnts.items() if c == 2]
print("pairs found:", pairs)

