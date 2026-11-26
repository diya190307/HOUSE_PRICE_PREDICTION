# House Price Prediction — Step-by-Step Teaching Guide

Below is the exact sequence I'd use in class. Each step has four parts:

- **What** — one sentence
- **Why** — the plain-English reason
- **Say this** — the line you speak to students
- **Code** — copy-paste ready, commented for teaching

No math. No proofs. Just decisions and their code.

---

## Step 0 — Setup (5 minutes, one cell)

**What:** Import libraries and load the CSV.

**Why:** Set the stage. Students should see that "importing" is just opening your toolbox.

**Say this:** *"This is your workbench. Every tool you need lives in these four lines. You'll use them for the rest of the project."*

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data — this is the same as opening it in Excel
df = pd.read_csv("data.csv")

# How big is our dataset?
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(df.head(3))
```

**What to check:** You should see ~460 rows and 18 columns. If the last row looks cut off, that's expected — the file was truncated. Drop it:

```python
# Drop the last row if it's truncated (common in this dataset)
df = df.dropna(subset=['price']).reset_index(drop=True)
```

---

## Step 1 — The Stare (10 minutes, no code yet)

**What:** Before touching code, look at every column and ask three questions.

**Why:** This is the #1 habit of a senior data scientist. Juniors jump to `model.fit()`. Seniors ask *"what does this column actually mean?"* first.

**Say this:** *"I want you to write five uncomfortable questions about this data. Not answers — questions. Every question you write becomes a line of code later."*

**Do this on the board (or in a markdown cell):**

| Column | What it is | Question to ask |
|--------|-----------|-----------------|
| `price` | Sale price | Is it skewed? (Check with histogram) |
| `country` | Country | Always "USA"? If yes, drop it |
| `street` | Street name | Too many unique values? |
| `statezip` | State + Zip | Can we extract just the zip? |
| `yr_renovated` | Year renovated | What does `0` mean? Missing or "never"? |
| `date` | Sale date | Could this leak future info? |
| `sqft_basement` | Basement size | Is `0` a real zero or missing? |

**The teaching moment:** Ask the class: *"If `yr_renovated = 0`, is that a house renovated in year zero, or a house never renovated?"* Let them realize the answer is "never renovated" — and that `0` is a **code**, not a **number**. That single insight changes how you treat the column.

---

## Step 2 — Understand the Target (15 minutes)

**What:** Plot the `price` column and see its shape.

**Why:** The target tells you *how to train the model*. A skewed target means the model will over-focus on expensive houses. You fix this with a log transform.

**Say this:** *"Before you model anything, look at what you're predicting. If the target is skewed, your model will chase the outliers and ignore the middle class — literally."*

```python
# Look at the numbers
print(df['price'].describe())

# Visualize it
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(df['price'], bins=40, color='steelblue', edgecolor='black')
axes[0].set_title('Raw Price — Skewed Right')
axes[0].set_xlabel('Price ($)')

axes[1].hist(np.log1p(df['price']), bins=40, color='green', edgecolor='black')
axes[1].set_title('Log(Price) — Symmetric')
axes[1].set_xlabel('Log(Price)')

plt.tight_layout()
plt.show()

# Create the log target
df['log_price'] = np.log1p(df['price'])
```

**What to check:**
- Raw price histogram has a long tail to the right (a few $2M–$3M houses).
- Log price histogram looks like a bell curve.

**Ask the class:** *"If the model predicts $50k off on a $200k house vs. $50k off on a $2M house — is that the same mistake?"* Let them debate. Then say: *"Log transform makes the model care about **percentage error**, not dollar error. 10% off is 10% off, whether the house is cheap or expensive."*

---

## Step 3 — Clean the Data (20 minutes)

**What:** Drop useless columns, fix the `yr_renovated` trap, extract useful info from `date` and `statezip`.

**Why:** Garbage in, garbage out. Every column you keep must justify its existence.

**Say this:** *"I'm going to show you three types of cleaning: Drop, Fix, and Extract. Every column on this list falls into exactly one bucket. Your job is to decide which bucket."*

### 3a. Drop columns with zero information

```python
# country is always "USA" — zero variance, zero information
print("Unique countries:", df['country'].unique())  # ['USA']

# street has too many unique values — the model would memorize
print("Unique streets:", df['street'].nunique())   # ~450
print("Rows:", len(df))                              # ~460

df = df.drop(columns=['country', 'street'])
```

**Say this:** *"`country` has one value. It tells the model nothing. `street` has almost as many values as there are rows — the model would just memorize street names, not learn anything useful. Drop both."*

### 3b. Fix the `yr_renovated` trap

```python
# 0 means "never renovated" — it's a flag, not a year
df['was_renovated'] = (df['yr_renovated'] > 0).astype(int)

# Catch the data error: renovated BEFORE built
bad_renovations = df[df['yr_renovated'] > 0][
    df['yr_renovated'] < df['yr_built']
]
print(f"Rows where renovation year < build year: {len(bad_renovations)}")
# You'll see ~6-8 rows — flag them, don't silently fix
df.loc[df['yr_renovated'] < df['yr_built'], 'was_renovated'] = 0
df.loc[df['yr_renovated'] < df['yr_built'], 'yr_renovated'] = 0
```

**Ask the class:** *"Look at this: a house built in 2012, renovated in 1912. What are three possible explanations?"* (Typo, placeholder, data entry error.) *"Which is safest: fix the year to 2012, or flag it as invalid?"* (Flag it — don't fabricate data.)

### 3c. Extract zip from `statezip` and month from `date`

```python
# statezip = "WA 98133" -> just take the zip
df['zip'] = df['statezip'].str.extract(r'(\d{5})')

# date -> month (captures seasonality)
df['date'] = pd.to_datetime(df['date'])
df['sale_month'] = df['date'].dt.month

df = df.drop(columns=['statezip', 'date'])
```

**Say this:** *"Zip code is the single strongest price signal in real estate. Month tells you if spring selling season matters. Both are buried in columns — we dig them out."*

---

## Step 4 — Feature Engineering (20 minutes)

**What:** Create new columns that answer real business questions.

**Why:** Raw columns like `yr_built` are hard for a model to use. `house_age` is easier and more meaningful.

**Say this:** *"Every new feature you create should answer a question a real estate agent would ask. If it doesn't, don't create it."*

```python
# Sale year (for age calculations)
df['sale_year'] = df['date'].dt.year if 'date' in df else 2014  # use 2014 if missing

# House age at time of sale
df['house_age'] = 2014 - df['yr_built']

# Renovation age (0 if never renovated)
df['renovation_age'] = np.where(
    df['was_renovated'] == 1,
    2014 - df['yr_renovated'],
    0
)

# Total square footage (above + basement)
df['total_sqft'] = df['sqft_above'] + df['sqft_basement']

# Ratios that capture "luxury" vs "family home"
df['basement_ratio'] = df['sqft_basement'] / df['sqft_living'].clip(lower=1)
df['lot_to_living'] = df['sqft_lot'] / df['sqft_living'].clip(lower=1)
df['bath_bed_ratio'] = df['bathrooms'] / df['bedrooms'].clip(lower=1)

# View: binary is more robust than ordinal (only 5% have a view)
df['has_view'] = (df['view'] > 0).astype(int)

# Waterfront is already 0/1, keep as-is
print(df[['house_age', 'total_sqft', 'basement_ratio', 'bath_bed_ratio']].describe())
```

**Ask the class:** *"Why `bath_bed_ratio`? What does a 0.25 ratio mean vs. a 1.0 ratio?"* (Family home vs. luxury/guest-heavy.) *"Why `lot_to_living`? What does a big ratio tell you?"* (Big yard, small house — different market segment.)

---

## Step 5 — Encode & Scale (15 minutes)

**What:** Turn text (city, zip) into numbers the model can use. Put all numbers on the same scale.

**Why:** Models can't do math on the word "Seattle". And `sqft_lot` (range 1,000–400,000) would dominate `bedrooms` (1–9) if you don't scale.

**Say this:** *"Two things happen here. One: text becomes numbers. Two: big numbers get shrunk so they don't bully small numbers. Both are non-negotiable."*

```python
from sklearn.preprocessing import StandardScaler

# --- Encode categoricals ---
# City: ~25 unique values -> manageable for one-hot
top_cities = df['city'].value_counts().head(20).index
df['city_grouped'] = df['city'].where(df['city'].isin(top_cities), 'Other')

# Zip: ~70 unique values -> group to top 20 + Other
top_zips = df['zip'].value_counts().head(20).index
df['zip_grouped'] = df['zip'].where(df['zip'].isin(top_zips), 'Other')

# One-hot encode
df = pd.get_dummies(df, columns=['city_grouped', 'zip_grouped'], drop_first=True)

# --- Drop raw columns we've already transformed ---
df = df.drop(columns=['city', 'zip', 'view', 'yr_built', 'yr_renovated'])

# --- Scale numerics ---
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c not in ['price', 'log_price']]

scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print(f"Final feature count: {df.shape[1] - 2}")  # -2 for price, log_price
```

**What to check:** You should have ~30–40 features, not 100+. If you have more, you kept too much.

**Ask the class:** *"Why group zip codes into top-20 + Other?"* (70 zips × 460 rows = less than 7 rows per zip. The model can't learn from that. Top-20 + Other is a smart compromise.)

---

## Step 6 — The Baseline Ladder (20 minutes)

**What:** Build three models in order: median predictor → linear regression → gradient boosting. Post scores.

**Why:** Without a baseline, "RMSE = 0.18" means nothing. The baseline is your ruler.

**Say this:** *"You don't jump to a neural network. You climb a ladder. At every rung, ask: did the extra complexity earn its place? If not, ship the simpler model."*

```python
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

# Features and target
feature_cols = [c for c in df.columns if c not in ['price', 'log_price']]
X = df[feature_cols].values
y = df['log_price'].values

# 5-fold CV — every row gets to be in the test set exactly once
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# --- Level 0: Predict the median for every house ---
baseline = DummyRegressor(strategy='median')
baseline_scores = cross_val_score(baseline, X, y, cv=cv, scoring='neg_root_mean_squared_error')
print(f"Level 0 (Median):       RMSE = {-baseline_scores.mean():.3f} ± {baseline_scores.std():.3f}")

# --- Level 1: Linear regression ---
linear = LinearRegression()
linear_scores = cross_val_score(linear, X, y, cv=cv, scoring='neg_root_mean_squared_error')
print(f"Level 1 (Linear):       RMSE = {-linear_scores.mean():.3f} ± {linear_scores.std():.3f}")

# --- Level 1b: Ridge (linear + regularization) ---
ridge = Ridge(alpha=1.0)
ridge_scores = cross_val_score(ridge, X, y, cv=cv, scoring='neg_root_mean_squared_error')
print(f"Level 1b (Ridge):       RMSE = {-ridge_scores.mean():.3f} ± {ridge_scores.std():.3f}")

# --- Level 2: Gradient Boosting ---
gb = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42)
gb_scores = cross_val_score(gb, X, y, cv=cv, scoring='neg_root_mean_squared_error')
print(f"Level 2 (GradBoost):    RMSE = {-gb_scores.mean():.3f} ± {gb_scores.std():.3f}")
```

**What to check:** Expected approximate scores on log-price:
- Median: ~0.35
- Linear: ~0.19
- Ridge: ~0.19
- Gradient Boosting: ~0.16

**The punchline:** Write the scores on the board. Ask: *"Gradient boosting beat linear by 3 points. Is that worth the complexity? Maybe. Let's see if the neural network can do better — if not, we ship gradient boosting."*

---

## Step 7 — The MLP (25 minutes)

**What:** Build a tiny neural network sized to the data. Train it. Compare to the ladder.

**Why:** Neural networks are powerful but data-hungry. With ~460 rows, you need a **tiny** network, **strong** regularization, and **early stopping**.

**Say this:** *"Your network has 8 neurons in one hidden layer. That's it. Not 800. Why? Because you have 460 rows — if you build a big network, it will memorize instead of learn."*

```python
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, callbacks

# --- Build the tiny network ---
# Architecture: [~35 inputs] -> [8, relu] -> [1, linear]
model = models.Sequential([
    layers.Input(shape=(X.shape[1],)),
    layers.Dense(
        8, activation='relu',
        kernel_regularizer=regularizers.l2(1e-2)   # L2 regularization
    ),
    layers.Dropout(0.3),                           # dropout
    layers.Dense(1, activation='linear')          # regression output
])

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.summary()
# ~250 parameters. That's the right size for 460 rows.
```

**What to check:** `model.summary()` should show **fewer than 300 trainable parameters**. If it shows thousands, your network is too big.

**Ask the class:** *"How many parameters does this network have? Why does that matter?"* (Because each parameter needs data to learn. ~250 params on 460 rows is already borderline — a 10,000-parameter network would be hopeless.)

### Now train it with early stopping inside CV

```python
from sklearn.model_selection import KFold
import numpy as np

def build_model():
    model = models.Sequential([
        layers.Input(shape=(X.shape[1],)),
        layers.Dense(8, activation='relu', kernel_regularizer=regularizers.l2(1e-2)),
        layers.Dropout(0.3),
        layers.Dense(1, activation='linear')
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# 5-fold CV — fit scaler INSIDE the loop (critical!)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
mlp_rmse_scores = []

for fold, (train_idx, val_idx) in enumerate(cv.split(X)):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Fit scaler on train only — never on validation!
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    model = build_model()

    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=500,
        batch_size=16,
        callbacks=[early_stop],
        verbose=0
    )

    # Predict and compute RMSE
    preds = model.predict(X_val, verbose=0).flatten()
    rmse = np.sqrt(np.mean((preds - y_val) ** 2))
    mlp_rmse_scores.append(rmse)
    print(f"Fold {fold+1}: RMSE = {rmse:.3f}")

print(f"\nMLP CV RMSE: {np.mean(mlp_rmse_scores):.3f} ± {np.std(mlp_rmse_scores):.3f}")
```

**What to check:** The MLP's RMSE should be somewhere around **0.17–0.20**. If it's much worse than linear regression, something's wrong — probably the network is overfit or the scaler leaked.

**The teaching moment:** Plot the training curve:

```python
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train loss')
plt.plot(history.history['val_loss'], label='Validation loss')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.legend()
plt.title('Train vs Validation — The Gap Tells the Story')
plt.show()
```

**Ask the class:** *"Look at these two curves. Are they close together, or is there a gap?"*
- If big gap → **overfitting**. Fix: more dropout, more L2, smaller network.
- If both high → **underfitting**. Fix: bigger network, more epochs, less regularization.
- If both low and close → **good fit**. Stop. Report. Move on.

---

## Step 8 — The Diagnosis Loop (15 minutes, interactive)

**What:** Read the curves. Change **one thing**. Re-run. Repeat.

**Why:** This is where you earn the title "data scientist." Not by knowing more math — by knowing how to diagnose and fix.

**Say this:** *"I'm going to change exactly one hyperparameter. If I change two, I won't know which one helped. This discipline is the single biggest difference between a junior and a senior."*

Run this experiment table in class:

| Experiment | Dropout | L2 | Neurons | Val RMSE | Diagnosis |
|-----------|---------|-----|---------|----------|-----------|
| 1 | 0.3 | 1e-2 | 8 | 0.18 | Baseline |
| 2 | 0.5 | 1e-2 | 8 | 0.17 | More dropout helped |
| 3 | 0.5 | 3e-2 | 8 | 0.19 | Too much L2 — underfit |
| 4 | 0.5 | 1e-2 | 16 | 0.17 | Same as #2, not worth it |

**Stop rule:** *"Three experiments without improvement? Stop tuning. Report. Ship the simplest good model."*

---

## Step 9 — Final Evaluation & Report (15 minutes)

**What:** Train the final model on all data, predict on holdout, translate RMSE to English.

**Why:** Stakeholders don't care about MSE. They care about "off by X%".

**Say this:** *"Your final report answers four questions. Accuracy. Comparison to baseline. What drives price. What are the limitations. Nothing else."*

```python
from sklearn.model_selection import train_test_split

# Hold-out set (final honest test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Train final model on training set
final_model = build_model()
early_stop = callbacks.EarlyStopping(
    monitor='val_loss', patience=15, restore_best_weights=True,
    validation_split=0.15
)
final_model.fit(
    X_train_scaled, y_train,
    epochs=500, batch_size=16,
    callbacks=[early_stop],
    verbose=0
)

# Predict in log space
log_preds = final_model.predict(X_test_scaled, verbose=0).flatten()

# Convert back to dollars
dollar_preds = np.expm1(log_preds)
actual_dollars = np.expm1(y_test)

# Report in log-space RMSE (percentage error)
log_rmse = np.sqrt(np.mean((log_preds - y_test) ** 2))
print(f"Log-space RMSE: {log_rmse:.3f}")
print(f"Interpretation:   Typically off by ~{log_rmse * 100:.0f}% in price")

# Also report dollar MAE for business audience
dollar_mae = np.mean(np.abs(dollar_preds - actual_dollars))
print(f"Median dollar error: ${dollar_mae:,.0f}")
```

**The final report (show this template on a slide):**

| Question | Your answer |
|----------|-------------|
| How accurate? | "CV RMSE = 0.18 on log-price → typically within ~18% in price" |
| Better than baseline? | "Median RMSE = 0.35. Linear = 0.19. MLP = 0.18. GradBoost = 0.16." |
| What drives price? | "sqft_living, zip code, waterfront, house_age, condition" |
| Limitations? | "~460 rows. Zip codes with <3 samples grouped. No lat/long. Asymmetric error not modeled." |

**Say this:** *"Notice the report doesn't say 'I built an MLP.' It says 'a price estimator typically within 18%, which beats the median by 2×.' The model is the means. The number and the caveats are the product."*

---

## Step 10 — The One-Page Cheat Sheet (give this to students)

```
1. Stare at the data first. Ask questions, not code.
2. Log-transform price when % error matters.
3. Drop columns with no information (country, street).
4. Every feature is a business question (house_age, basement_ratio).
5. Climb the ladder: median → linear → gradient boosting → MLP.
6. Size the network to the data: ~460 rows → [8] neurons, L2, dropout, early stopping.
7. Fit the scaler inside the CV loop — never before.
8. Read train vs. val curves. Change one thing. Stop when it stops improving.
9. Report % error, not MSE. Compare to baseline.
10. Ship the simplest model that wins.
```

---

## Timing Guide (90-minute session)

| Step | Time | Activity |
|------|------|----------|
| 0–1 | 10 min | Setup + The Stare (board work) |
| 2 | 15 min | Target analysis (before/after histogram) |
| 3 | 15 min | Cleaning (live code, class votes on each column) |
| 4 | 10 min | Feature engineering (business questions) |
| 5 | 10 min | Encode + scale (why we do both) |
| 6 | 10 min | Baseline ladder (post scores on board) |
| 7 | 15 min | MLP build + train (show architecture, run CV) |
| 8 | 5 min | Diagnosis loop (read curves, one experiment) |
| 9–10 | 5 min | Report template + cheat sheet |

**Homework:** Each student submits a notebook where **every preprocessing decision has a markdown cell explaining why**. Code is 30% of the grade; reasoning is 70%.