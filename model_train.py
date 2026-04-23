import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, f1_score
import pickle
import os
import random

random.seed(42)
np.random.seed(42)

GENRES = [
    "Action", "Adventure", "Animation", "Biography", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
    "War", "Western", "Sport", "History", "Family",
]

GENRE_BASE = {
    "Action": 6.4, "Adventure": 6.7, "Animation": 7.1, "Biography": 7.2,
    "Comedy": 6.3, "Crime": 7.0, "Documentary": 7.4, "Drama": 6.8,
    "Fantasy": 6.6, "Horror": 5.9, "Musical": 6.5, "Mystery": 6.9,
    "Romance": 6.4, "Sci-Fi": 6.8, "Thriller": 6.7, "War": 7.1,
    "Western": 6.9, "Sport": 6.8, "History": 7.0, "Family": 6.2,
}

DIRECTOR_TIER = {
    "Elite": 0.8, "Veteran": 0.4, "Rising": 0.0, "Novice": -0.5,
}

def generate_dataset(n: int = 8000) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        genre = random.choice(GENRES)
        base = GENRE_BASE[genre]

        budget_m = round(np.random.lognormal(mean=3.5, sigma=1.2), 2)   # $ millions
        runtime  = int(np.random.normal(105, 22))
        runtime  = max(60, min(240, runtime))

        year = random.randint(1970, 2024)
        num_votes = int(np.random.lognormal(mean=10, sigma=2.0))
        num_votes = max(500, num_votes)

        director_tier = random.choices(
            list(DIRECTOR_TIER.keys()), weights=[5, 25, 45, 25]
        )[0]
        dir_boost = DIRECTOR_TIER[director_tier]

        cast_star_power = round(random.uniform(0, 10), 2)   # 0-10 score
        num_awards_won  = max(0, int(np.random.poisson(2)))
        is_sequel       = random.choices([0, 1], weights=[70, 30])[0]
        is_adaptation   = random.choices([0, 1], weights=[60, 40])[0]
        season_release  = random.choice(["Summer", "Holiday", "Spring", "Fall"])
        production_co_tier = random.choices([0, 1, 2], weights=[40, 35, 25])[0]  # 0=indie,1=mid,2=major

        log_budget  = np.log1p(budget_m) * 0.15
        log_votes   = np.log1p(num_votes) * 0.20
        runtime_eff = -abs(runtime - 110) / 100         # sweet-spot ~110 min
        year_eff    = (year - 1970) / 54 * 0.10         # newer slight boost
        awards_eff  = min(num_awards_won, 10) * 0.08
        cast_eff    = cast_star_power * 0.06
        sequel_pen  = -0.3 if is_sequel else 0.0
        adap_boost  = 0.2 if is_adaptation else 0.0
        studio_eff  = production_co_tier * 0.15
        season_eff  = {"Summer": 0.1, "Holiday": 0.15, "Spring": 0.0, "Fall": 0.05}[season_release]

        rating = (base + log_budget + log_votes + runtime_eff + year_eff
                  + awards_eff + cast_eff + sequel_pen + adap_boost
                  + studio_eff + season_eff + dir_boost
                  + np.random.normal(0, 0.35))
        rating = round(max(1.0, min(10.0, rating)), 1)

        rows.append({
            "genre": genre,
            "budget_million": budget_m,
            "runtime_minutes": runtime,
            "release_year": year,
            "num_votes": num_votes,
            "director_tier": director_tier,
            "cast_star_power": cast_star_power,
            "num_awards_won": num_awards_won,
            "is_sequel": is_sequel,
            "is_adaptation": is_adaptation,
            "season_release": season_release,
            "production_co_tier": production_co_tier,
            "rating": rating,
        })

    return pd.DataFrame(rows)


def preprocess(df: pd.DataFrame):
    le_genre   = LabelEncoder().fit(GENRES)
    le_dir     = LabelEncoder().fit(list(DIRECTOR_TIER.keys()))
    le_season  = LabelEncoder().fit(["Fall", "Holiday", "Spring", "Summer"])

    df = df.copy()
    df["genre_enc"]   = le_genre.transform(df["genre"])
    df["dir_enc"]     = le_dir.transform(df["director_tier"])
    df["season_enc"]  = le_season.transform(df["season_release"])
    df["log_budget"]  = np.log1p(df["budget_million"])
    df["log_votes"]   = np.log1p(df["num_votes"])

    feature_cols = [
        "genre_enc", "log_budget", "runtime_minutes", "release_year",
        "log_votes", "dir_enc", "cast_star_power", "num_awards_won",
        "is_sequel", "is_adaptation", "season_enc", "production_co_tier",
    ]
    X = df[feature_cols].values
    y = df["rating"].values if "rating" in df.columns else None
    return X, y, le_genre, le_dir, le_season


def train():
    print("[INFO] Generating synthetic IMDb-style dataset...")
    df = generate_dataset(8000)

    X, y, le_genre, le_dir, le_season = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("[INFO] Training Random Forest (300 estimators)...")
    rf = RandomForestRegressor(n_estimators=300, max_depth=15,
                               min_samples_leaf=3, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train)

    print("[INFO] Training Gradient Boosting (300 estimators)...")
    gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                   max_depth=5, random_state=42)
    gb.fit(X_train_s, y_train)

    pred_rf = rf.predict(X_test_s)
    pred_gb = gb.predict(X_test_s)
    pred_ens = (pred_rf * 0.5 + pred_gb * 0.5)

    mae = mean_absolute_error(y_test, pred_ens)
    r2  = r2_score(y_test, pred_ens)

    def bucket(ratings):
        out = []
        for r in ratings:
            if r < 4.0:   out.append(0)   # Poor
            elif r < 5.5: out.append(1)   # Below Average
            elif r < 6.5: out.append(2)   # Average
            elif r < 7.5: out.append(3)   # Good
            else:         out.append(4)   # Great
        return out

    y_test_cls = bucket(y_test)
    y_pred_cls = bucket(pred_ens)
    f1 = f1_score(y_test_cls, y_pred_cls, average="weighted")
    print(f"\n[RESULT] Ensemble  |  MAE: {mae:.3f}  |  R2: {r2:.4f}  |  F1 (weighted): {f1:.4f}\n")

    os.makedirs("model", exist_ok=True)
    payload = {
        "rf": rf, "gb": gb, "scaler": scaler,
        "le_genre": le_genre, "le_dir": le_dir, "le_season": le_season,
        "genres": GENRES, "director_tiers": list(DIRECTOR_TIER.keys()),
        "seasons": ["Fall", "Holiday", "Spring", "Summer"],
        "mae": round(mae, 3), "r2": round(r2, 4), "f1": round(f1, 4),
    }
    with open("model/imdb_model.pkl", "wb") as f:
        pickle.dump(payload, f)

    print("[DONE] Model saved -> model/imdb_model.pkl")
    print("[DONE] Ready to start the web dashboard!")


if __name__ == "__main__":
    train()

