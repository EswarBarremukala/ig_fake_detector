"""
Instagram Fake Account Detection Dataset Generator
====================================================
Generates a realistic synthetic dataset based on published research on
fake Instagram account characteristics. Features mirror those used in
academic literature (Cresci et al., 2015; Yang et al., 2014).

Run:  python dataset/generate_dataset.py
Output: dataset/instagram_accounts.csv
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_real_accounts(n=600):
    rows = []
    for _ in range(n):
        followers   = int(np.random.lognormal(mean=6.5, sigma=2.0))
        following   = int(np.random.lognormal(mean=5.8, sigma=1.2))
        followers   = max(50, min(followers, 5_000_000))
        following   = max(10, min(following, 7500))
        post_count  = int(np.random.lognormal(mean=4.2, sigma=1.4))
        post_count  = max(3, min(post_count, 5000))

        ratio       = round(followers / max(following, 1), 4)
        avg_likes   = int(followers * np.random.uniform(0.01, 0.12))
        avg_comments= int(avg_likes  * np.random.uniform(0.03, 0.18))
        eng_rate    = round((avg_likes + avg_comments) / max(followers, 1) * 100, 4)
        age_days    = int(np.random.uniform(180, 4000))
        uname_score = int(np.random.choice([0, 0, 0, 1, 1, 2], p=[0.45,0.25,0.15,0.08,0.05,0.02]))

        has_bio     = int(np.random.choice([0, 1], p=[0.12, 0.88]))
        has_pic     = int(np.random.choice([0, 1], p=[0.05, 0.95]))
        has_name    = int(np.random.choice([0, 1], p=[0.08, 0.92]))
        has_url     = int(np.random.choice([0, 1], p=[0.62, 0.38]))
        is_private  = int(np.random.choice([0, 1], p=[0.55, 0.45]))
        is_verified = int(np.random.choice([0, 1], p=[0.97, 0.03]))

        rows.append([
            followers, following, post_count, ratio,
            avg_likes, avg_comments, eng_rate, age_days, uname_score,
            has_bio, has_pic, has_name, has_url, is_private, is_verified,
            0  # label: real
        ])
    return rows

def generate_fake_accounts(n=600):
    rows = []
    fake_type = np.random.choice(
        ["bot", "purchased_followers", "spam", "inactive"],
        size=n,
        p=[0.35, 0.30, 0.20, 0.15]
    )
    for ftype in fake_type:
        if ftype == "bot":
            followers   = int(np.random.uniform(10, 500))
            following   = int(np.random.uniform(800, 7500))
            post_count  = int(np.random.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1]))
            avg_likes   = int(np.random.uniform(0, 5))
            avg_comments= 0
            age_days    = int(np.random.uniform(1, 90))
            uname_score = int(np.random.choice([2, 3, 4], p=[0.3, 0.4, 0.3]))
            has_bio     = int(np.random.choice([0, 1], p=[0.75, 0.25]))
            has_pic     = int(np.random.choice([0, 1], p=[0.65, 0.35]))
            has_name    = int(np.random.choice([0, 1], p=[0.60, 0.40]))
            has_url     = int(np.random.choice([0, 1], p=[0.80, 0.20]))
            is_private  = 0

        elif ftype == "purchased_followers":
            followers   = int(np.random.uniform(5000, 200000))
            following   = int(np.random.uniform(200, 2000))
            post_count  = int(np.random.uniform(5, 80))
            avg_likes   = int(followers * np.random.uniform(0.0001, 0.003))
            avg_comments= int(avg_likes * np.random.uniform(0, 0.02))
            age_days    = int(np.random.uniform(60, 800))
            uname_score = int(np.random.choice([0, 1, 2], p=[0.4, 0.35, 0.25]))
            has_bio     = int(np.random.choice([0, 1], p=[0.35, 0.65]))
            has_pic     = int(np.random.choice([0, 1], p=[0.20, 0.80]))
            has_name    = int(np.random.choice([0, 1], p=[0.30, 0.70]))
            has_url     = int(np.random.choice([0, 1], p=[0.50, 0.50]))
            is_private  = int(np.random.choice([0, 1], p=[0.70, 0.30]))

        elif ftype == "spam":
            followers   = int(np.random.uniform(50, 2000))
            following   = int(np.random.uniform(3000, 7500))
            post_count  = int(np.random.uniform(0, 30))
            avg_likes   = int(np.random.uniform(0, 20))
            avg_comments= int(np.random.uniform(0, 5))
            age_days    = int(np.random.uniform(7, 200))
            uname_score = int(np.random.choice([1, 2, 3, 4], p=[0.2, 0.3, 0.3, 0.2]))
            has_bio     = int(np.random.choice([0, 1], p=[0.50, 0.50]))
            has_pic     = int(np.random.choice([0, 1], p=[0.45, 0.55]))
            has_name    = int(np.random.choice([0, 1], p=[0.50, 0.50]))
            has_url     = int(np.random.choice([0, 1], p=[0.30, 0.70]))
            is_private  = 0

        else:  # inactive
            followers   = int(np.random.uniform(5, 200))
            following   = int(np.random.uniform(100, 1000))
            post_count  = int(np.random.choice([0, 1], p=[0.6, 0.4]))
            avg_likes   = 0
            avg_comments= 0
            age_days    = int(np.random.uniform(30, 1500))
            uname_score = int(np.random.choice([0, 1, 2, 3], p=[0.25, 0.35, 0.25, 0.15]))
            has_bio     = int(np.random.choice([0, 1], p=[0.65, 0.35]))
            has_pic     = int(np.random.choice([0, 1], p=[0.55, 0.45]))
            has_name    = int(np.random.choice([0, 1], p=[0.55, 0.45]))
            has_url     = int(np.random.choice([0, 1], p=[0.80, 0.20]))
            is_private  = int(np.random.choice([0, 1], p=[0.60, 0.40]))

        following   = max(following, 1)
        ratio       = round(followers / following, 4)
        eng_rate    = round((avg_likes + avg_comments) / max(followers, 1) * 100, 4)
        is_verified = 0

        rows.append([
            followers, following, post_count, ratio,
            avg_likes, avg_comments, eng_rate, age_days, uname_score,
            has_bio, has_pic, has_name, has_url, is_private, is_verified,
            1  # label: fake
        ])
    return rows

if __name__ == "__main__":
    columns = [
        "followers", "following", "post_count", "follower_ratio",
        "avg_likes", "avg_comments", "engagement_rate", "account_age_days",
        "username_suspicion_score",
        "has_biography", "has_profile_pic", "has_full_name",
        "has_external_url", "is_private", "is_verified",
        "label"   # 0=real, 1=fake
    ]

    real_rows = generate_real_accounts(600)
    fake_rows = generate_fake_accounts(600)
    all_rows  = real_rows + fake_rows
    np.random.shuffle(all_rows)

    df = pd.DataFrame(all_rows, columns=columns)
    out = os.path.join(os.path.dirname(__file__), "instagram_accounts.csv")
    df.to_csv(out, index=False)
    print(f"Dataset saved → {out}")
    print(f"Total rows  : {len(df)}")
    print(f"Real accounts: {(df.label == 0).sum()}")
    print(f"Fake accounts: {(df.label == 1).sum()}")
    print(df.describe().to_string())
