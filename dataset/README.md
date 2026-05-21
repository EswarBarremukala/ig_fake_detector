# Instagram Fake Account Detection — Dataset

## Overview
Synthetic dataset of 1,200 Instagram account profiles (600 real, 600 fake) generated
to train SVM and KNN classifiers for fake account detection.

## Inspiration & References
- Cresci et al. (2015) — "Fame for sale: Efficient detection of fake Twitter followers"
- Yang et al. (2014) — "Uncovering social spammers: Social honeypots + machine learning"
- Kaggle: "Instagram fake spammer genuine accounts" (by free_light)
  URL: https://www.kaggle.com/datasets/free4ever1/instagram-fake-spammer-genuine-accounts

## File: instagram_accounts.csv

### Columns

| Column                    | Type    | Description |
|---------------------------|---------|-------------|
| followers                 | int     | Number of followers |
| following                 | int     | Number of accounts followed |
| post_count                | int     | Total posts published |
| follower_ratio            | float   | followers / following |
| avg_likes                 | int     | Average likes per post (last 12 posts) |
| avg_comments              | int     | Average comments per post (last 12 posts) |
| engagement_rate           | float   | (avg_likes + avg_comments) / followers × 100 |
| account_age_days          | int     | Estimated account age in days |
| username_suspicion_score  | int     | Pattern score 0–4 (digits, underscores, length) |
| has_biography             | int     | 1 = has bio, 0 = no bio |
| has_profile_pic           | int     | 1 = custom pic, 0 = default |
| has_full_name             | int     | 1 = name set, 0 = not set |
| has_external_url          | int     | 1 = has URL, 0 = none |
| is_private                | int     | 1 = private account, 0 = public |
| is_verified               | int     | 1 = verified by Instagram, 0 = not |
| label                     | int     | **0 = Real account, 1 = Fake account** |

### Fake Account Types (600 total)
| Type                | Count | Characteristics |
|---------------------|-------|-----------------|
| Bot                 | ~210  | Very few followers, many following, 0 posts, no bio/pic |
| Purchased followers | ~180  | Many followers, very low engagement, few posts |
| Spam                | ~120  | High following, random username, suspicious URL |
| Inactive            | ~90   | No posts, default pic, old account |

### Real Account Distribution
- Follower range: 50 → 5,000,000 (log-normal)
- Engagement rate: 1%–12%
- Account age: 180–4000 days
- 88% have biography, 95% have profile picture, 92% have full name

## Generating More Data
```bash
python dataset/generate_dataset.py
```
Edit `n` parameters in `generate_real_accounts()` and `generate_fake_accounts()` to control size.
