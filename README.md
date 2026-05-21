# Instagram Fake Account Detector
A machine learning web application that detects fake Instagram accounts using **SVM** and **KNN** classifiers trained on a 1,200-account synthetic dataset.

## Features
- Login / Register system with session management
- Dashboard to analyze any public Instagram username
- 15-feature extraction (followers, engagement, bio completeness, username patterns, etc.)
- SVM (99.6% accuracy) + KNN (98.8% accuracy) ensemble classification
- Signal-by-signal breakdown with color-coded explanations
- Model performance stats shown live
- How-it-works walkthrough (6-step ML pipeline)

## Project Structure
```
ig_fake_detector/
├── app.py                  ← Flask web server + auth routes
├── detector.py             ← Feature extraction + SVM/KNN prediction
├── train_models.py         ← Model training script (GridSearchCV)
├── requirements.txt
├── users.json              ← Created at runtime (user accounts)
├── dataset/
│   ├── instagram_accounts.csv   ← 1,200-row training dataset
│   ├── generate_dataset.py      ← Dataset generator script
│   └── README.md                ← Dataset documentation
├── models/
│   ├── svm_model.pkl       ← Trained SVM (RBF, C=10)
│   ├── knn_model.pkl       ← Trained KNN (k=11, manhattan)
│   ├── scaler.pkl          ← StandardScaler
│   └── report.json         ← Accuracy, AUC, confusion matrices
├── templates/
│   ├── login.html
│   ├── register.html
│   └── dashboard.html
└── static/
    ├── css/dashboard.css
    └── js/dashboard.js
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset (already included)
```bash
python dataset/generate_dataset.py
```

### 3. Train models (already included in models/)
```bash
python train_models.py
```

### 4. Run the app
```bash
python app.py
```
Open http://localhost:5000 in your browser.

### 5. Register & use
1. Go to `/register` → create an account
2. Log in at `/login`
3. Enter any Instagram username → click Analyze

## ML Pipeline

### Features (15 total)
| Feature | Description |
|---|---|
| followers | Total follower count |
| following | Total following count |
| follower_ratio | followers ÷ following |
| post_count | Number of posts |
| avg_likes | Avg likes per post |
| avg_comments | Avg comments per post |
| engagement_rate | (likes+comments)/followers × 100 |
| account_age_days | Estimated age in days |
| username_suspicion_score | 0–4 pattern score |
| has_biography | Bio present (0/1) |
| has_profile_pic | Custom pic (0/1) |
| has_full_name | Name set (0/1) |
| has_external_url | URL linked (0/1) |
| is_private | Private account (0/1) |
| is_verified | Verified by IG (0/1) |

### Models
| Model | Kernel/Metric | Accuracy | ROC-AUC |
|---|---|---|---|
| SVM | RBF, C=10 | 99.6% | 1.000 |
| KNN | Manhattan, k=11 | 98.8% | 0.999 |

### Verdict Thresholds (ensemble probability)
| Range | Verdict |
|---|---|
| ≥ 70% | Very Likely Fake |
| 45–69% | Suspicious |
| 25–44% | Uncertain |
| < 25% | Likely Authentic |

## Notes
- Live Instagram data fetched via `instaloader` (public accounts only)
- Falls back to simulated data if fetch fails or account is private
- Models retrain in ~30 seconds: `python train_models.py`
"# ig_fake_detector" 
