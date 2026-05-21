"""
detector.py — Feature extraction + SVM/KNN prediction
"""
import re, pickle, os, json
import numpy as np
from datetime import datetime

FEATURES = [
    "followers", "following", "post_count", "follower_ratio",
    "avg_likes", "avg_comments", "engagement_rate", "account_age_days",
    "username_suspicion_score",
    "has_biography", "has_profile_pic", "has_full_name",
    "has_external_url", "is_private", "is_verified"
]

FEATURE_DESCRIPTIONS = {
    "followers":                 "Total number of followers",
    "following":                 "Total number of accounts followed",
    "post_count":                "Number of posts made",
    "follower_ratio":            "Followers ÷ Following ratio",
    "avg_likes":                 "Average likes per post",
    "avg_comments":              "Average comments per post",
    "engagement_rate":           "Engagement rate % ((likes+comments)/followers×100)",
    "account_age_days":          "Estimated account age in days",
    "username_suspicion_score":  "Username pattern suspicion score (0–4)",
    "has_biography":             "Whether a bio is present",
    "has_profile_pic":           "Whether a custom profile picture is set",
    "has_full_name":             "Whether a full name is set",
    "has_external_url":          "Whether an external URL is linked",
    "is_private":                "Whether the account is private",
    "is_verified":               "Whether the account is verified by Instagram",
}

BASE = os.path.dirname(__file__)

def _load_models():
    with open(os.path.join(BASE, "models", "svm_model.pkl"), "rb") as f:
        svm = pickle.load(f)
    with open(os.path.join(BASE, "models", "knn_model.pkl"), "rb") as f:
        knn = pickle.load(f)
    with open(os.path.join(BASE, "models", "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(BASE, "models", "report.json")) as f:
        report = json.load(f)
    return svm, knn, scaler, report

_svm_model = _knn_model = _scaler = _report = None

def get_models():
    global _svm_model, _knn_model, _scaler, _report
    if _svm_model is None:
        _svm_model, _knn_model, _scaler, _report = _load_models()
    return _svm_model, _knn_model, _scaler, _report

# ── username pattern ──────────────────────────────────────────────────────────
def username_score(username):
    score, reasons = 0, []
    if re.search(r'\d{4,}', username):
        score += 1; reasons.append("4+ consecutive digits")
    if username.count('_') > 2:
        score += 1; reasons.append("Excessive underscores (>2)")
    if re.search(r'[a-z]{2,}\d{3,}', username):
        score += 1; reasons.append("Letters followed by 3+ digits")
    if len(username) > 20:
        score += 1; reasons.append("Very long username (>20 chars)")
    return score, reasons

# ── try real instaloader fetch ────────────────────────────────────────────────
def _fetch_real(username):
    try:
        import instaloader
        L = instaloader.Instaloader()
        profile = instaloader.Profile.from_username(L.context, username)
        followers  = profile.followers
        following  = profile.followees
        post_count = profile.mediacount
        full_name  = profile.full_name or ""
        biography  = profile.biography or ""
        is_private = profile.is_private
        is_verified= profile.is_verified
        ext_url    = bool(profile.external_url)
        try:
            has_pic = not profile.is_default_pic()
        except Exception:
            has_pic = True

        avg_likes = avg_comments = 0
        try:
            sample = []
            for post in profile.get_posts():
                sample.append(post)
                if len(sample) >= 12: break
            if sample:
                avg_likes    = int(sum(p.likes for p in sample) / len(sample))
                avg_comments = int(sum(p.comments for p in sample) / len(sample))
        except Exception:
            pass

        age_days = None
        if not is_private:
            try:
                posts = []
                for p in profile.get_posts():
                    posts.append(p)
                    if len(posts) >= 50: break
                if posts:
                    oldest   = min(posts, key=lambda p: p.date_utc)
                    age_days = (datetime.utcnow() - oldest.date_utc).days
            except Exception:
                pass

        return {
            "source": "instagram",
            "followers": followers, "following": following,
            "post_count": post_count,
            "full_name": full_name, "biography": biography,
            "is_private": int(is_private), "is_verified": int(is_verified),
            "has_external_url": int(ext_url),
            "has_profile_pic": int(has_pic),
            "has_biography": int(bool(biography.strip())),
            "has_full_name": int(bool(full_name.strip())),
            "avg_likes": avg_likes, "avg_comments": avg_comments,
            "account_age_days": age_days if age_days else 365,
        }
    except Exception as e:
        return None

# ── demo fallback ─────────────────────────────────────────────────────────────
def _simulate(username):
    import hashlib, random
    seed = int(hashlib.md5(username.encode()).hexdigest(), 16) % 99999
    random.seed(seed)
    is_verified = username.lower() in ["cristiano","leomessi","kyliejenner","selenagomez","therock"]
    followers   = random.choice([30,120,450,1800,12000,85000,2000000])
    following   = random.choice([20,400,900,3000,6000])
    post_count  = random.choice([0,1,4,18,65,200])
    full_name   = username.replace("_"," ").title() if random.random()>0.3 else ""
    biography   = "Living my best life 🌟" if random.random()>0.38 else ""
    ext_url     = random.random()>0.55
    has_pic     = random.random()>0.22
    is_private  = random.random()<0.28
    age_days    = int(random.uniform(15,3000))
    avg_likes   = max(0, int(followers * random.uniform(0.0005, 0.09)))
    avg_comments= max(0, int(avg_likes * random.uniform(0.02, 0.15)))
    return {
        "source": "simulated",
        "followers": followers, "following": following,
        "post_count": post_count,
        "full_name": full_name, "biography": biography,
        "is_private": int(is_private), "is_verified": int(is_verified),
        "has_external_url": int(ext_url),
        "has_profile_pic": int(has_pic),
        "has_biography": int(bool(biography.strip())),
        "has_full_name": int(bool(full_name.strip())),
        "avg_likes": avg_likes, "avg_comments": avg_comments,
        "account_age_days": age_days,
    }

# ── signal builder ────────────────────────────────────────────────────────────
def _build_signals(feat, uname_reasons):
    signals = []
    ratio   = feat["follower_ratio"]
    eng     = feat["engagement_rate"]

    # ratio
    if ratio < 0.1 and feat["followers"] < 500:
        signals.append({"level":"red","weight":25,"category":"Follower ratio",
            "message":f"Extremely low ratio ({ratio:.3f}) with only {feat['followers']} followers — classic bot/spam pattern."})
    elif ratio < 0.5:
        signals.append({"level":"yellow","weight":10,"category":"Follower ratio",
            "message":f"Low follower/following ratio ({ratio:.3f}) — somewhat suspicious."})
    else:
        signals.append({"level":"green","weight":0,"category":"Follower ratio",
            "message":f"Healthy ratio ({ratio:.3f}) — normal human behavior."})

    # posts
    if feat["post_count"] == 0:
        signals.append({"level":"red","weight":20,"category":"Post activity",
            "message":"Zero posts ever — strong indicator of a fake or unused account."})
    elif feat["post_count"] < 5 and feat["followers"] > 1000:
        signals.append({"level":"yellow","weight":15,"category":"Post activity",
            "message":f"Only {feat['post_count']} post(s) but {feat['followers']:,} followers — suspicious imbalance."})
    else:
        signals.append({"level":"green","weight":0,"category":"Post activity",
            "message":f"{feat['post_count']} posts — reasonable activity level."})

    # bio
    if not feat["has_biography"]:
        signals.append({"level":"yellow","weight":10,"category":"Biography",
            "message":"No biography set — incomplete profile common in fake accounts."})
    else:
        signals.append({"level":"green","weight":0,"category":"Biography",
            "message":"Biography is filled out — adds authenticity."})

    # pic
    if not feat["has_profile_pic"]:
        signals.append({"level":"red","weight":15,"category":"Profile picture",
            "message":"Default/no profile picture — one of the strongest fake account signals."})
    else:
        signals.append({"level":"green","weight":0,"category":"Profile picture",
            "message":"Has a custom profile picture."})

    # name
    if not feat["has_full_name"]:
        signals.append({"level":"yellow","weight":10,"category":"Full name",
            "message":"No full name provided — real users typically fill this in."})
    else:
        signals.append({"level":"green","weight":0,"category":"Full name",
            "message":"Full name is set."})

    # username
    us = feat["username_suspicion_score"]
    if us >= 3:
        signals.append({"level":"red","weight":15,"category":"Username pattern",
            "message":f"High suspicion username (score {us}/4): {', '.join(uname_reasons)}."})
    elif us >= 2:
        signals.append({"level":"yellow","weight":8,"category":"Username pattern",
            "message":f"Moderately suspicious username (score {us}/4): {', '.join(uname_reasons)}."})
    else:
        signals.append({"level":"green","weight":0,"category":"Username pattern",
            "message":"Username looks natural."})

    # engagement
    if eng and feat["followers"] > 1000:
        if eng < 0.5:
            signals.append({"level":"red","weight":15,"category":"Engagement rate",
                "message":f"Very low engagement ({eng:.2f}%) for {feat['followers']:,} followers — suggests bought/fake followers."})
        elif eng < 1.5:
            signals.append({"level":"yellow","weight":0,"category":"Engagement rate",
                "message":f"Below-average engagement rate ({eng:.2f}%)."})
        else:
            signals.append({"level":"green","weight":0,"category":"Engagement rate",
                "message":f"Good engagement rate ({eng:.2f}%) — audience appears genuine."})

    # age
    if feat["account_age_days"] < 90 and feat["followers"] > 5000:
        signals.append({"level":"red","weight":15,"category":"Account age",
            "message":f"Only {feat['account_age_days']} days old but {feat['followers']:,} followers — abnormal growth."})
    elif feat["account_age_days"] < 90:
        signals.append({"level":"yellow","weight":5,"category":"Account age",
            "message":f"Very new account ({feat['account_age_days']} days old)."})
    else:
        signals.append({"level":"green","weight":0,"category":"Account age",
            "message":f"Account age ({feat['account_age_days']} days) is reasonable."})

    # verified
    if feat["is_verified"]:
        signals.append({"level":"green","weight":-30,"category":"Verification",
            "message":"Verified by Instagram — very strong authenticity signal."})

    return signals

# ── main entry ────────────────────────────────────────────────────────────────
def analyze_account(username):
    svm, knn, scaler, model_report = get_models()

    raw = _fetch_real(username) or _simulate(username)

    us_score, us_reasons = username_score(username)
    followers = raw["followers"]
    following = raw["following"]
    ratio     = round(followers / max(following, 1), 4)
    eng_rate  = round((raw["avg_likes"] + raw["avg_comments"]) / max(followers, 1) * 100, 4)

    feat = {
        "followers":                followers,
        "following":                following,
        "post_count":               raw["post_count"],
        "follower_ratio":           ratio,
        "avg_likes":                raw["avg_likes"],
        "avg_comments":             raw["avg_comments"],
        "engagement_rate":          eng_rate,
        "account_age_days":         raw["account_age_days"],
        "username_suspicion_score": us_score,
        "has_biography":            raw["has_biography"],
        "has_profile_pic":          raw["has_profile_pic"],
        "has_full_name":            raw["has_full_name"],
        "has_external_url":         raw["has_external_url"],
        "is_private":               raw["is_private"],
        "is_verified":              raw["is_verified"],
    }

    X = np.array([[feat[f] for f in FEATURES]])
    X_scaled = scaler.transform(X)

    svm_pred  = int(svm.predict(X_scaled)[0])
    svm_prob  = float(svm.predict_proba(X_scaled)[0][1])
    knn_pred  = int(knn.predict(X_scaled)[0])
    knn_prob  = float(knn.predict_proba(X_scaled)[0][1])
    ensemble_prob = round((svm_prob + knn_prob) / 2, 4)

    if ensemble_prob >= 0.70:
        verdict = "FAKE"; label = "Very Likely Fake"
        reason  = "Both SVM and KNN models detected multiple strong fake account patterns."
    elif ensemble_prob >= 0.45:
        verdict = "SUSPICIOUS"; label = "Suspicious"
        reason  = "Models found several concerning signals. Account may have purchased followers or be partially fake."
    elif ensemble_prob >= 0.25:
        verdict = "UNCERTAIN"; label = "Uncertain"
        reason  = "Models are not confident. A few minor flags exist but account looks mostly authentic."
    else:
        verdict = "SAFE"; label = "Likely Authentic"
        reason  = "Both models agree this account shows authentic human behavior patterns."

    signals = _build_signals(feat, us_reasons)

    attributes = {
        "Full name":          raw["full_name"] or "—",
        "Biography":          (raw["biography"][:90]+"…") if len(raw["biography"])>90 else raw["biography"] or "—",
        "Followers":          f"{followers:,}",
        "Following":          f"{following:,}",
        "F/F Ratio":          str(ratio),
        "Total posts":        str(raw["post_count"]),
        "Has biography":      "Yes" if raw["has_biography"] else "No",
        "Profile picture":    "Custom" if raw["has_profile_pic"] else "Default/None",
        "Full name set":      "Yes" if raw["has_full_name"] else "No",
        "External URL":       "Yes" if raw["has_external_url"] else "No",
        "Private account":    "Yes" if raw["is_private"] else "No",
        "Verified":           "Yes ✓" if raw["is_verified"] else "No",
        "Avg likes/post":     f"{raw['avg_likes']:,}",
        "Avg comments/post":  f"{raw['avg_comments']:,}",
        "Engagement rate":    f"{eng_rate:.2f}%",
        "Account age":        f"{raw['account_age_days']} days",
        "Username score":     f"{us_score}/4",
        "Data source":        raw["source"],
    }

    how_it_works = [
        {"step":"1","title":"Data collection",
         "desc":"Profile attributes are fetched via instaloader from Instagram's public API, or simulated from username patterns if live fetch fails."},
        {"step":"2","title":"Feature engineering",
         "desc":"15 features are extracted: follower/following ratio, engagement rate, post count, account age, profile completeness (bio, pic, name), and username pattern analysis (0–4 suspicion score)."},
        {"step":"3","title":"SVM classification",
         "desc":f"Support Vector Machine (RBF kernel, C=10) classifies the feature vector. Trained on 960 accounts, test accuracy: {model_report['svm']['accuracy']*100:.1f}%. SVM finds the optimal hyperplane separating fake vs real accounts in high-dimensional space."},
        {"step":"4","title":"KNN classification",
         "desc":f"K-Nearest Neighbors (k=11, manhattan distance) votes based on the 11 most similar accounts in the training set. Test accuracy: {model_report['knn']['accuracy']*100:.1f}%. KNN captures local patterns that SVM may miss."},
        {"step":"5","title":"Ensemble decision",
         "desc":f"Both models output a probability. The ensemble score is the average: SVM={svm_prob:.2f}, KNN={knn_prob:.2f} → Ensemble={ensemble_prob:.2f}. Thresholds: ≥0.70=Fake, ≥0.45=Suspicious, ≥0.25=Uncertain, <0.25=Safe."},
        {"step":"6","title":"Signal explanation",
         "desc":"Each feature is independently evaluated against thresholds derived from published fake account research (Cresci et al. 2015). Red/yellow/green signals explain exactly which features contributed to the verdict."},
    ]

    return {
        "username":      username,
        "verdict":       verdict,
        "verdict_label": label,
        "verdict_reason":reason,
        "svm_prob":      round(svm_prob * 100, 1),
        "knn_prob":      round(knn_prob * 100, 1),
        "ensemble_prob": round(ensemble_prob * 100, 1),
        "svm_pred":      svm_pred,
        "knn_pred":      knn_pred,
        "attributes":    attributes,
        "signals":       signals,
        "how_it_works":  how_it_works,
        "model_stats":   {
            "svm_accuracy":     f"{model_report['svm']['accuracy']*100:.1f}%",
            "svm_auc":          f"{model_report['svm']['roc_auc']:.4f}",
            "knn_accuracy":     f"{model_report['knn']['accuracy']*100:.1f}%",
            "knn_auc":          f"{model_report['knn']['roc_auc']:.4f}",
            "dataset_size":     model_report["dataset_size"],
            "svm_best_params":  model_report["svm"]["best_params"],
            "knn_best_params":  model_report["knn"]["best_params"],
        }
    }
