# TikTok Content Classification — Exploratory Data Analysis (EDA)

Exploratory Data Analysis (EDA) developed as part of the **Google Advanced Data Analytics** case study, structured under the **PACE framework** (*Plan, Analyze, Construct, Execute*). The goal of this phase is to inspect 19,382 TikTok video records, engineer engagement rate features, and identify patterns that distinguish **claims** from **opinions** to prepare for a future classification model.

## Tools & Libraries
- **Python** (`pandas`, `NumPy`, `Matplotlib`)
- **Methodology:** PACE Framework & Exploratory Data Analysis (EDA)

## Key Findings
- **Dataset Overview & Class Balance:** Out of 19,382 videos, 9,608 (49.57%) are labeled as *claims*, 9,476 (48.89%) as *opinions*, and 298 (1.54%) have missing values. Among labeled entries, classes are balanced (50.35% claims vs. 49.65% opinions).
- **View Volume Disparity:** Claim videos average **501,029 views** (median: 501,555), more than 100× higher than opinion videos (**4,956 mean views**, median: 4,953).
- **Author Moderation Status:** Banned authors appear over 7× more frequently in claim videos (1,439 vs. 196), and authors under review appear over 3× more often (1,603 vs. 463).
- **Engagement Rates (Feature Engineering):** Normalizing engagement per view (`likes_per_view`, `comments_per_view`, `shares_per_view`) shows that claim videos consistently outperform opinion videos across every author status (~0.33–0.35 likes/view vs. ~0.21–0.23 for opinions), making engagement metrics strong candidate features for modeling.

## Visualization
![Average Views: Claim vs. Opinion](vistas_claim_vs_opinion.png)

## Files in this Repository
- `Tiktok_Project_Lab.py` — Full Python script covering data inspection, aggregation, feature engineering, and visualization.
- `vistas_claim_vs_opinion.png` — Bar chart comparing average views between claims and opinions.
- `TikTok_Executive_Summary.pdf` — Stakeholder-ready summary covering the PACE framework, key findings, and next steps.
