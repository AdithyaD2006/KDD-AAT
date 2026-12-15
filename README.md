# Bengaluru Urban Traffic Pattern Discovery & Anomaly Detection (KDD)

Knowledge Discovery in Databases (KDD) project analyzing urban traffic patterns, corridor congestion, operational association rules, and travel-time anomalies in Bengaluru, paired with a lightweight interactive Streamlit dashboard.

## Repository Contents

- [`Bangalore_Traffic_KDD_Project.ipynb`](Bangalore_Traffic_KDD_Project.ipynb) — Single Kaggle-ready notebook containing data cleaning, feature engineering, hyperparameter tuning, 6 KDD mining techniques, anomaly detection, and summary exports to `outputs/`.
- [`app.py`](app.py) — Single-file Streamlit frontend that reads precomputed summaries from `outputs/` across 5 interactive tabs.
- [`requirements.txt`](requirements.txt) — Python dependencies for running the Streamlit dashboard (`streamlit`, `pandas`, `numpy`, `plotly`, `pydeck`).

## KDD Methodology

1. **Data Cleaning & Plausibility Screening:** Deduplicates records, imputes missing values, filters coordinates to the Bengaluru envelope (`12.6–13.3° N`, `77.2–78.0° E`), and excludes physically invalid measurements (`<= 0` distance/speed/road capacity/travel time or invalid hour).
2. **Feature Separation & Tuning:** Separates traffic-state features (`speed`, `vehicle_capacity_ratio`, `delay_per_km`) from context features (`distance`, `signal_time`, `hour_sin`, `hour_cos`, `weather`). Tunes `k = 2..8` via Elbow inertia and Silhouette score, and tunes DBSCAN `eps` via a 20-NN `NearestNeighbors` k-distance curve.
3. **Six Data-Mining Techniques:**
   - **K-Means**
   - **DBSCAN**
   - **BIRCH**
   - **Agglomerative Hierarchical Clustering** (Ward linkage on a 5,000-row subset)
   - **Gaussian Mixture Model (GMM)**
   - **FP-Growth** (non-tautological mining of `[Weather, Day, HourBand, SignalBand, DistanceBand]` against `Congestion=...`)
4. **Multi-Method Anomaly Detection:** Cross-checks **Robust IQR** (`3 × IQR` on `travel_time_deviation`), **DBSCAN noise (`-1`)**, and an **Isolation Forest** validation baseline.

## Quickstart

### 1. Generate `outputs/` on Kaggle
1. Upload [`Bangalore_Traffic_KDD_Project.ipynb`](Bangalore_Traffic_KDD_Project.ipynb) to Kaggle and attach the dataset:
   `/kaggle/input/datasets/asshridattaaigal/bangalore-traffic-analysis-dataset/bangalore_routes.csv`
2. Run all cells to generate the `outputs/` folder (`/kaggle/working/outputs`).
3. Download `outputs/` and place it in the root of this repository alongside `app.py`.

> **Note for Git / GitHub:** `outputs/route_congestion_summary.csv` is ~319 MB (above GitHub's 100 MB file size limit), so keep `route_congestion_summary.csv` (and any raw dataset CSV) local rather than committing it to GitHub without Git LFS.

### 2. Run the Streamlit Dashboard Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Dashboard Tabs
1. **Overview & Data Quality:** Raw vs. cleaned counts, exclusion audit, congestion breakdown, and precomputed EDA distributions.
2. **Bengaluru Traffic Hotspot Map:** Interactive PyDeck map with **Area-to-Area Corridors (Aggregated)**, **Destination Hubs (Aggregated)**, and **Exact Stop-to-Stop Routes** views plus observation/congestion filters.
3. **Clustering & Model Comparison:** 5-model Silhouette/Davies–Bouldin comparison, `k = 2..8` and 20-NN tuning curves, cluster profiles, and 2D PCA cluster scatter.
4. **Association Rules (FP-Growth):** Interactive `min_support`, `min_confidence`, `min_lift`, weather, and peak/time-band filters.
5. **Anomaly Inspector:** Robust IQR, DBSCAN noise, and Isolation Forest summary counts, overlap chart, and filterable anomaly table/scatter view.
