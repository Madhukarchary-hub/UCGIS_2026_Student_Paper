# Mosquito Forecasting Project

## Spatiotemporal Forecasting for Proactive Vector Control

**Integrating Weather-Lagged Prediction Models with Spatial Optimization to Enhance Mosquito Surveillance Networks**

---

## 📁 Project Structure

```
Mosquito_Forecasting_Project/
│
├── README.md                    # This file
├── requirements.txt             # Python dependencies
│
├── data/
│   ├── raw/                     # Original unmodified data
│   │   └── Vector_Control_Merged_Updated.xlsx
│   │
│   ├── processed/               # Cleaned and feature-engineered data
│   │   ├── mosquito_modeling_data.csv      # Full dataset (2,580 rows)
│   │   └── mosquito_modeling_ready.csv     # Valid rows only (2,141 rows)
│   │
│   └── weather/                 # Weather data with lag features
│       └── weather_features.csv
│
├── notebooks/
│   └── Mosquito_Forecasting_Data_Preparation.ipynb  # Main analysis notebook
│
├── src/
│   └── mosquito_feature_engineering.py    # Production-ready pipeline script
│
├── figures/
│   ├── eda_visualizations.png   # Exploratory data analysis plots
│   └── correlation_heatmap.png  # Feature correlation matrix
│
└── docs/
    └── Feb_5_Draft_Spatiotemporal_Forecasting_Paper.docx  # Research paper draft
```

---

## 🎯 Project Overview

### Research Problem
Municipal vector control programs rely on fixed surveillance trap networks to monitor mosquito abundance. However, most systems function **reactively**, responding only after populations have expanded. The environmental conditions that produce adult mosquitoes occur **1-3 weeks earlier** (egg-to-adult developmental cycle).

### Our Approach
This project integrates:
1. **Temporal pattern analysis** of mosquito abundance
2. **Weather-lagged predictive modeling** (7-28 day lags)
3. **Spatial interpolation** using Kriging
4. **Surveillance coverage optimization** using MCLP

### Study Area
- **Location:** Corpus Christi, Texas
- **Period:** May 2024 - September 2025
- **Traps:** 15 surveillance locations
- **Total Captures:** 12,055 mosquitoes

---

## 📊 Data Summary

### Raw Data (Vector_Control_Merged_Updated.xlsx)
| Sheet | Description | Rows |
|-------|-------------|------|
| Trap Counts | Daily mosquito counts by trap | 172 |
| Adulticide | Adult mosquito spray records | 470 |
| Larvicide | Larva treatment records | 41 |
| Dunks | Mosquito dunk applications | 136 |
| Specimen Test Results | Disease testing results | 8 |
| Citizen Reports | Public complaints | 43 |

### Processed Data Features (108 columns)
| Category | Count | Examples |
|----------|-------|----------|
| Weather Lags | ~50 | `temp_mean_lag7`, `precip_cum14_lag7` |
| Rolling Aggregates | ~20 | `temp_mean_roll14`, `degree_days_cum14` |
| Temporal | 9 | Year, Month, cyclical encodings |
| Trap Historical | 5 | `prev_count`, `trap_count_roll3` |
| Interactions | 5 | `temp_humidity_interact`, `temp_optimal_lag7` |
| Spatial | 2 | Latitude, Longitude |

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook
```bash
cd notebooks
jupyter notebook Mosquito_Forecasting_Data_Preparation.ipynb
```

### 3. Or Run the Python Script
```bash
python src/mosquito_feature_engineering.py
```

---

## ⚠️ Important Notes

### Weather Data
The current weather data is **synthetic** (generated to match Corpus Christi climate patterns). 

**For production use, replace with real data from Open-Meteo API:**

```python
import openmeteo_requests

params = {
    "latitude": 27.7506,
    "longitude": -97.4018,
    "start_date": "2024-04-01",
    "end_date": "2025-09-30",
    "daily": ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
              "precipitation_sum", "relative_humidity_2m_mean", 
              "wind_speed_10m_max", "dew_point_2m_mean"]
}
```

### Trap Coordinates
Coordinates are approximate geocoded values. Verify with actual GPS readings for production use.

---

## 📈 Key Findings

1. **Spatial Concentration:** Top 4 traps account for 66.8% of captures
   - 8545 S. Staples (22.6%)
   - 337 Yorktown (17.5%)
   - 402 Hanger Ln (14.5%)
   - 14202 Commodores (12.2%)

2. **Target Distribution:** Highly skewed
   - Mean: 5.63
   - Median: 1.0
   - Zero counts: ~45%
   - Max: 436

3. **Bimodal Seasonality:** Peaks in spring (Apr-May) and fall (Sep-Oct)

4. **Strongest Predictors:**
   - Previous trap counts (autocorrelation)
   - Temperature at 7-14 day lags
   - Cumulative precipitation at 7-14 day lags

---

## 🔜 Next Steps

### Modeling Phase
- [ ] Implement temporal cross-validation
- [ ] Train Random Forest / XGBoost models
- [ ] Implement DLNM for nonlinear weather-lag relationships
- [ ] Feature selection using SHAP values

### Spatial Analysis Phase
- [ ] Ordinary Kriging interpolation
- [ ] Voronoi tessellation for coverage analysis
- [ ] MCLP optimization for trap placement

### Validation
- [ ] Forecast horizon testing (7, 14, 21 days)
- [ ] Leave-one-trap-out cross-validation
- [ ] Operational evaluation with vector control staff

---

## 📚 References

1. Roth et al. (2023). The influence of weather on mosquito population dynamics. *Parasites & Vectors*
2. Baak-Baak et al. (2024). Modeling lagged weather effects on Culex tarsalis. *Acta Tropica*
3. Liu et al. (2019). Climate-driven mosquito density predicts dengue dynamics. *PNAS*
4. Fernández-Martínez et al. (2025). Forecasting invasive mosquitoes with ML. *Parasites & Vectors*

---

## 👤 Author

[Your Name]  
[Your Institution]  
February 2026

---

## 📄 License

This project is for academic research purposes.
