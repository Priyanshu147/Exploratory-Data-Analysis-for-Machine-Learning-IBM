# ICC Men's T20 World Cup 2024 — Exploratory Data Analysis for Machine Learning

> **IBM SkillsBuild / Coursera Capstone Project** | Exploratory Data Analysis (EDA) Applied to Cricket Analytics

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Objectives](#project-objectives)
- [Dataset Description](#dataset-description)
- [Methodology](#methodology)
  - [Step 1 – Data Loading](#step-1--data-loading)
  - [Step 2 – Data Cleaning](#step-2--data-cleaning)
  - [Step 3 – Feature Engineering](#step-3--feature-engineering)
  - [Step 4 – Data Merging](#step-4--data-merging)
  - [Step 5 – Exploratory Data Analysis](#step-5--exploratory-data-analysis)
  - [Step 6 – Hypothesis Testing](#step-6--hypothesis-testing)
  - [Step 7 – Visualization](#step-7--visualization)
- [Key Findings & Outcomes](#key-findings--outcomes)
- [Technologies & Requirements](#technologies--requirements)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Limitations & Future Work](#limitations--future-work)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

This project is a comprehensive **Exploratory Data Analysis (EDA)** study conducted on the **ICC Men's T20 World Cup 2024** statistics. It was developed as part of the **IBM Exploratory Data Analysis for Machine Learning** course on Coursera (IBM SkillsBuild).

The central research question driving this analysis is:

> **Does a team's batting strike rate significantly influence their probability of winning a T20 match?**

By combining real-world cricket performance data — spanning batting, bowling, fielding, wicket-keeping, and match results — this project demonstrates the full EDA pipeline: from raw data ingestion and cleaning through statistical hypothesis testing, providing actionable insights that could serve as a foundation for predictive machine learning models.

---

## Project Objectives

1. **Understand the data** — explore the structure, distributions, and relationships across all five datasets.
2. **Clean the data** — handle missing values and ensure data integrity before analysis.
3. **Engineer meaningful features** — derive new metrics (e.g., average strike rate per team) that better capture performance.
4. **Merge datasets** — combine player/team-level statistics with match outcomes to enable cross-dataset analysis.
5. **Perform EDA** — visualize distributions and patterns using industry-standard Python libraries.
6. **Conduct hypothesis testing** — apply a two-sample t-test to statistically evaluate whether batting strike rate is a significant predictor of match outcomes.
7. **Draw data-driven conclusions** — present findings that can guide future machine learning model development.

---

## Dataset Description

All five datasets contain statistics from the **ICC Men's T20 World Cup 2024** and are provided as CSV files.

| File | Description | Key Columns |
|------|-------------|-------------|
| `batting_stats_for_icc_mens_t20_world_cup_2024.csv` | Batting performance for each player across all matches | `Player`, `Team`, `Mat`, `Inns`, `Runs`, `HS`, `Ave`, `SR`, `100`, `50`, `0` |
| `bowling_stats_for_icc_mens_t20_world_cup_2024.csv` | Bowling performance including economy and wickets taken | `Player`, `Team`, `Mat`, `Inns`, `Balls`, `Runs`, `Wkts`, `BBI`, `Ave`, `Econ`, `SR` |
| `fielding_stats_for_icc_mens_t20_world_cup_2024.csv` | Fielding statistics including catches and dismissals | `Player`, `Team`, `Mat`, `Inns`, `Ct`, `Max`, `Ct/Inn` |
| `wk_stats_for_icc_mens_t20_world_cup_2024.csv` | Wicket-keeper dismissal statistics | `Player`, `Team`, `Mat`, `Inns`, `Dis`, `Ct`, `St`, `Max Dis Inns`, `Dis/Inn` |
| `match_results_for_icc_mens_t20_world_cup_2024.csv` | All match results including teams, winner, margin, and venue | `Team 1`, `Team 2`, `Winner`, `Margin`, `Ground`, `Match Date` |

> **Note:** The supplementary `Cricket_worldcup_2024.pdf` contains additional tournament context and reference documentation.

---

## Methodology

### Step 1 – Data Loading

All five CSV files are loaded into individual `pandas` DataFrames. An initial inspection (`head()`) is performed on each dataset to understand structure, column types, and data quality.

### Step 2 – Data Cleaning

Missing values across the batting, bowling, fielding, and wicket-keeping datasets are filled with `0`, under the assumption that missing entries represent no recorded performance (e.g., a bowler who did not take any wickets). Post-cleaning, all null counts are verified to confirm data integrity.

### Step 3 – Feature Engineering

A new derived metric is computed from the batting dataset:

- **Average Strike Rate per Team (`Average_SR`)** — the mean batting strike rate across all players grouped by their respective teams. This aggregated metric captures overall team-level batting aggression.

### Step 4 – Data Merging

The computed team-level average strike rate is merged with the match results dataset using the `Winner` column as the join key. This produces a unified DataFrame that pairs each match outcome with the winning team's average batting strike rate, enabling outcome-level analysis.

### Step 5 – Exploratory Data Analysis

The distribution of batting strike rates for winning teams is visualized using:

- **Histogram with KDE (Kernel Density Estimate)** — to understand the spread and central tendency of the winning teams' strike rates.

### Step 6 – Hypothesis Testing

A **Welch's two-sample t-test** (`ttest_ind` with `equal_var=False`) is performed to compare:

- **Group A:** Average batting strike rate of winning teams.
- **Group B:** Average batting strike rate of all teams in the tournament.

**Hypotheses:**
- **H₀ (Null):** There is no significant difference in batting strike rate between winning and all teams — strike rate does not significantly affect match outcomes.
- **H₁ (Alternative):** Winning teams have a statistically significantly higher batting strike rate — strike rate is a meaningful predictor of match outcomes.

**Decision criterion:** p-value < 0.05 → reject H₀.

### Step 7 – Visualization

A comparative histogram overlaying both distributions (winning teams vs. all teams) is produced to visually reinforce the statistical findings.

---

## Key Findings & Outcomes

- **Feature Engineering:** Teams with higher aggregated batting strike rates were identifiable as a distinct subgroup when compared against the full tournament population.
- **Hypothesis Testing Result:** The t-test outcome determines whether batting strike rate is statistically significant. If **p < 0.05**, the analysis supports the claim that *teams with a higher batting strike rate are more likely to win matches* — a potentially valuable feature for predictive ML models. If **p ≥ 0.05**, batting strike rate alone does not sufficiently differentiate winners.
- **Visual Insight:** The distribution plots reveal overlap between winning and all-team strike rates, highlighting that while strike rate is a relevant metric, match outcomes in T20 cricket are multi-factorial.
- **Data Pipeline Demonstrated:** The full EDA pipeline — loading → cleaning → feature engineering → merging → visualization → hypothesis testing — is shown to be effective for real-world cricket analytics data.

---

## Technologies & Requirements

### Prerequisites

- Python **3.8+**

### Python Libraries

| Library | Purpose | Install |
|---------|---------|---------|
| `pandas` | Data loading, cleaning, merging, and feature engineering | `pip install pandas` |
| `matplotlib` | Base plotting library for visualizations | `pip install matplotlib` |
| `seaborn` | Statistical data visualization (histograms, KDE plots) | `pip install seaborn` |
| `scipy` | Statistical hypothesis testing (Welch's t-test) | `pip install scipy` |
| `jupyter` | Interactive notebook environment | `pip install jupyter` |

### Installation

```bash
pip install pandas matplotlib seaborn scipy jupyter
```

Or install all dependencies at once using the standard data science stack:

```bash
pip install -r requirements.txt
```

> If a `requirements.txt` is not present, install the libraries listed in the table above individually.

---

## Project Structure

```
├── IBM PROJECT.ipynb                               # Main Jupyter Notebook (full EDA pipeline)
├── batting_stats_for_icc_mens_t20_world_cup_2024.csv   # Batting statistics dataset
├── bowling_stats_for_icc_mens_t20_world_cup_2024.csv   # Bowling statistics dataset
├── fielding_stats_for_icc_mens_t20_world_cup_2024.csv  # Fielding statistics dataset
├── wk_stats_for_icc_mens_t20_world_cup_2024.csv        # Wicket-keeping statistics dataset
├── match_results_for_icc_mens_t20_world_cup_2024.csv   # Match results dataset
├── Cricket_worldcup_2024.pdf                       # Tournament reference document
└── README.md                                       # Project documentation (this file)
```

---

## How to Run

1. **Clone the repository:**

   ```bash
   git clone https://github.com/Priyanshu147/Exploratory-Data-Analysis-for-Machine-Learning-IBM.git
   cd Exploratory-Data-Analysis-for-Machine-Learning-IBM
   ```

2. **Install dependencies:**

   ```bash
   pip install pandas matplotlib seaborn scipy jupyter
   ```

3. **Launch Jupyter Notebook:**

   ```bash
   jupyter notebook "IBM PROJECT.ipynb"
   ```

4. **Run all cells** sequentially from top to bottom (`Kernel → Restart & Run All`) to reproduce the complete analysis.

---

## Limitations & Future Work

### Current Limitations

- **Single metric focus:** The analysis centers on batting strike rate. Match outcomes in T20 cricket are influenced by a much wider set of factors (bowling economy, fielding efficiency, toss decisions, pitch conditions, etc.).
- **Missing value strategy:** Filling missing values with `0` may introduce bias — a player who did not bat is treated the same as a player who scored zero.
- **Aggregated team metric:** Using the team-level *average* strike rate averages out the impact of individual match performances, which can obscure within-team variability.
- **Sample size:** The T20 World Cup dataset is relatively small (limited number of matches), which may reduce the statistical power of the t-test.

### Future Work

- **Multi-feature analysis:** Incorporate bowling economy rates, wicket tallies, fielding dismissals, and net run rate as additional predictive features.
- **Machine learning models:** Use the engineered features as inputs to classification models (e.g., Logistic Regression, Random Forest, XGBoost) to predict match winners.
- **Player-level analysis:** Identify top performers across all disciplines using ranking algorithms.
- **Time-series analysis:** Track team performance progression across the tournament stages (group → semi-final → final).
- **Interactive dashboards:** Build interactive visualizations using Plotly or Streamlit for richer exploration.

---

## Acknowledgements

- **IBM SkillsBuild / Coursera** — for the course framework and project structure (*Exploratory Data Analysis for Machine Learning*).
- **ESPN Cricinfo / ICC** — as the primary data sources for T20 World Cup 2024 statistics.
- **Python open-source community** — for the libraries (`pandas`, `matplotlib`, `seaborn`, `scipy`) that power this analysis.

---

*This project was completed as part of the IBM Exploratory Data Analysis for Machine Learning professional certificate program.*
