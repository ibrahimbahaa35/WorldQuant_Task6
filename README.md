from pathlib import Path

readme = r"""# Unsupervised Learning: Exploring Financial Segments

## Project Overview

This project explores household financial characteristics in the **2019 Survey of Consumer Finances (SCF)** using **unsupervised learning**. It focuses on households that are concerned about their ability to obtain credit (`TURNFEAR == 1`), applies **K-Means clustering** to identify groups with similar financial profiles, and presents interactive visualizations through a **Dash** dashboard.

The notebook covers data exploration, feature analysis, clustering evaluation, feature scaling, dimensionality reduction with PCA, cluster interpretation, and interactive dashboard development.

## Objectives

- Explore the SCF 2019 dataset and understand the characteristics of credit-fearful households.
- Compare demographic and financial characteristics across credit-fearful and non-credit-fearful households.
- Identify useful financial features for clustering.
- Apply K-Means clustering to group households with similar financial profiles.
- Evaluate candidate cluster counts using inertia and silhouette scores.
- Use PCA to visualize clusters in two dimensions.
- Build an interactive dashboard to explore feature variance and clustering results.

## Dataset

The notebook loads a compressed CSV file named **`SCFP2019.csv.gz`**.

- **Source referenced by the notebook:** 2019 Survey of Consumer Finances (SCF).
- **Expected file location:** the notebook's working directory, unless the path in the code is changed.
- **Main filtering variable:** `TURNFEAR`.
  - `TURNFEAR == 1`: credit-fearful households, selected for the clustering analysis.
- The notebook also examines variables including `AGE`, `AGECL`, `RACE`, `INCCAT`, `ASSET`, `HOUSES`, `INCOME`, `DEBT`, `EDUC`, and `NETWORTH`.

> The dataset itself is not embedded in this README. You must obtain `SCFP2019.csv.gz` separately and make it accessible at the path used in the notebook.

## Technologies and Libraries

The notebook uses:

- **Python** — main programming language.
- **pandas** — data loading, filtering, grouping, and tabular analysis.
- **NumPy** — numerical operations.
- **Matplotlib** and **Seaborn** — exploratory plots and statistical visualizations.
- **Plotly Express** — interactive charts.
- **Dash** — interactive web dashboard.
- **scikit-learn** — K-Means, StandardScaler, PCA, pipelines, and silhouette scoring.
- **SciPy** — trimmed variance calculation through `scipy.stats.mstats.trimmed_var`.

## Project Workflow

### 1. Import Libraries and Load Data

The notebook imports the required libraries and reads the compressed dataset:

```python
df = pd.read_csv("SCFP2019.csv.gz")
```

It then inspects the dataset using:
- `head()` and `tail()` to preview records.
- `shape` to inspect the number of rows and columns.
- Unique values and frequency counts to understand selected variables.

### 2. Exploratory Data Analysis

The notebook investigates demographic and financial characteristics, with particular attention to the credit-fearful subset.

**Credit-fearful households**

```python
mask = df["TURNFEAR"] == 1
df_mask = df[mask]
```

The exploratory analysis includes:

- **Age:** examines age groups (`AGECL`) and the distribution of actual ages (`AGE`). The notebook maps numeric age-group codes to labels such as `Under 35`, `35-44`, `45-54`, `55-64`, `65-74`, and `75 or Older`.
- **Race:** maps numeric `RACE` codes to descriptive categories and examines their relative frequencies in the filtered subset.
- **Income:** maps `INCCAT` codes to income categories and compares income-category distributions by `TURNFEAR`.
- **Education:** compares the distribution of education categories between credit-fearful and non-credit-fearful households.
- **Financial relationships:** calculates correlation matrices for `ASSET`, `HOUSES`, `INCOME`, `DEBT`, and `EDUC`, both for the full dataset and for the credit-fearful subset.
- **Scatter plots:** examines relationships between `DEBT` and `ASSET`, and between `DEBT` and `HOUSES`.

The notebook's written observations include that lower-income households appear more credit-fearful, that intermediate education levels show notable credit-fearful representation, and that debt appears more linearly related to housing values than to asset values in the displayed scatter plots. These are exploratory observations from this dataset, not causal conclusions.

### 3. Data Wrangling and Initial Features

A helper function loads the data and filters it to credit-fearful households:

```python
def wrangle(file_path):
    df = pd.read_csv(file_path)
    df = df[df["TURNFEAR"] == 1]
    return df
```

The initial clustering feature matrix uses:

```python
X = final_df[["DEBT", "HOUSES"]]
```

### 4. Initial K-Means Clustering

The notebook first fits a K-Means model with three clusters:

```python
simple_model = KMeans(n_clusters=3, random_state=42)
simple_model.fit(X)
```

It examines:
- Cluster labels assigned to observations.
- Cluster centroids.
- A scatter plot of debt against housing values, with points colored by cluster.
- **Inertia**, which measures within-cluster sum of squared distances.
- **Silhouette score**, which evaluates how well observations fit their assigned clusters relative to other clusters.

It tests cluster counts from **2 through 12** and plots inertia and silhouette scores. The notebook's written interpretation selects **4 clusters** as a useful choice based on the displayed evaluation plots.

### 5. Feature Selection and Variance Analysis

The notebook narrows the filtered dataset to households with:

```python
final_df = final_df[final_df["NETWORTH"] < 2e6]
```

It then compares feature variance using two approaches:

- **Ordinary variance:** calculates variance for each feature.
- **Trimmed variance:** uses `trimmed_var` to reduce the influence of extreme values.

The notebook ranks features by variance, visualizes the top features, and selects the five highest trimmed-variance features for the final clustering feature matrix:

```python
high_5_cols = top_10_trim_var.tail(5).index.tolist()
X = final_df[high_5_cols]
```

The notebook notes that trimming reduces the scale of variance values and changes the feature ranking, because extreme observations have less influence.

### 6. Feature Scaling

The selected features are standardized with `StandardScaler`:

```python
standard = StandardScaler()
X_scaled_data = standard.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled_data, columns=X.columns)
```

The resulting features have approximately:
- Mean = 0
- Standard deviation = 1

Scaling is important because K-Means uses distance calculations and features with larger numeric scales could otherwise dominate the clustering.

### 7. Final K-Means Model and Evaluation

The notebook evaluates cluster counts from **2 to 12** using a pipeline containing `StandardScaler` and `KMeans`:

```python
model = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=k, random_state=42)
)
```

For each candidate cluster count, it records:
- Inertia
- Silhouette score

It plots both metrics and fits the final model with **4 clusters**:

```python
final_model = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=4, random_state=42)
)
final_model.fit(X)
```

### 8. Cluster Interpretation

The notebook groups the selected feature data by the cluster labels and calculates mean feature values for each cluster. It visualizes these cluster profiles with a grouped Plotly bar chart.

This provides a way to compare the financial characteristics of the four groups. Cluster numbers are identifiers only; they do not represent an inherent ranking or category.

### 9. PCA Visualization

The notebook applies **Principal Component Analysis (PCA)** with two components to represent the observations in two dimensions:

```python
pca = PCA(n_components=2, random_state=42)
X_pca_data = pca.fit_transform(X)
```

It creates a scatter plot of `PC1` against `PC2`, coloring points by their K-Means cluster labels. The notebook's written observation is that the four clusters are separated along the first principal component, while some groups are densely packed near zero.

PCA is used here for visualization; the principal components are not the original financial variables.

### 10. Interactive Dash Dashboard

The notebook builds a Dash application titled **Survey of Consumer Finances**.

The dashboard contains:

- A **High Variance Features** bar chart.
- A radio selection to switch between **Trimmed** and **Not Trimmed** variance.
- A slider to choose the number of clusters from **2 to 12**.
- Displayed **inertia** and **silhouette score** metrics.
- A **PCA scatter plot** colored by cluster label.

The dashboard uses callbacks to update the charts and metrics when the selected variance method or cluster count changes.

The app is launched from the notebook using:

```python
app.run(jupyter_mode="tab", port=8051, debug=True)
```

## How to Run the Project

1. Download or otherwise obtain the `SCFP2019.csv.gz` dataset.
2. Place it in the same working directory as the notebook, or update the CSV path in the notebook.
3. Install the required Python packages (see the installation section below).
4. Open `Task6_WorldQuantUniversity.ipynb` in Jupyter Notebook or JupyterLab.
5. Run the notebook cells in order, from top to bottom.
6. When the final Dash cell runs, open the dashboard tab or the local URL provided by the notebook environment.

### Installation

Install the main dependencies with pip:

```bash
pip install pandas numpy matplotlib seaborn plotly dash scikit-learn scipy jupyter
```

If you use a managed Jupyter environment, some or all of these packages may already be installed.

## Key Parameters

| Parameter | Value in notebook | Purpose |
|---|---:|---|
| Credit-fearful filter | `TURNFEAR == 1` | Selects households for clustering |
| Net-worth filter | `NETWORTH < 2e6` | Restricts the later feature-selection dataset |
| Initial features | `DEBT`, `HOUSES` | Used in the first clustering experiment |
| Candidate cluster counts | 2–12 | Compared using inertia and silhouette score |
| Final cluster count in notebook | 4 | Used for the final static clustering model |
| Random state | 42 | Makes K-Means initialization reproducible |
| PCA components | 2 | Enables two-dimensional visualization |
| Dashboard cluster slider | 2–12 | Lets users explore different cluster counts |
| Dashboard port | 8051 | Port specified when launching Dash |

## Main Findings Recorded in the Notebook

- The exploratory analysis indicates differences in credit-fearfulness across income categories.
- The notebook reports that intermediate education categories have notable credit-fearful representation.
- In the filtered subset, the debt-versus-housing scatter plot appears more linear than the debt-versus-assets scatter plot.
- Trimmed variance changes the ranking of high-variance features by reducing the influence of extreme values.
- The notebook selects four clusters for its final static K-Means model based on the plotted evaluation metrics.
- The final cluster profiles and PCA scatter plot are used to inspect differences and separation among the groups.

These findings describe the notebook's analysis and visual interpretations. They should not be treated as proof of causation or as financial advice.

## Notes and Reproducibility

- Run cells in order because later sections depend on variables and functions created earlier.
- The CSV file must be available at the path passed to `pd.read_csv`.
- K-Means results are made more reproducible by setting `random_state=42`.
- The dashboard recalculates the model when its controls change, so response time depends on dataset size and the selected configuration.
- The static final model uses four clusters, while the dashboard allows users to explore between two and twelve clusters.
- In the dashboard helper, trimmed variance is calculated with `limits=(0.1, 0.1)`, trimming 10% from each tail.
- The notebook's PCA dashboard helper applies PCA to the selected feature matrix directly, while the K-Means model is built in a pipeline that standardizes its input. Keep this implementation detail in mind when interpreting the dashboard's PCA view.
- The notebook does not report fixed numeric inertia or silhouette results in this README because those values depend on executing the notebook with its dataset and environment.

## Limitations

- The analysis is observational and descriptive; clustering does not establish causal relationships.
- K-Means requires the number of clusters to be chosen in advance.
- K-Means is sensitive to feature scaling, outliers, and the geometry of the data.
- The selected features and cluster count reflect the notebook's workflow and evaluation, not a universally optimal segmentation.
- Cluster labels are arbitrary identifiers and need domain interpretation before being used for decisions.
- The notebook's conclusions depend on the SCF 2019 data and the filters applied.

## Project Structure

```text
project/
├── Task6_WorldQuantUniversity.ipynb
├── SCFP2019.csv.gz
└── README.md
```

## Conclusion

This project demonstrates an end-to-end unsupervised learning workflow for exploring financial segments in the 2019 Survey of Consumer Finances. It combines exploratory data analysis, variance-based feature selection, standardization, K-Means clustering, silhouette and inertia evaluation, PCA visualization, and a Dash dashboard. The result is an interactive way to examine patterns among credit-fearful households and compare the financial profiles of the resulting clusters.
"""
out = Path("/mnt/data/README.md")
out.write_text(readme, encoding="utf-8")
print(f"Created {out} ({len(readme)} characters)")
