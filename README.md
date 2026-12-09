# Income Inequality Across US Counties

CMPSC 445 - Machine Learning Final Project

## Overview

This project uses socioeconomic data from the US Census Bureau to estimate income inequality across US counties. Income inequality is represented by the Gini coefficient, and four regression models are compared to determine which socioeconomic characteristics are most useful for predicting it.

The project also examines historical changes in inequality across the 2014, 2019, and 2024 American Community Survey (ACS) five-year releases.

## Project Report and Demonstration

- [Project Report](REPORT.md)
- [Demonstration Video (Google Drive)](https://drive.google.com/file/d/1nhbOqpGHOYncqfVb7G0YoRwCEPEYiliD/view?usp=sharing)

## Results

The processed 2024 dataset contains 3,133 counties and 15 model input features, with no missing values or duplicate county identifiers. The historical dataset contains 9,428 county-year observations.

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 0.013641 | 0.018809 | 0.701765 |
| Ridge Regression | 0.013645 | 0.018810 | 0.701711 |
| Gradient Boosting | 0.015100 | 0.020868 | 0.632862 |
| Random Forest | 0.015570 | 0.022085 | 0.588818 |

Linear Regression was selected based on the lowest test RMSE. Per capita income, median household income, and poverty rate were the three most important predictors according to permutation importance.

![Model performance comparison](results/ml/figures/model_comparison.png)

## Repository Structure

```text
CMPSC445_Project2/
|-- collect_data.py           Census API data collection
|-- inspect_data.py           Raw data inspection and validation
|-- process_data.py           Data cleaning and feature engineering
|-- exploratory_analysis.py   Statistical analysis and visualizations
|-- historical_analysis.py    Historical data collection and comparison
|-- data_dictionary.py        Dataset documentation generation
|-- train_models.py           Regression training and evaluation
|-- app.py                    Streamlit entry point and navigation
|-- utils.py                  Cached data and model loaders
|-- views/                    Six application pages
|-- .streamlit/               Application theme configuration
|-- data/
|   |-- raw/                  Original Census datasets
|   |-- processed/            Modeling and historical datasets
|   `-- data_dictionary.csv   Column descriptions and roles
|-- results/
|   |-- figures/              Exploratory and historical visualizations
|   `-- ml/                   Trained model, evaluation results and figures
|-- assets/                   Application screenshots
|-- requirements.txt          Python dependencies
|-- REPORT.md                 Detailed project report
`-- README.md                 Project overview and usage instructions
```

## Installation

Clone the repository and install the dependencies from the project root:

```bash
git clone https://github.com/ACW5847/CMPSC445_Project2.git
cd CMPSC445_Project2
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The saved model metadata records Scikit-learn version 1.9.1. Use the matching version where available and verify compatibility before loading the model. The current requirements file does not pin that version.

## Running the Analysis

The raw and processed datasets are already included in the repository. A Census API key is not required to use the existing datasets or retrain the models.

To reproduce the preprocessing, exploratory analysis, and model training from the included data, run the following commands from the project root:

```bash
python inspect_data.py
python process_data.py
python exploratory_analysis.py
python historical_analysis.py
python data_dictionary.py
python train_models.py
```

To download the original 2024 Census data again, obtain a free API key from the [US Census Bureau](https://api.census.gov/data/key_signup.html) and configure it as an environment variable. For Windows PowerShell:

```powershell
$env:CENSUS_API_KEY = "YOUR_API_KEY"
python collect_data.py
```


## Application

Launch the application from the repository root:

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser. The application uses the included data and trained model; no Census API key or retraining is required for normal use.

The sidebar provides six pages: Overview, County Explorer, Historical Trends, Model Performance, Feature Importance, and Predict Inequality. Select a state and county in County Explorer to view actual and predicted Gini coefficients. Predict Inequality also supports hypothetical adjustments to socioeconomic inputs, with dependent features recalculated automatically.

Additional frontend implementation details are available in [views/README.md](views/README.md).

The trained model is stored in `results/ml/best_model.pkl`. Model information and required feature ordering are available in `results/ml/model_metadata.json`. Additional evaluation details can be found in the [machine learning results README](results/ml/README.md).

![Income Inequality Explorer](assets/overview.png)

## Data Source

- [US Census Bureau - American Community Survey](https://www.census.gov/programs-surveys/acs)
- [2024 ACS API Variable Catalog](https://api.census.gov/data/2024/acs/acs5/variables.html)


## Team Contributions

Our three-person team divided the project into data processing and analysis, machine learning and model evaluation, and application development. Individual contributions are documented in the [project report](REPORT.md).
