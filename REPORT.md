# Income Inequality Across US Counties

CMPSC 445 - Machine Learning

## 1. Description of the Project

### Objective

Our objective is to analyze income inequality across US counties and determine how accurately machine learning can estimate it using socioeconomic and demographic characteristics. We measure inequality using the Gini coefficient and compare four regression models trained on US Census data.

We also examine the most informative predictors, geographic differences, and changes in inequality across three non-overlapping American Community Survey (ACS) periods. Our Streamlit application allows users to explore county statistics and generate predictions.

### Significance

Income inequality is an important form of economic disparity. Two counties may have similar average incomes while having substantially different distributions of income among households. Examining income alone is therefore insufficient to understand the economic conditions of a community.

We approach polarization through economic disparity rather than political disagreement. By combining predictive modeling and historical analysis, we aim to identify relationships between inequality and factors such as poverty, education, employment, and housing, rather than establish causation or recommend policies.

## 2. Team Contributions

We divided the project into three primary areas of responsibility:

- **Anthony Wert - Data Processing and Analysis:** Census API data collection, dataset inspection, cleaning, feature engineering, validation, exploratory analysis, historical analysis, data documentation, and preparation of the final report, README, and demonstration video.
- **Chaitanya Anand - Machine Learning:** Regression model implementation, training and testing, model comparison, feature importance analysis, evaluation visualizations, and export of the trained model.
- **Vrutti Patel - Application Development:** Web interface development, integration of the trained model, presentation of county statistics and analytical results, and application testing and hosting.

To expand the scope for our three-person team, we included nationwide coverage, four regression models, feature importance analysis, three historical survey periods, and a six-page application with county-level inference and custom predictions.

## 3. Data Collection

### Data Source and Collection Method

We obtained data from the US Census Bureau's ACS five-year estimates through the Census API. We selected this source because it provides standardized socioeconomic estimates for counties and county equivalents nationwide, including sparsely populated areas.

The primary dataset uses the 2024 ACS five-year release, which represents estimates collected during 2020-2024. The `collect_data.py` script submits an authenticated HTTP request using the Python Requests library, converts the returned JSON data into a Pandas DataFrame, assigns descriptive names to Census variables, and exports the results as a CSV file. The API key is stored in an environment variable rather than in the source code.

The original dataset contains 3,144 county observations and 27 columns, including 22 Census variables and five identification or temporal fields. It covers all 50 states and the District of Columbia; US territories are excluded. Each observation is identified by a five-digit county FIPS code formed from its state and county codes.

The following Census tables were used:

| ACS table | Information collected |
|---|---|
| B19083 | Gini coefficient and margin of error |
| B19013 | Median household income |
| B01003 | Total population |
| B01002 | Median age |
| B19301 | Per capita income |
| B17001 | Poverty status and population below poverty level |
| B23025 | Employment and labor force status |
| B15003 | Educational attainment |
| B25077 | Median owner-occupied home value |
| B25064 | Median monthly gross rent |
| B25003 | Housing tenure |
| B25010 | Average household size |

Source: [2024 ACS five-year API variable catalog](https://api.census.gov/data/2024/acs/acs5/variables.html).

### Historical Data

Additional Gini coefficients, Gini margins of error, and population estimates were collected from the 2014 and 2019 ACS five-year releases. These were combined with the corresponding fields from the original 2024 dataset.

| Release | Survey period | Observations |
|---|---|---:|
| 2014 | 2010-2014 | 3,142 |
| 2019 | 2015-2019 | 3,142 |
| 2024 | 2020-2024 | 3,144 |
| Total | | 9,428 |

We use these non-overlapping periods for descriptive comparisons only, avoiding repeated county observations in training and the need to adjust historical monetary values for inflation.

### Representative Data

The following records are representative samples of our 2024 dataset.

| County | FIPS | Population | Median household income | Gini |
|---|---|---:|---:|---:|
| Autauga County, Alabama | 01001 | 59,947 | $72,481 | 0.4752 |
| Baldwin County, Alabama | 01003 | 246,989 | $78,775 | 0.4558 |
| Barbour County, Alabama | 01005 | 24,643 | $46,042 | 0.4957 |

The original Gini estimates ranged from 0.2834 to 0.7267, with a mean of approximately 0.4480. All 3,144 original observations had valid Gini values.

![Distribution of county income inequality](results/figures/gini_distribution.png)

*Figure 1. Distribution of Gini coefficients in the cleaned 2024 modeling dataset.*

## 4. Data Processing and Feature Engineering

### Data Cleaning

We used `inspect_data.py` to check for missing or invalid values, duplicates, and unusual observations. Although the original dataset had no conventional missing values, 13 negative Census placeholder values were found in three monetary variables.

| Variable | Invalid values |
|---|---:|
| Median household income | 1 |
| Median home value | 5 |
| Median rent | 7 |
| Total | 13 |

These values occurred across 11 counties. The `process_data.py` script converts negative numeric values to missing values and removes affected observations. We removed these records rather than impute values because so few counties were affected. Valid zero counts, such as counties reporting zero unemployed residents or zero doctorate holders, were retained.

County identifiers were preserved as strings during preprocessing to retain leading zeros. The script also checks for duplicates, verifies that Gini coefficients fall between 0 and 1, handles undefined ratios and infinite values, and checks that the six population-based percentage features fall between 0 and 100.

| Metric | Result |
|---|---:|
| Original observations | 3,144 |
| Removed observations | 11 |
| Final observations | 3,133 |
| Data retained | 99.65% |
| Missing values after processing | 0 |
| Duplicate county identifiers | 0 |
| Model input features | 15 |
| Metadata columns | 7 |
| Target variables | 1 |
| Total processed columns | 23 |

All 50 states and the District of Columbia remain represented. Removing incomplete records may nevertheless disproportionately exclude small counties with limited survey information.

### Feature Engineering

We engineered nine features to make socioeconomic conditions more comparable across counties of different sizes.

| Engineered feature | Calculation |
|---|---|
| Poverty rate | Population below poverty / population with determined poverty status x 100 |
| Unemployment rate | Unemployed population / civilian labor force x 100 |
| Labor participation rate | Labor force / population aged 16 and older x 100 |
| Bachelor's or higher rate | Adults with bachelor's or advanced degrees / population aged 25 and older x 100 |
| Graduate degree rate | Adults with graduate or professional degrees / population aged 25 and older x 100 |
| Homeownership rate | Owner-occupied units / occupied housing units x 100 |
| Home price-to-income | Median home value / median annual household income |
| Rent-to-income | Median monthly gross rent x 12 / median annual household income x 100 |
| Log population | Natural logarithm of population plus one |

The rent-to-income feature is a county-level affordability proxy, not a direct measurement of rent burden among renter households. Similarly, home price-to-income compares county medians rather than individual households' financial circumstances.

Six additional features were retained directly: median household income, per capita income, median age, median home value, median rent, and average household size. Together with the nine engineered variables, these form the 15 model inputs.

We selected these features to represent income and poverty, employment, education, housing affordability, and differences in population and household composition.

County name, FIPS, state code, county code, release year, raw population, and Gini margin of error were retained as metadata rather than model inputs. The final data dictionary is available in `data/data_dictionary.csv`.

### Exploratory Analysis

Converting counts into rates revealed stronger individual linear relationships with the Gini coefficient. For example, the correlation of the raw population below poverty with Gini was 0.1595, while the correlation of the engineered poverty rate was 0.5070. These values are calculated on the raw and cleaned datasets respectively, so the comparison also reflects the small change in sample composition.

![Feature correlation matrix](results/figures/correlation_heatmap.png)

*Figure 2. Pearson correlation matrix for the 15 model features and the Gini coefficient.*

Several features were highly correlated, including bachelor's or higher attainment and graduate degree attainment (0.9250), home value and home price-to-income (0.8875), and median household income and per capita income (0.8562). We retained all 15 features and included Ridge Regression to test whether regularization improved performance with correlated predictors.

## 5. Model Development

### Model Inputs and Outputs

We frame the prediction task as supervised regression, using 15 numerical socioeconomic features to estimate each county's Gini coefficient. Historical records and geographic identifiers are excluded from the inputs.

The model estimates inequality for the same general survey period as its inputs. It does not forecast future inequality or estimate the causal effect of changing a socioeconomic characteristic.

### Training Methodology

We used an 80/20 split with a random state of 42, giving us 2,506 training counties and 627 test counties. All four models were trained and evaluated using the same split.

Four regression algorithms were implemented using Scikit-learn:

- **Linear Regression:** Fits coefficients by minimizing the sum of squared residuals between actual and predicted Gini values. It provides a simple reference model for comparison with more complex approaches.
- **Ridge Regression:** Adds an L2 penalty to the regression objective to reduce the magnitude of coefficients. The implementation uses a StandardScaler within a Pipeline and an alpha value of 1.0. Scaling is fitted on the training set rather than the complete dataset.
- **Random Forest Regression:** Combines predictions from 400 decision trees. The implementation uses a minimum of two samples per leaf and no explicit maximum tree depth.
- **Gradient Boosting Regression:** Builds 200 regression trees sequentially to reduce squared prediction error. The implementation uses a learning rate of 0.05, maximum tree depth of 3, and a minimum of three samples per leaf.

The model configurations are fixed; no systematic hyperparameter search or cross-validation was performed.

### Evaluation Metrics

We used three evaluation metrics:

- Mean Absolute Error (MAE): The average absolute difference between predicted and actual Gini coefficients.
- Root Mean Squared Error (RMSE): The square root of the average squared prediction error. Larger errors receive greater weight than in MAE.
- R-squared (R2): Measures predictive performance relative to predicting the mean of the observed test targets. A value of 1 represents perfect predictions, while a value of 0 corresponds to the test-mean reference.

### Model Performance

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 0.013641 | 0.018809 | 0.701765 |
| Ridge Regression | 0.013645 | 0.018810 | 0.701711 |
| Gradient Boosting | 0.015100 | 0.020868 | 0.632862 |
| Random Forest | 0.015570 | 0.022085 | 0.588818 |

![Regression model performance comparison](results/ml/figures/model_comparison.png)

*Figure 3. Evaluation metrics for the four regression models on the test set.*

We selected Linear Regression for the application because it achieved the lowest test RMSE. Its R2 value indicates that it accounts for approximately 70.2% of the variation in Gini coefficients in the test set. The MAE of 0.013641 represents the average absolute error in Gini units, rather than a classification accuracy percentage.

Ridge Regression produced nearly identical results. Under the configurations tested, neither ensemble model improved upon the simpler linear approach. This suggests that a substantial portion of the relationships in this dataset can be represented by a linear combination of the selected features, although the results do not establish that linear methods are universally superior for this problem.

![Actual versus predicted Gini coefficients](results/ml/figures/actual_vs_predicted.png)

*Figure 4. Actual and predicted Gini values for the 627 test counties. The diagonal represents perfect predictions.*

The selected model was serialized using Joblib and saved as `results/ml/best_model.pkl`. The accompanying `model_metadata.json` records the feature names and order, model type, split configuration, and Scikit-learn version. The evaluation results, feature importance, and county-level test predictions are also saved as CSV files.

A limitation of the evaluation is that the best model was selected according to RMSE on the same test set used to report its performance. This introduces potential model selection bias. A future implementation should select configurations using cross-validation on the training set and reserve an independent test set for final evaluation.

## 6. Polarization Analysis and Discussion

### Representation of Polarization

We represent polarization through economic inequality. The Gini coefficient measures the unevenness of an income distribution on a scale from 0 to 1, where 0 represents perfect equality and higher values indicate greater inequality. The ACS Gini measure describes inequality in household income within each county.

We examine differences in these coefficients across counties and over time. The Gini coefficient does not specifically measure the formation of two opposing income groups, so it is best interpreted here as an indicator of economic disparity rather than a direct measure of bimodal polarization.

### Socioeconomic Relationships

![Feature correlations with income inequality](results/figures/gini_correlations.png)

*Figure 5. Individual Pearson correlations between socioeconomic features and Gini.*

| Feature | Pearson correlation with Gini |
|---|---:|
| Poverty rate | 0.5070 |
| Rent-to-income | 0.3761 |
| Homeownership rate | -0.3379 |
| Median household income | -0.3059 |
| Unemployment rate | 0.2996 |
| Labor participation rate | -0.2817 |

Poverty rate exhibits the strongest individual linear relationship with Gini among the selected predictors. Counties with higher poverty rates tend to have greater income inequality. Housing affordability also appears relevant: the rent-to-income proxy has a positive association with inequality, while homeownership has a negative association.

![Poverty rate versus Gini](results/figures/poverty_vs_gini.png)

*Figure 6. Relationship between county poverty rate and income inequality.*

These relationships are generally intuitive, although the results also show that no single feature completely explains inequality. Counties with similar poverty rates can have substantially different Gini coefficients.

### Model Feature Importance

Permutation feature importance was calculated for the selected Linear Regression model using the test set. Each feature was shuffled independently 15 times, and the average increase in RMSE was recorded. A larger increase indicates that the model depends more heavily on that feature for its predictions.

| Rank | Feature | Mean increase in RMSE |
|---:|---|---:|
| 1 | Per capita income | 0.067677 |
| 2 | Median household income | 0.036901 |
| 3 | Poverty rate | 0.007606 |
| 4 | Labor participation rate | 0.005501 |
| 5 | Average household size | 0.004882 |

![Permutation feature importance](results/ml/figures/feature_importance.png)

*Figure 7. Permutation importance for the selected Linear Regression model.*

We were particularly surprised to find that per capita income has a Pearson correlation of only 0.0152 with Gini, yet it is the most important predictor according to permutation importance. Median household income is the second most important predictor. The model may be using differences between these income measures, together with household composition and other features, to capture information about income distribution that is not apparent when examining a single variable.

Both income variables summarize economic conditions closely related to the target, and shuffling these highly correlated features independently can create unrealistic combinations. We therefore interpret the scores as predictive importance rather than causal importance.

### Historical Analysis

Our historical dataset contains 9,428 observations with no missing values or duplicate county-year records. We matched counties by FIPS code and name across all three releases, retaining 3,131 counties and 9,393 observations for direct comparisons. This reduces issues caused by changes in geographic identifiers, although it does not guarantee that every county boundary remained unchanged.

| ACS release | Matched counties | Mean Gini | Median Gini | Standard deviation |
|---|---:|---:|---:|---:|
| 2014 | 3,131 | 0.4402 | 0.4376 | 0.0345 |
| 2019 | 3,131 | 0.4454 | 0.4430 | 0.0367 |
| 2024 | 3,131 | 0.4479 | 0.4456 | 0.0364 |

![Historical Gini trend](results/figures/historical_gini_trend.png)

*Figure 8. Mean and median county Gini across the three matched ACS periods.*

The mean county Gini increased by approximately 0.0077 between the 2014 and 2024 releases. Of the matched counties, 1,973 (63.0%) experienced increases, 1,151 experienced decreases, and seven showed no change in their reported estimates. These findings suggest that rising estimated within-county inequality was relatively widespread, although trends were not uniform.

![Distribution of historical Gini changes](results/figures/historical_gini_changes.png)

*Figure 9. Distribution of estimated county-level changes between the 2014 and 2024 releases.*

The historical analysis also compares the absolute change in Gini with an approximate combined margin of error, calculated as the square root of the sum of the squared endpoint margins of error. A total of 765 counties (24.43%) had changes exceeding this threshold. This approximate screening measure assumes independent endpoint estimates and does not adjust for multiple comparisons.

The means reported here give equal weight to each county. They are not national or statewide household-income Gini coefficients.

### Dataset Bias and Statistical Uncertainty

The ACS provides survey estimates rather than exact measurements of every household. The reliability of those estimates varies between counties, particularly with population size.

| County population quartile | Average Gini margin of error |
|---|---:|
| Small | 0.0424 |
| Medium | 0.0311 |
| Large | 0.0230 |
| Very large | 0.0121 |

![County population versus Gini margin of error](results/figures/population_vs_gini_moe.png)

*Figure 10. Relationship between county population and uncertainty in the reported Gini estimate.*

The smallest population quartile has approximately 3.5 times the average margin of error of the largest quartile. Therefore, differences and extreme estimates for sparsely populated counties should be interpreted cautiously. The models treat counties equally and do not incorporate survey uncertainty into their loss functions.

Other limitations include the use of county-level aggregates, the exclusion of incomplete records, and possible differences in geographic boundaries across survey periods. The random train/test split may also place geographically or economically similar counties in both sets, meaning the results do not independently demonstrate performance on entirely new regions.

### Correlation, Causation, and Ethical Considerations

Our findings represent statistical associations, not evidence that changing a particular characteristic would cause inequality to increase or decrease. Unobserved factors such as local industry, public policy, and historical economic conditions may influence both the predictors and the target.

County-level results should not be used to make assumptions about individual residents. Applying relationships observed at an aggregate level to individuals would risk an ecological fallacy. Similarly, predictions should not be treated as precise measurements for allocating public resources or evaluating communities without considering uncertainty and additional context.

We designed the application as an educational and analytical tool, displaying predicted values alongside observed estimates rather than treating predictions as causal conclusions.

## 7. Showcase

### Application Implementation

We implemented the Income Inequality Explorer in Python using Streamlit and Plotly. The entry point, `app.py`, provides sidebar navigation between six pages. Shared data and model loading functions are defined in `utils.py`, using Streamlit caching to avoid repeatedly loading the same resources. Individual page implementations are stored in `views/`.

| Page | Functionality |
|---|---|
| Overview | Summary statistics, Gini distribution, highest estimated inequality counties, and income-versus-inequality scatter plot. |
| County Explorer | Select a state and county to view socioeconomic indicators and compare observed and predicted Gini coefficients. |
| Historical Trends | Explore available county-average trends and individual county histories across the three ACS releases. |
| Model Performance | Compare MAE, RMSE, and R2 and examine held-out county predictions. |
| Feature Importance | Explore permutation importance rankings and individual feature relationships. |
| Predict Inequality | Adjust socioeconomic inputs for a baseline county and generate a hypothetical prediction. |

### Model Inference

The application loads `results/ml/best_model.pkl` using Joblib and obtains the 15 required feature names from `model_metadata.json`. When a county is selected, its feature row is passed to the trained model's `predict()` method. This generates a live prediction without retraining the model. The observed Census Gini is displayed alongside the prediction. Predictions for counties included in the training set are in-sample estimates; the evaluation metrics reported in Section 5 refer to the test set.

The custom prediction page initializes inputs from a selected county and recalculates log population, home price-to-income ratio, and rent-to-income ratio using the original preprocessing formulas. It validates the relationship between education rates and warns about inputs outside observed feature ranges and predictions outside the Gini scale. These scenarios are hypothetical model estimates rather than forecasts or causal effects.

The historical dashboard averages all available counties within each release, whereas the historical analysis in Section 6 uses the matched set of 3,131 counties. The two summaries therefore need not be identical.

### Application Demonstration

To launch the application from the repository root after installing its dependencies:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in a web browser. We launched and tested the integrated application locally. The saved datasets and trained model allow the application to operate without a Census API key or additional model training.

Wood County, Ohio is one of our 627 test counties. Its saved evaluation results provide an example of county-level inference:

| Measure | Value |
|---|---:|
| Actual Gini | 0.4716 |
| Predicted Gini | 0.4681 |
| Absolute prediction error | 0.0035 |

These values come from `results/ml/county_predictions.csv` and can be compared with the County Explorer output by selecting Wood County, Ohio.


![Application Overview](assets/overview.png)

*Figure 11. Overview of the Income Inequality Explorer application.*

![County Explorer](assets/county_explorer.png)

*Figure 12. Socioeconomic indicators and predicted income inequality for Wood County, Ohio.*

![Historical Trends](assets/historical_trends.png)

*Figure 13. Historical income inequality in Wood County compared to state and nationwide county averages.*

![Custom Prediction](assets/predict_inequality.png)

*Figure 14. Custom income inequality prediction using user-provided socioeconomic characteristics.*


### Demonstration Video

A two-minute demonstration of our application and its functionality is available [here](https://drive.google.com/file/d/1nhbOqpGHOYncqfVb7G0YoRwCEPEYiliD/view?usp=sharing).



## 8. Discussion and Conclusions

Our project demonstrates how supervised machine learning and statistical analysis can be applied to economic disparity using nationwide Census data.

Linear Regression achieved the best performance among the four tested models, with an RMSE of 0.018809 and an R2 of 0.701765 on the test set. Per capita income, median household income, and poverty rate were the three most informative predictors according to permutation importance. The historical analysis also found that average estimated within-county inequality increased across the three ACS periods.

Our main challenges were selecting Census variables, handling unavailable estimates, interpreting correlated predictors, and comparing counties of different sizes across survey periods. We applied course concepts including preprocessing, feature engineering, scaling, supervised regression, regularization, ensemble learning, evaluation, and feature importance.

Future improvements could include cross-validation for model selection, hyperparameter tuning, comparison against a naive mean-prediction baseline, geographic holdout testing, sensitivity analysis for high-uncertainty counties, and investigation of additional socioeconomic variables. Evaluating models without contemporaneous income measures could also help distinguish their value as descriptive estimators from their ability to predict inequality using less directly related characteristics.

Overall, our results show that socioeconomic data can help estimate county-level inequality, while highlighting the limits of using predictive models to explain complex economic conditions.

## 9. AI Usage

We used AI tools during data processing and documentation for guidance on Census variables, troubleshooting, and interpretation of results. We tested generated code against the collected datasets and reviewed the resulting statistics and visualizations.


## References

- US Census Bureau, [American Community Survey](https://www.census.gov/programs-surveys/acs).
- US Census Bureau, ACS five-year API variable catalogs: [2014](https://api.census.gov/data/2014/acs/acs5/variables.html), [2019](https://api.census.gov/data/2019/acs/acs5/variables.html), and [2024](https://api.census.gov/data/2024/acs/acs5/variables.html).
