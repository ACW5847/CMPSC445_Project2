\# Streamlit Web Application



\## Overview



The Income Inequality Explorer is an interactive web application developed using Streamlit to explore economic polarization across U.S. counties. The application combines socioeconomic data, historical trends, interactive visualizations, and machine learning predictions.



\## Application Features



\- \*\*Overview:\*\* Displays county statistics, Gini coefficients, income distribution, and inequality visualizations.

\- \*\*County Explorer:\*\* Allows users to explore socioeconomic conditions and compare actual and predicted income inequality for individual counties.

\- \*\*Historical Trends:\*\* Displays changes in income inequality between 2014 and 2024.

\- \*\*Model Performance:\*\* Compares machine learning models using MAE, RMSE, and R² scores.

\- \*\*Feature Importance:\*\* Visualizes the importance of socioeconomic factors used by the trained model.

\- \*\*Predict Inequality:\*\* Allows users to modify socioeconomic inputs and generate real-time income inequality predictions.



\## Technologies Used



\- Python

\- Streamlit

\- Pandas

\- NumPy

\- Plotly

\- Scikit-learn

\- Joblib



\## Application File Structure



| File | Description |

|---|---|

| `app.py` | Main application and sidebar navigation |

| `utils.py` | Shared data and model loading functions |

| `views/\_\_init\_\_.py` | Python package initialization |

| `views/overview.py` | Main dashboard |

| `views/county\_explorer.py` | County-level analysis |

| `views/historical\_trends.py` | Historical inequality trends |

| `views/model\_performance.py` | Machine learning evaluation |

| `views/feature\_importance.py` | Feature importance analysis |

| `views/predict\_inequality.py` | Interactive prediction tool |

| `.streamlit/config.toml` | Application theme configuration |



\## Installation and Running Instructions



From the main project directory, install the required dependencies:



`pip install -r requirements.txt`



Launch the Streamlit application:



`streamlit run app.py`



Access the application in a web browser at:



http://localhost:8501



\## Machine Learning Integration



The application integrates the trained Linear Regression model using 15 socioeconomic features to predict county-level Gini coefficients. Users can select existing counties or modify socioeconomic conditions to generate hypothetical predictions.



\## Application Testing



All six application pages were tested locally, including navigation, interactive charts, county selection, model evaluation, feature selection, and custom predictions.



\## Deployment



The public application link will be added after deployment.

