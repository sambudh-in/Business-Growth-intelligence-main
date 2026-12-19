# Customer Churn Intelligence System

An end-to-end customer churn analytics and prediction prototype built using Python, Machine Learning, Power BI, and Streamlit.

## 1. Project Overview

This project analyses customer behaviour, identifies factors associated with customer churn, predicts customers at risk of leaving, and presents actionable business insights through an interactive dashboard.

The objective is to demonstrate how data analytics and machine learning can support customer retention and business decision-making.

## 2. Business Problem

Customer churn directly affects recurring revenue and business growth. Businesses need to understand why customers leave and identify customers who may be at risk of leaving.

This project addresses the problem through:
- Historical customer churn analysis.
- Identification of important churn indicators.
- Predictive modelling.
- Customer risk segmentation.
- Business-focused retention recommendations.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Power BI
- Excel

## 4. Dataset

The project uses the IBM Telco Customer Churn public benchmark dataset.

- Total customer records: 7,043
- Churned customers: 1,869
- Retained customers: 5,174
- Historical churn rate: 26.54%

The dataset represents a fictional telecommunications company.

## 5. Machine Learning Models

Two classification models were developed and evaluated:

- Logistic Regression
- Random Forest

The dataset was divided into training, validation, and test sets. Decision thresholds were selected using validation data, while final model performance was evaluated on an untouched test set.

### Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 76.58% | 75.23% |
| Precision | 54.51% | 52.37% |
| Recall | 71.12% | 73.80% |
| F1 Score | 61.72% | 61.27% |
| ROC-AUC | 84.28% | 83.16% |

Logistic Regression was selected as the candidate model based on validation F1 score.

## 6. Key Business Insights

- Month-to-month contracts have substantially higher churn than longer-term contracts.
- Customers with shorter tenure are more likely to churn.
- Electronic check users show a comparatively high churn rate.
- Tenure was the strongest predictive feature in the model's permutation importance analysis.
- Contract type and internet service were also important predictive factors.

These findings indicate associations, not necessarily causal relationships.

## 7. Customer Risk Segmentation

Customers were grouped into three operational screening categories:

- High Risk
- Medium Risk
- Low Risk

The model generates churn probabilities that can help prioritise customer retention efforts.

## 8. Project Structure

```text
customer-churn-intelligence/
│
├── data/
├── src/
├── powerbi/
├── reports/
├── notebooks/
├── docs/
│
├── app.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 9. Running the Application

Clone the repository:

```bash
git clone https://github.com/princesw3409-web/Business-Growth-intelligence.git
```

Navigate into the project:

```bash
cd Business-Growth-intelligence
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 10. Project Limitations

- The dataset is a public benchmark dataset and does not represent live customer information.
- Model predictions are intended for demonstration and decision-support purposes.
- Risk categories are operational screening bands, not guaranteed customer outcomes.
- The prototype is not connected to a live telecom customer management system.

## 11. Future Improvements

- Improve model performance through further experimentation.
- Add model monitoring and prediction tracking.
- Develop more detailed retention strategies.
- Explore deployment and integration with business systems.

## 12. Author

**Prince Yadav**

BBA – Finance and International Business

Christ University

GitHub: https://github.com/princesw3409-web

---

*This project was developed as a business analytics and machine learning portfolio prototype.*
