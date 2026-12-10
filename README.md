
# Shopper Spectrum – Customer Segmentation and Product Recommendations

## About the Project

Shopper Spectrum is a machine learning project based on e-commerce retail data. The main aim of this project is to understand customer purchasing behavior and help businesses make better decisions.

In this project, I have worked on customer segmentation using RFM analysis and K-Means clustering. I have also built a product recommendation system that suggests similar products based on customers' purchasing patterns.

## What I Have Done

### Customer Segmentation
- Cleaned and prepared the retail transaction dataset.
- Performed exploratory data analysis to understand customer and product trends.
- Calculated Recency, Frequency and Monetary values for each customer.
- Used K-Means clustering to group customers based on their purchasing behavior.
- Evaluated the clusters using the Elbow Method and Silhouette Score.

### Product Recommendations
- Created a customer-product purchase matrix.
- Used cosine similarity to find products that are frequently purchased by similar customers.
- Built a function that recommends the top 5 similar products for a selected product.

### Streamlit Application
I also created a simple web application where users can:
- Enter customer details to predict their customer segment.
- Enter a product name to get five similar product recommendations.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Joblib

## Project Files

- `Shopper_Spectrum.ipynb` – Notebook containing the complete analysis and model development.
- `app.py` – Streamlit application.
- `online_retail.csv` – Original dataset.
- `cleaned_online_retail.csv` – Cleaned dataset.
- `customer_segmentation_results.csv` – Customer segmentation results.
- `customer_cluster_profiles.csv` – Summary of customer clusters.
- `models/` – Saved models and recommendation data.
- `requirements.txt` – Required Python libraries.

## How to Run the Project

First, install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Then start the application:

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Conclusion

Through this project, I got practical experience in data cleaning, exploratory data analysis, RFM analysis, customer clustering and recommendation systems. It helped me understand how machine learning can be used to study customer behavior and improve the shopping experience.

## Author

Rahul Poona
