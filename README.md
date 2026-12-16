# E-commerce Recommendation System

## 1. Project Overview

This project aims to build an e-commerce recommendation system using the RetailRocket dataset.

The goal is to analyze user behavior and product characteristics, then develop recommendation algorithms that can provide personalized product suggestions.

The project will explore both user behavior-based recommendation methods and item content-based methods, with the final goal of combining them into a hybrid recommendation system.

**Project Status:** In Progress

## 2. Dataset

This project uses the RetailRocket e-commerce dataset, which contains three main types of information:

- **Events:** User interactions with products, including views, add-to-cart actions, and transactions.
- **Category Tree:** Hierarchical relationships between product categories.
- **Item Properties:** Product attributes and their values recorded over time.

The raw dataset is stored locally and is not included in this repository.

## 3. Project Structure

```text
EcommerceRecommendation/
│
├── data/
│   ├── raw/                  # Original datasets (not uploaded)
│   └── processed/            # Processed data and features
│
├── src/                      # Data inspection and EDA
│
├── feature_engineering/      # Item feature engineering
│
├── notebooks/                # Exploratory notebooks
│
├── models/                   # Recommendation models
│
├── frontend/                 # Frontend application
│
├── results/                  # EDA visualizations
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 4. Current Progress

### Day 1: Data Exploration and Cleaning

- Inspected the structure and quality of the raw datasets.
- Analyzed user behavior types and their distributions.
- Explored hourly and daily interaction patterns.
- Identified duplicate records and cleaned the event dataset.
- Generated visualizations to understand user activity.

**Results:**
- Original event records: 2,756,101
- Cleaned event records: 2,755,641
- Duplicate records removed: 460

### Day 2: Product Data Processing and Feature Engineering

- Explored product properties and their cardinality.
- Inspected the category tree and its hierarchical structure.
- Analyzed product-category relationships.
- Applied a time-based cutoff to product property records.
- Integrated product categories with the category tree.
- Built product feature representations using One-Hot Encoding.
- Used CSR sparse matrices to reduce memory consumption.

**Results:**
- Unique products: 413,168
- Unique product property types: 1,101
- Category IDs used for encoding: 1,181
- Category feature matrix: 413,168 × 1,181
- Sparse matrix memory usage: approximately 4.72 MB

## 5. Technical Skills

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Feature Engineering:** One-Hot Encoding
- **Sparse Matrix Processing:** SciPy
- **Machine Learning Tools:** Scikit-learn

## 6. How to Run

### Step 1: Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd EcommerceRecommendation
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Prepare the dataset

Download the RetailRocket dataset and place the original CSV files inside:

```text
data/raw/
```

The required files are:

- events.csv
- category_tree.csv
- item_properties_part1.csv
- item_properties_part2.csv

### Step 4: Run the scripts

Run the data inspection, cleaning, and feature engineering scripts in their corresponding order.

## 7. Future Work

The following components are planned:

- User behavior feature engineering.
- User-item interaction matrix construction.
- Collaborative Filtering.
- Content-Based Recommendation.
- Neural Collaborative Filtering.
- Hybrid Recommendation.
- Model evaluation and comparison.
- Recommendation API development.
- Frontend integration and visualization.

