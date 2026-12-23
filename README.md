# E-commerce Recommendation System

## 1. Project Overview

This project develops an e-commerce recommendation system using the RetailRocket dataset. It combines user behavior analysis, product feature engineering, and recommendation algorithms to generate personalized product suggestions.

The system implements and compares popularity-based recommendation, item-based collaborative filtering, content-based recommendation, and hybrid recommendation.

The project focuses on recommendation performance, sparse matrix computation, reproducible experiments, and practical system development.

**Project Status:** In Progress

## 2. Dataset

This project uses the RetailRocket e-commerce dataset, which contains three main types of information:

- **Events:** User interactions with products, including views, add-to-cart actions, and transactions.
- **Category Tree:** Hierarchical relationships between product categories.
- **Item Properties:** Product attributes and their values recorded over time.

### Dataset Summary

| Metric | Value |
|---|---:|
| Original event records | 2,756,101 |
| Cleaned event records | 2,755,641 |
| Duplicate records removed | 460 |
| Total unique users | 1,407,580 |
| Training users | 1,123,766 |
| Training items | 212,915 |
| Category IDs used for encoding | 1,181 |

The original dataset is stored locally and is not included in this repository.

## 3. Project Structure

```text
EcommerceRecommendation/
│
├── data/
│   ├── raw/                  # Original datasets
│   └── processed/            # Processed data and feature matrices
│
├── src/                      # Data exploration and cleaning
├── feature_engineering/      # Feature engineering and data splitting
├── notebooks/               # Exploratory experiments
├── models/                  # Recommendation algorithms and evaluation
├── frontend/                # Frontend application
├── results/                 # Visualizations and evaluation results
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 4. Project Implementation

### 4.1 Data Exploration and Cleaning

- Inspected dataset structure, missing values, and duplicate records.
- Analyzed user interaction types and their distributions.
- Explored hourly, daily, and weekly user activity patterns.
- Examined product properties and category relationships.
- Cleaned event records and generated exploratory visualizations.

### 4.2 Product Feature Engineering

- Analyzed product property cardinality.
- Integrated product categories with the category tree.
- Applied a time-based cutoff to product property records.
- Constructed product feature vectors using One-Hot Encoding.
- Used CSR sparse matrices to reduce memory consumption.
- Maintained consistent item ID mappings across feature matrices.

The initial product category matrix contains 413,168 rows and 1,181 columns, requiring approximately 4.72 MiB in sparse format.

### 4.3 User Behavior Feature Engineering

- Assigned different weights to user interaction types.
- Aggregated user-item interaction records.
- Constructed user and item ID mappings.
- Built sparse user-item interaction matrices.

Interaction weights:

| Interaction Type | Weight |
|---|---:|
| View | 1 |
| Add to Cart | 3 |
| Transaction | 5 |

The training interaction matrix has the following characteristics:

| Metric | Value |
|---|---:|
| Matrix dimensions | 1,123,766 × 212,915 |
| Non-zero interactions | 1,713,172 |
| Matrix sparsity | 99.999284% |

### 4.4 Time-Based Data Splitting

The event dataset was split chronologically to prevent future user interactions from being included in model training.

| Dataset | Event Records | Ratio |
|---|---:|---:|
| Training | 2,204,513 | 80% |
| Validation | 275,564 | 10% |
| Testing | 275,564 | 10% |

The validation dataset is used for hyperparameter selection, while the test dataset is reserved for final model evaluation.

### 4.5 Recommendation Algorithms

#### Popularity-Based Recommendation

Ranks products using weighted user interaction frequencies and serves as the baseline model.

#### Item-Based Collaborative Filtering (ItemCF)

- Computes item similarities using cosine similarity.
- Uses sparse matrix multiplication and batch processing.
- Retains up to 50 similar items for each product.
- Generates personalized recommendations based on user interaction history.

The resulting item similarity matrix contains 2,808,450 stored similarity values.

#### Content-Based Recommendation

- Constructs user preference vectors from historical interactions.
- Uses product category features to identify relevant products.
- Computes similarities between user profiles and product feature vectors.

#### Hybrid Recommendation

- Combines collaborative filtering and content-based recommendation.
- Normalizes model scores before weighted fusion.
- Selects the combination weight using validation data.
- Implements a popularity-based fallback for new users and insufficient recommendation candidates.

## 5. Model Evaluation

The recommendation models are evaluated using the following ranking metrics:

- Precision@10
- Recall@10
- NDCG@10
- Hit Rate@10

### Experimental Results

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.000500 | 0.004026 | 0.001657 | 0.005 |
| ItemCF | 0.002200 | 0.016667 | 0.010834 | 0.020 |
| Content-Based | 0.003100 | 0.020840 | 0.013558 | 0.027 |
| **Hybrid** | **0.004000** | **0.029322** | **0.018031** | **0.036** |

The hybrid model achieved the best performance among the four recommendation methods on a fixed sample of 1,000 eligible test users.

Compared with the content-based model, the hybrid model achieved:

- 40.7% improvement in Recall@10.
- 33.0% improvement in NDCG@10.
- 33.3% improvement in Hit Rate@10.

Based on validation performance, the selected combination weight was 0.5 for collaborative filtering and 0.5 for content-based recommendation.

### Limitations

- User-item interactions are highly sparse.
- Available product features are limited.
- Evaluation focuses on existing users and products observed during training.
- Absolute recommendation accuracy remains relatively low.
- Experimental results are based on a sampled offline evaluation.

## 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Feature Engineering | One-Hot Encoding, ID Mapping |
| Sparse Matrix Processing | SciPy, CSR Matrix |
| Machine Learning | Scikit-learn, Cosine Similarity |
| Recommendation Algorithms | Popularity, ItemCF, Content-Based, Hybrid |
| Model Evaluation | Precision, Recall, NDCG, Hit Rate |
| Version Control | Git, GitHub |

## 7. How to Run

### Step 1: Clone the repository

```bash
git clone https://github.com/BeierChen1221/EcommerceRecommendation.git
cd EcommerceRecommendation
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Prepare the dataset

Download the RetailRocket dataset and place the following files inside `data/raw/`:

```text
events.csv
category_tree.csv
item_properties_part1.csv
item_properties_part2.csv
```

### Step 4: Data preprocessing

Run the numbered scripts in `src/` in ascending order from 01 to 09.

### Step 5: Feature engineering

Run the numbered scripts in `feature_engineering/` in ascending order from 10 to 14.

These scripts generate product features, user interaction matrices, and chronological dataset splits.

### Step 6: Recommendation models and evaluation

Run the following scripts in order:

```bash
python models/15_popularity_recommendation.py
python models/16_item_cf.py
python models/17_content_based.py
python models/18_hybrid_recommendation.py
python models/19_evaluation.py
```

Generated evaluation results are saved in the `results/` directory.

Large datasets and intermediate model artifacts are generated locally and excluded from version control where appropriate.

## 8. Future Work

- Neural Collaborative Filtering using PyTorch.
- GPU-accelerated model training.
- Deep learning model evaluation and comparison.
- Recommendation performance optimization.
- PostgreSQL database integration.
- Recommendation API development.
- Interactive frontend and data visualization.
- Project refactoring and documentation improvements.

## System Implementation and Algorithm Evaluation

- Implemented Neural Collaborative Filtering using
  PyTorch and CUDA acceleration.
- Designed a PostgreSQL relational database containing
  over 2.75 million user interaction records.
- Implemented database indexing and SQL query optimization.
- Developed a FastAPI backend and an interactive
  visualization dashboard.
- Compared five recommendation algorithms using
  Precision@10, Recall@10, NDCG@10, and Hit Rate@10.
- Conducted candidate recall diagnostics and
  user activity-based performance analysis.

## Ongoing Research and Optimization

- Multi-source candidate retrieval optimization.
- Context-aware user behavior modeling.
- Feature engineering and learning-based ranking.
- Model comparison and ablation experiments.