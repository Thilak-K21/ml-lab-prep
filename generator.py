import json
import os

def create_notebook(filename, title, problem_type, imports, toy_dataset_code, apply_algorithm_code, metrics_code, viz_code):
    
    train_test_split_code = [
        "X_train, X_test, y_train, y_test = train_test_split(\n",
        "    X,\n",
        "    y,\n",
        "    test_size=0.2,\n",
        "    random_state=42,\n",
        "    stratify=y if problem_type == 'Classification' else None,\n",
        ")\n",
        "\n",
        "print(\"X_train shape:\", X_train.shape)\n",
        "print(\"X_test shape:\", X_test.shape)\n"
    ]
    
    # Preprocessing code slightly adjusted for problem_type variable
    stratify_line = "    stratify=y,\n" if problem_type == "Classification" else ""
    train_test_split_code = [
        "X_train, X_test, y_train, y_test = train_test_split(\n",
        "    X,\n",
        "    y,\n",
        "    test_size=0.2,\n",
        "    random_state=42,\n",
        f"{stratify_line}",
        ")\n",
        "\n",
        "print(\"X_train shape:\", X_train.shape)\n",
        "print(\"X_test shape:\", X_test.shape)\n"
    ]
    
    if problem_type == "Clustering":
        train_test_split_code = [
            "X_train, X_test = train_test_split(\n",
            "    X,\n",
            "    test_size=0.2,\n",
            "    random_state=42\n",
            ")\n",
            "\n",
            "print(\"X_train shape:\", X_train.shape)\n",
            "print(\"X_test shape:\", X_test.shape)\n"
        ]
        
    predictions_code = [
        "y_pred = model.predict(X_test)\n",
        "display(pd.DataFrame({\"Actual\": y_test.values[:10], \"Predicted\": y_pred[:10]}))\n"
    ] if problem_type != "Clustering" else [
        "y_pred = model.predict(X_test)\n",
        "display(pd.DataFrame({\"Predicted Cluster\": y_pred[:10]}))\n"
    ]

    cells = [
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": [f"# {title}\n", "\n", "## Aim\n", f"Implement {title} for {problem_type.lower()}."]},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Problem Type\n", f"{problem_type}"]},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Import Libraries"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": imports},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Dataset Input Options"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": toy_dataset_code},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": [
            "# Cell B: Load local CSV dataset\n",
            "# Change USE_CSV to True only when you have an exam CSV file.\n",
            "USE_CSV = False\n",
            "CSV_PATH = \"your_dataset.csv\"\n",
            "TARGET_COLUMN = \"target\"\n",
            "\n",
            "if USE_CSV:\n",
            "    df = pd.read_csv(CSV_PATH)\n",
            "    DATA_SOURCE = \"csv\"\n",
            "    print(\"Using CSV dataset. Shape:\", df.shape)\n",
            "else:\n",
            "    print(\"CSV mode is OFF. Continuing with toy dataset.\")\n"
        ]},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Dataset Overview / One-cell EDA"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": [
            "print(\"Shape:\", df.shape)\n",
            "print(\"\\nHead:\")\n",
            "display(df.head())\n",
            "print(\"\\nInfo:\")\n",
            "df.info()\n",
            "print(\"\\nDescribe:\")\n",
            "display(df.describe(include=\"all\"))\n",
            "print(\"\\nMissing values:\")\n",
            "print(df.isnull().sum())\n"
        ]},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Preprocessing (Generic and Reusable)"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": [
            "X = df.drop(columns=[TARGET_COLUMN]) if TARGET_COLUMN in df.columns else df.copy()\n",
            "y = df[TARGET_COLUMN] if TARGET_COLUMN in df.columns else None\n",
            "\n",
            "numeric_cols = X.select_dtypes(include=[\"number\"]).columns\n",
            "categorical_cols = X.select_dtypes(exclude=[\"number\"]).columns\n",
            "\n",
            "numeric_pipeline = Pipeline(\n",
            "    steps=[\n",
            "        (\"imputer\", SimpleImputer(strategy=\"median\")),\n",
            "        (\"scaler\", StandardScaler()),\n",
            "    ]\n",
            ")\n",
            "\n",
            "categorical_pipeline = Pipeline(\n",
            "    steps=[\n",
            "        (\"imputer\", SimpleImputer(strategy=\"most_frequent\")),\n",
            "        (\"encoder\", OneHotEncoder(handle_unknown=\"ignore\")),\n",
            "    ]\n",
            ")\n",
            "\n",
            "preprocessor = ColumnTransformer(\n",
            "    transformers=[\n",
            "        (\"num\", numeric_pipeline, numeric_cols),\n",
            "        (\"cat\", categorical_pipeline, categorical_cols),\n",
            "    ]\n",
            ")\n",
            "\n",
            "print(\"Feature shape before preprocessing:\", X.shape)\n"
        ]},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Train-Test Split"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": train_test_split_code},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Apply Algorithm"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": apply_algorithm_code},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Predictions / Results"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": predictions_code},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Performance Metrics"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": metrics_code},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Visualization"]},
        {"cell_type": "code", "metadata": {"language": "python"}, "execution_count": None, "outputs": [], "source": viz_code},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Interpretation\n", f"Model evaluated for {problem_type.lower()}."]},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Suggestions\n", "Tune hyperparameters, use cross-validation, and test with larger datasets for stronger generalization."]},
        {"cell_type": "markdown", "metadata": {"language": "markdown"}, "source": ["## Conclusion\n", "This notebook provides a reusable workflow for toy and CSV datasets in exam settings."]}
    ]
    
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    
    with open(filename, 'w') as f:
        json.dump(nb, f, indent=1)

base_classification_imports = [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from sklearn.datasets import load_breast_cancer\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
    "from sklearn.impute import SimpleImputer\n",
    "from sklearn.metrics import (\n",
    "    accuracy_score,\n",
    "    precision_score,\n",
    "    recall_score,\n",
    "    f1_score,\n",
    "    confusion_matrix,\n",
    "    classification_report,\n",
    ")\n",
    "\n",
    "sns.set_style(\"whitegrid\")\n"
]

base_regression_imports = [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from sklearn.datasets import load_diabetes\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
    "from sklearn.impute import SimpleImputer\n",
    "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n",
    "\n",
    "sns.set_style(\"whitegrid\")\n"
]

classification_dataset = [
    "# Cell A: Load toy dataset\n",
    "# Keep this as default for quick exam execution.\n",
    "raw = load_breast_cancer()\n",
    "\n",
    "if hasattr(raw, \"frame\") and raw.frame is not None:\n",
    "    df = raw.frame.copy()\n",
    "    if \"target\" not in df.columns:\n",
    "        df[\"target\"] = raw.target\n",
    "else:\n",
    "    df = pd.DataFrame(raw.data, columns=raw.feature_names)\n",
    "    df[\"target\"] = raw.target\n",
    "\n",
    "TARGET_COLUMN = \"target\"\n",
    "DATA_SOURCE = \"toy\"\n",
    "print(\"Using toy dataset. Shape:\", df.shape)\n"
]

regression_dataset = [
    "# Cell A: Load toy dataset\n",
    "# Keep this as default for quick exam execution.\n",
    "raw = load_diabetes()\n",
    "\n",
    "df = pd.DataFrame(raw.data, columns=raw.feature_names)\n",
    "df[\"target\"] = raw.target\n",
    "\n",
    "TARGET_COLUMN = \"target\"\n",
    "DATA_SOURCE = \"toy\"\n",
    "print(\"Using toy dataset. Shape:\", df.shape)\n"
]

classification_metrics = [
    "acc = accuracy_score(y_test, y_pred)\n",
    "prec = precision_score(y_test, y_pred, average=\"weighted\", zero_division=0)\n",
    "rec = recall_score(y_test, y_pred, average=\"weighted\", zero_division=0)\n",
    "f1 = f1_score(y_test, y_pred, average=\"weighted\", zero_division=0)\n",
    "cm = confusion_matrix(y_test, y_pred)\n",
    "\n",
    "print(f\"Accuracy: {acc:.4f}\")\n",
    "print(f\"Precision: {prec:.4f}\")\n",
    "print(f\"Recall: {rec:.4f}\")\n",
    "print(f\"F1 Score: {f1:.4f}\")\n",
    "print(\"\\nClassification Report:\")\n",
    "print(classification_report(y_test, y_pred, zero_division=0))\n"
]

classification_viz = [
    "plt.figure(figsize=(6, 4))\n",
    "sns.heatmap(cm, annot=True, fmt=\"d\", cmap=\"Blues\")\n",
    "plt.title(\"Confusion Matrix\")\n",
    "plt.xlabel(\"Predicted\")\n",
    "plt.ylabel(\"Actual\")\n",
    "plt.tight_layout()\n",
    "plt.show()\n"
]

regression_metrics = [
    "mae = mean_absolute_error(y_test, y_pred)\n",
    "mse = mean_squared_error(y_test, y_pred)\n",
    "rmse = np.sqrt(mse)\n",
    "r2 = r2_score(y_test, y_pred)\n",
    "\n",
    "print(f\"MAE: {mae:.4f}\")\n",
    "print(f\"MSE: {mse:.4f}\")\n",
    "print(f\"RMSE: {rmse:.4f}\")\n",
    "print(f\"R2 Score: {r2:.4f}\")\n"
]

regression_viz = [
    "plt.figure(figsize=(6, 4))\n",
    "plt.scatter(y_test, y_pred, alpha=0.7)\n",
    "line_min = min(y_test.min(), y_pred.min())\n",
    "line_max = max(y_test.max(), y_pred.max())\n",
    "plt.plot([line_min, line_max], [line_min, line_max], \"r--\")\n",
    "plt.title(\"Actual vs Predicted\")\n",
    "plt.xlabel(\"Actual\")\n",
    "plt.ylabel(\"Predicted\")\n",
    "plt.tight_layout()\n",
    "plt.show()\n"
]

# 1. KNN Classification
create_notebook(
    "KNN_Classification.ipynb", "K-Nearest Neighbors Classification", "Classification",
    ["from sklearn.neighbors import KNeighborsClassifier\n"] + base_classification_imports,
    classification_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        (\"classifier\", KNeighborsClassifier(n_neighbors=5)),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train, y_train)\n",
        "print(\"KNN Classification model trained.\")\n"
    ],
    classification_metrics, classification_viz
)

# 2. KNN Regression
create_notebook(
    "KNN_Regression.ipynb", "K-Nearest Neighbors Regression", "Regression",
    ["from sklearn.neighbors import KNeighborsRegressor\n"] + base_regression_imports,
    regression_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        (\"regressor\", KNeighborsRegressor(n_neighbors=5)),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train, y_train)\n",
        "print(\"KNN Regression model trained.\")\n"
    ],
    regression_metrics, regression_viz
)

# 3. Random Forest Classification
create_notebook(
    "Random_Forest_Classification.ipynb", "Random Forest Classification", "Classification",
    ["from sklearn.ensemble import RandomForestClassifier\n"] + base_classification_imports,
    classification_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        (\"classifier\", RandomForestClassifier(n_estimators=100, random_state=42)),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train, y_train)\n",
        "print(\"Random Forest Classification model trained.\")\n"
    ],
    classification_metrics, classification_viz
)

# 4. Random Forest Regression
create_notebook(
    "Random_Forest_Regression.ipynb", "Random Forest Regression", "Regression",
    ["from sklearn.ensemble import RandomForestRegressor\n"] + base_regression_imports,
    regression_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        (\"regressor\", RandomForestRegressor(n_estimators=100, random_state=42)),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train, y_train)\n",
        "print(\"Random Forest Regression model trained.\")\n"
    ],
    regression_metrics, regression_viz
)

# 5. AdaBoost Classification
create_notebook(
    "AdaBoost_Classification.ipynb", "AdaBoost Classification", "Classification",
    ["from sklearn.ensemble import AdaBoostClassifier\n"] + base_classification_imports,
    classification_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        (\"classifier\", AdaBoostClassifier(n_estimators=50, random_state=42)),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train, y_train)\n",
        "print(\"AdaBoost Classification model trained.\")\n"
    ],
    classification_metrics, classification_viz
)

# 6. AdaBoost Regression
create_notebook(
    "AdaBoost_Regression.ipynb", "AdaBoost Regression", "Regression",
    ["from sklearn.ensemble import AdaBoostRegressor\n"] + base_regression_imports,
    regression_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        (\"regressor\", AdaBoostRegressor(n_estimators=50, random_state=42)),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train, y_train)\n",
        "print(\"AdaBoost Regression model trained.\")\n"
    ],
    regression_metrics, regression_viz
)

# 7. K-Means
kmeans_imports = [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from sklearn.datasets import load_iris\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
    "from sklearn.impute import SimpleImputer\n",
    "from sklearn.cluster import KMeans\n",
    "from sklearn.metrics import silhouette_score\n",
    "\n",
    "sns.set_style(\"whitegrid\")\n"
]

kmeans_dataset = [
    "# Cell A: Load toy dataset\n",
    "# Keep this as default for quick exam execution.\n",
    "raw = load_iris()\n",
    "\n",
    "df = pd.DataFrame(raw.data, columns=raw.feature_names)\n",
    "# For clustering, we usually don't have a target, but we keep it here for comparison if needed\n",
    "df[\"target\"] = raw.target\n",
    "TARGET_COLUMN = \"target\"\n",
    "DATA_SOURCE = \"toy\"\n",
    "print(\"Using toy dataset. Shape:\", df.shape)\n"
]

create_notebook(
    "K_Means.ipynb", "K-Means Clustering", "Clustering",
    kmeans_imports,
    kmeans_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        (\"clusterer\", KMeans(n_clusters=3, random_state=42, n_init='auto')),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train)\n",
        "print(\"K-Means model trained.\")\n"
    ],
    [
        "y_pred_train = model.predict(X_train)\n",
        "X_train_processed = model.named_steps[\"preprocessor\"].transform(X_train)\n",
        "score = silhouette_score(X_train_processed, y_pred_train)\n",
        "print(f\"Silhouette Score on Training Data: {score:.4f}\")\n"
    ],
    [
        "X_test_processed = model.named_steps[\"preprocessor\"].transform(X_test)\n",
        "plt.figure(figsize=(6, 4))\n",
        "if X_test_processed.shape[1] >= 2:\n",
        "    plt.scatter(X_test_processed[:, 0], X_test_processed[:, 1], c=y_pred, cmap='viridis', alpha=0.7)\n",
        "    plt.title(\"K-Means Clusters (First 2 Features)\")\n",
        "    plt.xlabel(\"Feature 1\")\n",
        "    plt.ylabel(\"Feature 2\")\n",
        "else:\n",
        "    plt.plot(y_pred, 'o')\n",
        "    plt.title(\"K-Means Cluster Assignments\")\n",
        "plt.tight_layout()\n",
        "plt.show()\n"
    ]
)

# 8. SVM Classification
create_notebook(
    "SVM.ipynb", "Support Vector Machine Classification", "Classification",
    ["from sklearn.svm import SVC\n"] + base_classification_imports,
    classification_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        (\"classifier\", SVC(kernel='rbf', random_state=42)),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train, y_train)\n",
        "print(\"SVM Classification model trained.\")\n"
    ],
    classification_metrics, classification_viz
)

# 9. Decision Trees ID3
create_notebook(
    "Decision_Trees_ID3.ipynb", "Decision Tree (ID3/CART) Classification", "Classification",
    ["from sklearn.tree import DecisionTreeClassifier\n"] + base_classification_imports,
    classification_dataset,
    [
        "model = Pipeline(\n",
        "    steps=[\n",
        "        (\"preprocessor\", preprocessor),\n",
        "        # Note: scikit-learn uses an optimized version of the CART algorithm,\n",
        "        # but using criterion='entropy' makes it behave similarly to ID3 for information gain.\n",
        "        (\"classifier\", DecisionTreeClassifier(criterion='entropy', random_state=42)),\n",
        "    ]\n",
        ")\n",
        "\n",
        "model.fit(X_train, y_train)\n",
        "print(\"Decision Tree model trained.\")\n"
    ],
    classification_metrics, classification_viz
)

print("Successfully created all notebooks!")
