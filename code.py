import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_curve,
    precision_recall_curve,
    average_precision_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


c=pd.read_csv("data_breast-cancer-wiscons.csv")
print(c.head(15))

print("dimensiond ",c.shape)
print("\n Data infos :")
print(c.info())


print("Total missing values:", c.isnull().sum())
print("\n doublons ",c.duplicated().sum())

x= c.drop(columns=["id", "diagnosis", "Unnamed: 32"])
y = c["diagnosis"].map({"B": 0, "M": 1})
print("x dimension :",x.shape)
print(" y dimension :",y.shape)
print(y.head())

print("Number of numerical features:", x.select_dtypes(include=np.number).shape[1])
print("Number of categorical features:", x.select_dtypes(exclude=np.number).shape[1])
print("\nData types:")
print(x.dtypes.value_counts())

print("statistical summary : ")
x.describe().T

print(y.value_counts())
print(round(y.value_counts(normalize=True)*100 ,3))


distribution = y.value_counts()
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.barplot(
    x=distribution.index,
    y=distribution.values,
    hue=distribution.index,
    palette=[ "#4DB2D6","#E75480"],
    legend=False)
plt.title("Distribution", fontweight="black", fontsize=16)
plt.xlabel("diagnostic")
plt.ylabel("observations nombre")
for i, v in enumerate(distribution.values):plt.text(i, v + 15, str(v), ha="center", fontweight="bold")
plt.subplot(1, 2, 2)
plt.pie(
    distribution.values,
    labels=distribution.index,
    autopct="%.2f%%",
    colors=["#4DB2D6","#E75480"],
    explode=[0, 0.1],
    startangle=90)

plt.title("Distribution (%)", fontweight="black", fontsize=16)
plt.tight_layout()
plt.show()



x_train, x_valtest, y_train, y_valtest = train_test_split(x, y,test_size=0.40, stratify=y, random_state=42)

x_test, x_val, y_test, y_val = train_test_split( x_valtest,y_valtest,test_size=0.5,stratify=y_valtest,random_state=42)
    
print("train :", x_train.shape)
print("validation :", x_val.shape)
print("Test :", x_test.shape)
print("\n Proportion in train :")
print(y_train.value_counts())
print("\n Proportion in validation :")
print(y_val.value_counts())
print("\n Proportion in test :")
print(y_test.value_counts())
print("\n Proportion in train % :")
print(y_train.value_counts(normalize=True)*100 , "%")
print("\n Proportion in validation % :")
print(y_val.value_counts(normalize=True)*100), "%"
print("\n Proportion in test % :")
print(y_test.value_counts(normalize=True)*100)


corr = x_train.corr()
plt.figure(figsize=(14, 10))
sns.heatmap(
    corr,
    center=0,
    cmap="RdPu",
    annot=True,
    fmt=".2f",
    linewidths=0.5)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()


df = x_train.copy()
df["Diagnosis"] = y_train
features = x_train.columns
fig, axes = plt.subplots(10, 3, figsize=(18, 35))
axes = axes.flatten()
for i, feature in enumerate(features):
    sns.histplot(
        data=df,
        x=feature,
        hue="Diagnosis",
        bins=20,
        kde=True,
        alpha=0.35,
        palette={ 1: "#E75480", 0: "#4DB2D6" }, ax=axes[i] )

    axes[i].set_title(f"Distribution of {feature}")
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel("Count")
plt.suptitle( "Feature Distributions: Malignant vs Benign",  fontsize=20, fontweight="bold")
plt.tight_layout()
plt.show()


from sklearn.feature_selection import mutual_info_classif

mi = mutual_info_classif( x_train,y_train, random_state=42)
mi_scores = pd.Series( mi, index=x_train.columns).sort_values(ascending=False)

plt.figure(figsize=(12, 10))
sns.barplot(
    x=mi_scores.values,
    y=mi_scores.index,
    hue=mi_scores.index,
    palette="RdPu",
    legend=False)
plt.title("Feature Importance - Mutual Information")
plt.xlabel("Mutual Information Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

top_features = mi_scores.head(15).index.tolist()
print("Top 15 features:")
print(top_features)
corr_top = x_train[top_features].corr()
plt.figure(figsize=(12, 9))
sns.heatmap(
    corr_top,
    cmap="RdPu",
    annot=True,
    fmt=".2f",
    linewidths=0.5)
plt.title("Correlation Between Top 15 Features")
plt.tight_layout()
plt.show()


upper = corr_top.where(np.triu(np.ones(corr_top.shape), k=1).astype(bool))
high_corr = upper.stack().reset_index()
high_corr.columns = ["Feature 1", "Feature 2", "Correlation"]
high_corr = ( high_corr[high_corr["Correlation"] > 0.90].sort_values(by="Correlation", ascending=False))
print(high_corr.head(10))


x_train_exp1 = x_train.copy()
x_val_exp1 = x_val.copy()
x_test_exp1 = x_test.copy()
print("Train:", x_train_exp1.shape)
print("Validation:", x_val_exp1.shape)
print("Test:", x_test_exp1.shape)
corr = x_train.corr().abs()
upper = corr.where( np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = set()
for column in upper.columns:
    for index in upper.index:
        if upper.loc[index, column] > 0.90:
            if mi_scores[index] < mi_scores[column]:
                to_drop.add(index)
            else:
                to_drop.add(column)
selected_features = [
    col for col in x_train.columns
    if col not in to_drop
]
x_train_exp2 = x_train[selected_features].copy()
x_val_exp2 = x_val[selected_features].copy()
x_test_exp2 = x_test[selected_features].copy()
print("Original features:", x_train.shape[1])
print("Removed features:", len(to_drop))
print("Remaining features:", len(selected_features))
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42)}

def evaluate_experiment(x_train, x_val, y_train, y_val, experiment_name):
    results = []
    for name, model in models.items():
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            model)
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_val)
        y_prob = pipeline.predict_proba(x_val)[:, 1]
        results.append({
            "Experiment": experiment_name,
            "Model": name,
            "Accuracy": accuracy_score(y_val, y_pred),
            "Precision": precision_score(y_val, y_pred, zero_division=0),
            "Recall": recall_score(y_val, y_pred, zero_division=0),
            "F1-score": f1_score(y_val, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_val, y_prob)})

    return results
results_exp1 = evaluate_experiment( x_train_exp1, x_val_exp1,y_train, y_val, "Original (30 features)")
results_exp2 = evaluate_experiment(x_train_exp2, x_val_exp2,y_train, y_val,"Reduced")
results = pd.DataFrame(results_exp1 + results_exp2)
print(results.round(4))
plt.figure(figsize=(10, 5))
sns.barplot(
    data=results,
    x="Model",
    y="F1-score",
    hue="Experiment",
    palette={"Original (30 features)": "#4DB2D6",   "Reduced": "#E75480" })

plt.title("F1-score: Original vs Reduced Features")
plt.xticks(rotation=25)
plt.tight_layout()
plt.show()


Q1 = x_train.quantile(0.25)
Q3 = x_train.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = ((x_train < lower_bound) | (x_train > upper_bound))
outliers_count = outliers.sum().sort_values(ascending=False)
print(outliers_count)


plt.figure(figsize=(18, 10))
for i, col in enumerate(x_train.columns):
    plt.subplot(5, 6, i + 1)
    sns.boxplot(y=x_train[col], color="#72A0C1")
    plt.title(col, fontsize=8)
plt.tight_layout()
plt.show()

from sklearn.dummy import DummyClassifier
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(x_train, y_train)
y_pred_dummy = dummy.predict(x_val)
print("Accuracy :", round(accuracy_score(y_val, y_pred_dummy) * 100, 2), "%")
print("Recall :", round(recall_score(y_val, y_pred_dummy) * 100, 2), "%")


cv = StratifiedKFold( n_splits=5,shuffle=True,random_state=42)
models = {
    "Logistic Regression": {
        "model": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42, max_iter=2000,tol=1e-4))]),
        "params": {
            "classifier__C": [0.01, 0.1, 1, 10, 100]}},
    "KNN": {
        "model": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier())]),
        "params": {
            "classifier__n_neighbors": [3, 5, 7, 9, 11, 13, 15, 17, 19, 21],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan"]}},

    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [3, 5, 6, 8, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "criterion": ["gini", "entropy"]}},
    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=42,
            n_jobs=1),
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 10],
            "min_samples_leaf": [1, 2],
            "criterion": ["gini", "entropy"]}},
    "SVM": {
        "model": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(random_state=42,probability=True))]),
        "params": {
            "classifier__C": [0.1, 1, 10, 100],
            "classifier__kernel": ["linear", "rbf"],
            "classifier__gamma": ["scale", "auto"]}},
    "XGBoost": {
        "model": XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [2, 3, 4, 5],
            "learning_rate": [0.03, 0.1, 0.2],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0]}}}

best_models = {}
grid_results = {}
for name, config in models.items():
    print(f"\n========== {name} ==========")
    grid = GridSearchCV(
        estimator=config["model"],
        param_grid=config["params"],
        scoring="recall",
        cv=cv,
        n_jobs=2,
        verbose=1)
    grid.fit(x_train, y_train)
    best_models[name] = grid.best_estimator_
    grid_results[name] = grid
    print("Best parameters:", grid.best_params_)
    print("Best CV Recall:", round(grid.best_score_ * 100, 2), "%")

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
inner_cv = StratifiedKFold(n_splits=5, shuffle=True,random_state=42)
def nested_oof_scores(config, X, y):
    oof_scores = np.zeros(len(y))
    for fold, (train_idx, valid_idx) in enumerate(
        outer_cv.split(X, y), start=1 ):
        print(f"Outer Fold {fold}")
        X_outer_train = X.iloc[train_idx]
        X_outer_valid = X.iloc[valid_idx]
        y_outer_train = y.iloc[train_idx]
        grid = GridSearchCV(
            estimator=config["model"],
            param_grid=config["params"],
            scoring="recall",
            cv=inner_cv,
            n_jobs=1)
        grid.fit(X_outer_train, y_outer_train)
        best_model = grid.best_estimator_
        fold_scores = best_model.predict_proba( X_outer_valid)[:, 1]
        oof_scores[valid_idx] = fold_scores
        print("Best parameters:", grid.best_params_)
    return oof_scores
def select_threshold(config, X, y):
    oof_scores = nested_oof_scores(config, X, y)
    thresholds = np.unique(oof_scores)

    results = []
    for threshold in thresholds:
        y_pred = (oof_scores >= threshold).astype(int)
        precision = precision_score( y, y_pred, zero_division=0)
        recall = recall_score( y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        if precision >= 0.90:
            results.append({
                "Threshold": threshold,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1})

    if len(results) == 0:
        return None, pd.DataFrame()
    results_df = pd.DataFrame(results)
    best = results_df.sort_values( ["Recall", "F1-score", "Precision"],ascending=[False, False, False]).iloc[0]

    return best["Threshold"], results_df


def evaluate_model(model, X, y, threshold):
    scores = model.predict_proba(X)[:, 1]
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix( y, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp)
    results = {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1-score": f1_score(y, y_pred, zero_division=0),
        "Specificity": specificity,
        "ROC-AUC": roc_auc_score(y, scores),
        "Balanced Accuracy": balanced_accuracy_score(y, y_pred),
        "MCC": matthews_corrcoef(y, y_pred),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Confusion Matrix": confusion_matrix(y, y_pred, labels=[0, 1]),
        "Scores": scores,
        "Predictions": y_pred}

    return results

all_results = {}
all_thresholds = {}
all_oof_tables = {}

for name, model in best_models.items():
    print(f"\n{'='*15} {name} {'='*15}")
    threshold, oof_table = select_threshold(models[name], x_train, y_train )
    if threshold is None:
        print("No eligible threshold.")
        continue
    all_thresholds[name] = threshold
    all_oof_tables[name] = oof_table
    print(f"Selected OOF threshold: {threshold:.4f}")
    train_results = evaluate_model(model, x_train, y_train, threshold)
    val_results = evaluate_model( model, x_val, y_val, threshold)
    all_results[name] = { "Training": train_results, "Validation": val_results}

    print("Training Recall:", round(train_results["Recall"] * 100, 2), "%")

    print("Validation Recall:",round(val_results["Recall"] * 100, 2), "%")

    print("Validation Precision:",round(val_results["Precision"] * 100, 2), "%")

    print(f"Finished {name}!")

dummy_results = {}
for dataset, X, y in [("Training", x_train, y_train), ("Validation", x_val, y_val)]:
    y_pred = dummy.predict(X)
    scores = dummy.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix( y, y_pred, labels=[0, 1]).ravel()

    specificity = tn / (tn + fp)
    dummy_results[dataset] = {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score( y, y_pred, zero_division=0),
        "F1-score": f1_score(y, y_pred, zero_division=0),
        "Specificity": specificity,
        "ROC-AUC": roc_auc_score(y, scores),
        "Balanced Accuracy": balanced_accuracy_score(y, y_pred),
        "MCC": matthews_corrcoef(y, y_pred),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn}

# Add Dummy to the other models
all_results["Dummy"] = dummy_results

rows = []
for name, results in all_results.items():
    for dataset in ["Training", "Validation"]:
        r = results[dataset]
        rows.append({
            "Model": name,
            "Dataset": dataset,
            "Threshold": all_thresholds.get(name, 0.5),
            "Accuracy": r["Accuracy"] * 100,
            "Precision": r["Precision"] * 100,
            "Recall": r["Recall"] * 100,
            "F1-score": r["F1-score"] * 100,
            "Specificity": r["Specificity"] * 100,
            "ROC-AUC": r["ROC-AUC"] * 100,
            "Balanced Accuracy": r["Balanced Accuracy"] * 100,
            "MCC": r["MCC"],
            "TP": r["TP"],
            "FP": r["FP"],
            "FN": r["FN"],
            "TN": r["TN"]})

df_results = pd.DataFrame(rows)
print(df_results.round(2))



df_validation = df_results[df_results["Dataset"] == "Validation"].copy()
print(df_validation.round(2))

rows = []
for name in best_models.keys():
    default = evaluate_model( best_models[name],x_val,y_val,0.5)
    optimized = all_results[name]["Validation"]
    rows.append({
        "Model": name,
        "Threshold Type": "Default",
        "Threshold": 0.5,
        "Precision (%)": default["Precision"] * 100,
        "Recall (%)": default["Recall"] * 100,
        "F1-score (%)": default["F1-score"] * 100 })
    rows.append({
        "Model": name,
        "Threshold Type": "Optimized",
        "Threshold": all_thresholds[name],
        "Precision (%)": optimized["Precision"] * 100,
        "Recall (%)": optimized["Recall"] * 100,
        "F1-score (%)": optimized["F1-score"] * 100})

df_threshold_comparison = pd.DataFrame(rows)
print(df_threshold_comparison.round(2))

confusion_metrics = ["TP", "FP", "FN", "TN"]
ax = df_validation.set_index("Model")[
    confusion_metrics].plot(
    kind="bar",
    figsize=(12, 6), 
    width=0.8,
    color= ["#8EBDCE",  "#A8CFAF", "#B7A4D5",  "#E98B9B"  ])

plt.title( "Comparison of Confusion Matrix Results - Validation", fontsize=15, fontweight="bold",)
plt.xlabel("Machine Learning Algorithms")
plt.ylabel("Number of Observations")
plt.xticks(rotation=0)
plt.legend(title="Confusion Matrix")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

performance_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "Specificity",
    "Balanced Accuracy",
    "ROC-AUC"]

ax = df_validation.set_index("Model")[
    performance_metrics].plot(
    kind="bar",
    figsize=(14, 7),
    width=0.8,
    color=[ "#8EBDCE",  
    "#E98B9B", 
    "#9B8AC4",  
    "#A8CFAF",  
    "#E8B879",  
    "#83B8AE", 
    "#C5A6C9" ] )

plt.title("Performance Comparison of Six Machine Learning Algorithms",fontsize=15, fontweight="bold")

plt.xlabel("Machine Learning Algorithms")
plt.ylabel("Performance (%)")
plt.ylim(0, 105)
plt.xticks(rotation=0)
plt.legend( title="Performance Metrics",bbox_to_anchor=(1.02, 1),loc="upper left")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# Precision–Recall Curves
plt.figure(figsize=(10, 7))
results_pr = []
for name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(x_val)[:, 1]
    else:
        y_scores = model.decision_function(x_val)
   
    precision, recall, thresholds = precision_recall_curve(y_val, y_scores)
    ap = average_precision_score(y_val, y_scores)
    plt.plot( recall,precision, label=f"{name} (AP = {ap:.3f})")
    threshold = all_thresholds[name]
    y_pred = (y_scores >= threshold).astype(int)
    prec = precision_score(y_val, y_pred, zero_division=0)
    rec = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    plt.scatter(rec,prec,s=65,edgecolors="black",zorder=5)

   
    results_pr.append({
        "Model": name,
        "OOF Threshold": threshold,
        "Validation Precision": prec,
        "Validation Recall": rec,
        "Validation F1": f1,
        "Average Precision": ap })

plt.axhline( y=0.90,color="red",linestyle="--",label="Minimum Precision = 0.90")

plt.xlabel("Recall (Sensitivity)")
plt.ylabel("Precision")
plt.title("Precision–Recall Curves with OOF-Selected Thresholds")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

df_pr = pd.DataFrame(results_pr)
print(df_pr.round(4))


#most stable
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

cv_stability = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=123)
scoring = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1",
    "Balanced Accuracy": "balanced_accuracy",
    "ROC-AUC": "roc_auc"}

stability_results = []
for name, model in best_models.items():
    print(f"Evaluating {name}...")
    scores = cross_validate(
        estimator=model,
        X=x_train,
        y=y_train,
        cv=cv_stability,
        scoring=scoring,
        n_jobs=2)

    for metric in scoring:
        values = scores[f"test_{metric}"]
        stability_results.append({
            "Model": name,
            "Metric": metric,
            "Mean": values.mean(),
            "Std": values.std(),
            "Min": values.min(),
            "Max": values.max()})


df_stability = pd.DataFrame(stability_results)
print( df_stability.round(4))



most_stable = (
    df_stability
    .loc[df_stability.groupby("Metric")["Std"].idxmin()]
    [["Metric", "Model", "Mean", "Std"]]
    .sort_values("Std")
    .reset_index(drop=True))
print("Most stable model for each metric:")
print(most_stable.round(4))

plt.figure(figsize=(12, 6))
sns.barplot(
    data=df_stability,
    x="Metric",
    y="Std",
    hue="Model",
    palette= [
    "#78AFC2",  
    "#8DBB96", 
    "#8975B5",  
    "#D97789",
    "#D9A45F",  
    "#6FA99E",  
    "#B58DBB"  ])
plt.title("Model Stability ")
plt.ylabel("(lower = more stable)")
plt.xlabel("Evaluation Metric")
plt.xticks(rotation=20)
plt.legend(title="Model", bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.show()

from sklearn.base import clone
#comparison scalin and without scaling
scale_results = []
for name in ["Logistic Regression", "KNN", "SVM"]:
    scaled_model = best_models[name]
    y_pred_scaled = scaled_model.predict(x_val)
    scores_scaled = scaled_model.predict_proba(x_val)[:, 1]
    scale_results.append({
        "Model": name,
        "Scaling": "With scaling",
        "Accuracy": accuracy_score(y_val, y_pred_scaled),
        "Precision": precision_score( y_val, y_pred_scaled, zero_division=0),
        "Recall": recall_score(y_val, y_pred_scaled, zero_division=0),
        "F1-score": f1_score( y_val, y_pred_scaled, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, scores_scaled)})
    classifier = clone(
    scaled_model.named_steps["classifier"] )

    if name == "Logistic Regression":
          classifier.set_params(max_iter=10000)
    unscaled_model = Pipeline([("scaler", "passthrough"),("classifier", classifier)])
    
    unscaled_model.fit(x_train, y_train)
    y_pred_unscaled = unscaled_model.predict(x_val)
    scores_unscaled = unscaled_model.predict_proba(x_val)[:, 1]
    scale_results.append({
        "Model": name,
        "Scaling": "Without scaling",
        "Accuracy": accuracy_score(y_val, y_pred_unscaled),
        "Precision": precision_score(y_val, y_pred_unscaled, zero_division=0),
        "Recall": recall_score( y_val, y_pred_unscaled, zero_division=0),
        "F1-score": f1_score( y_val, y_pred_unscaled, zero_division=0 ),
        "ROC-AUC": roc_auc_score(y_val, scores_unscaled)})

df_scaling = pd.DataFrame(scale_results)

print(df_scaling.round(4))


x_dev = pd.concat([x_train, x_val], axis=0)
y_dev = pd.concat([y_train, y_val], axis=0)
print("Development data:", x_dev.shape)
print("Development labels:", y_dev.shape)

final_threshold, final_oof_table = select_threshold( models["Logistic Regression"], x_dev,y_dev)

print("Final threshold:", round(final_threshold, 4))
final_grid = GridSearchCV(
    estimator=models["Logistic Regression"]["model"],
    param_grid=models["Logistic Regression"]["params"],
    scoring="recall",
    cv=inner_cv,
    n_jobs=2,
    refit=True)

final_grid.fit(x_dev, y_dev)
final_model = final_grid.best_estimator_
print("Final best parameters:", final_grid.best_params_)
print("Final training size:", len(x_dev))



y_test_scores = final_model.predict_proba(x_test)[:, 1]
y_test_pred = (y_test_scores >= final_threshold).astype(int)

cm = confusion_matrix(y_test,y_test_pred,labels=[0, 1])

tn, fp, fn, tp = cm.ravel()
print("FINAL TEST RESULTS")
print("Accuracy:", round(accuracy_score(y_test, y_test_pred) * 100, 2), "%")

print("Precision:",round(precision_score(y_test, y_test_pred) * 100, 2), "%")

print("Recall:",round(recall_score(y_test, y_test_pred) * 100, 2), "%")

print("F1-score:",round(f1_score(y_test, y_test_pred) * 100, 2), "%")

print("Specificity:",round(tn / (tn + fp) * 100, 2), "%")

print("Balanced Accuracy:",round(balanced_accuracy_score(y_test, y_test_pred) * 100, 2), "%")

print("ROC-AUC:",round(roc_auc_score(y_test, y_test_scores) * 100, 2), "%")

print("MCC:", round(matthews_corrcoef(y_test, y_test_pred), 4))

print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred,target_names=["Benign", "Malignant"]))


plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap=sns.color_palette(["#8EBDCE", "#E98B9B"], as_cmap=True),
    linewidths=2,
    linecolor="white",
    cbar=False,
    annot_kws={"size": 18, "weight": "bold"})


plt.title("Confusion Matrix (Test Set)",fontsize=15, fontweight="bold", pad=15)
plt.xlabel("Predicted Label", fontsize=12, labelpad=10)
plt.ylabel("Actual Label", fontsize=12, labelpad=10)
plt.xticks([0.5, 1.5], ["Benign", "Malignant"])
plt.yticks([0.5, 1.5], ["Benign", "Malignant"], rotation=0)
plt.tight_layout()
plt.show()


from sklearn.model_selection import learning_curve
def plot_learning_curve(model, name, X, y):
    train_sizes, train_scores, val_scores = learning_curve(
        estimator=model,
        X=X,
        y=y,
        train_sizes=np.linspace(0.2, 1.0, 5),
        cv=cv,
        scoring="recall",
        n_jobs=-1)
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)
    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, "o-",color="#17365D", label="Training Recall")
    plt.plot(train_sizes, val_mean, "o-", color="#C2185B", label="CV Recall")
    plt.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        color="#17365D",
        alpha=0.15)
    plt.fill_between(
        train_sizes,
        val_mean - val_std,
        val_mean + val_std,
        color="#C2185B",
        alpha=0.15)
    plt.xlabel("Number of Training Samples")
    plt.ylabel("Recall")
    plt.title(f"Learning Curve — {name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

models_to_study = ["Logistic Regression","Decision Tree","XGBoost"]

for name in models_to_study:
    plot_learning_curve( best_models[name],name,x_train,y_train )
else:
        print(f"{name} not found in best_models")


import shap
lr_model = final_model
scaler = lr_model.named_steps["scaler"]
lr_classifier = lr_model.named_steps["classifier"]
X_train_scaled = scaler.transform(x_dev)
X_test_scaled = scaler.transform(x_test)
masker = shap.maskers.Independent(X_train_scaled,max_samples=455)
explainer = shap.LinearExplainer(lr_classifier, masker)
shap_values_test = explainer(X_test_scaled)


shap.summary_plot(shap_values_test.values,X_test_scaled, feature_names=x_test.columns)

shap_importance = pd.DataFrame({ "Feature": x_test.columns, "Mean_SHAP": np.abs(shap_values_test.values).mean(axis=0)})
shap_importance = shap_importance.sort_values(by="Mean_SHAP",ascending=False)
display(shap_importance.head(15).round(4))


top_features = shap_importance.head(15).sort_values(by="Mean_SHAP",ascending=True)
colors = plt.cm.RdPu(np.linspace(0.15, 0.85, len(top_features)))
plt.figure(figsize=(12, 9))
plt.barh(top_features["Feature"],top_features["Mean_SHAP"],color=colors)
plt.xlabel("Mean(|SHAP value|) — Average impact on model output")
plt.ylabel("Features")
plt.title("Feature Importance - SHAP Values")
plt.tight_layout()
plt.show()

test_scores = final_model.predict_proba(x_test)[:, 1]
test_predictions = ( test_scores >= final_threshold).astype(int)
y_true = np.asarray(y_test)
y_pred = test_predictions

case_indices = {
    "TP": np.where((y_true == 1) & (y_pred == 1))[0],
    "TN": np.where((y_true == 0) & (y_pred == 0))[0],
    "FP": np.where((y_true == 0) & (y_pred == 1))[0],
    "FN": np.where((y_true == 1) & (y_pred == 0))[0]}

for case_name, indices in case_indices.items():

    if len(indices) == 0:
        print(f"No {case_name} example found.")
        continue

    i = indices[0]
    print("\n====================")
    print("Case:", case_name)
    print("True class:", y_true[i])
    print("Predicted class:", y_pred[i])
    print("Predicted probability:", round(test_scores[i], 4))

    shap.plots.waterfall( shap_values_test[i], max_display=10)


models_to_test = [ "Logistic Regression","XGBoost"]
noise_levels = [0, 0.01, 0.05, 0.10]
n_repeats = 30
feature_std = np.std(np.asarray(x_train),axis=0, ddof=0)
rng = np.random.default_rng(42)
noise_results = []
for repeat in range(n_repeats):

    print(f"Noise realization {repeat + 1}/{n_repeats}")

    for noise_level in noise_levels:
        noise_matrix = rng.normal( loc=0,scale=noise_level * feature_std, size=x_val.shape)
        X_noisy = x_val + noise_matrix
        X_noisy = pd.DataFrame(X_noisy,columns=x_val.columns,index=x_val.index)

        for model_name in models_to_test:
            model = best_models[model_name]
            threshold = all_thresholds[model_name]
            scores = model.predict_proba(X_noisy)[:, 1]
            predictions = ( scores >= threshold).astype(int)

            recall = recall_score(y_val, predictions,zero_division=0)

            f1 = f1_score(y_val, predictions, zero_division=0)

            noise_results.append({
                "Repeat": repeat + 1,
                "Model": model_name,
                "Noise Level": noise_level,
                "Recall": recall,
                "F1-score": f1})



df_noise = pd.DataFrame(noise_results)
df_noise_summary = (
    df_noise.groupby(["Model", "Noise Level"]).agg(
        Recall_Mean=("Recall", "mean"),
        Recall_Std=("Recall", "std"),
        F1_Mean=("F1-score", "mean"),
        F1_Std=("F1-score", "std")).reset_index())


df_noise_percent = df_noise_summary.copy()
percentage_columns = [ "Recall_Mean", "Recall_Std","F1_Mean", "F1_Std"]
df_noise_percent[percentage_columns] = ( df_noise_percent[percentage_columns] * 100)

df_noise_percent = df_noise_percent.rename(columns={
    "Recall_Mean": "Recall Mean (%)",
    "Recall_Std": "Recall Std (pp)",
    "F1_Mean": "F1 Mean (%)",
    "F1_Std": "F1 Std (pp)"})

display(df_noise_percent.round(2))


plt.figure(figsize=(9, 5))
for model_name in models_to_test:

    subset = df_noise_summary[df_noise_summary["Model"] == model_name]

    plt.errorbar(
        subset["Noise Level"] * 100,
        subset["Recall_Mean"] * 100,
        yerr=subset["Recall_Std"] * 100,
        marker="o",
        capsize=5,
        linewidth=2,
        markersize=7,
        color="#C2185B" if model_name == "Logistic Regression" else "#1565C0",
        label=model_name )

plt.xlabel("Noise Level (%)")
plt.ylabel("Mean Malignant Recall (%)")
plt.title("Recall Sensitivity to Synthetic Measurement Noise")
plt.ylim(90, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

outer_smote_cv = StratifiedKFold( n_splits=5, shuffle=True,random_state=42)
inner_smote_cv = StratifiedKFold( n_splits=5,shuffle=True,random_state=123)
smote_results = []
for model_name, config in models.items():

    print(f"\n========== {model_name} ==========")

    if isinstance(config["model"], Pipeline):
        classifier = config["model"].named_steps["classifier"]
    else:
        classifier = config["model"]

    param_grid = {}
    for key, values in config["params"].items():
        if key.startswith("classifier__"):
            param_grid[key] = values
        else:
            param_grid["classifier__" + key] = values

    for condition in ["Without SMOTE", "With SMOTE"]:
        print(f"\nCondition: {condition}")
        for fold, (train_idx, val_idx) in enumerate(outer_smote_cv.split(x_train, y_train), start=1):

            X_fold_train = x_train.iloc[train_idx]
            X_fold_val = x_train.iloc[val_idx]
            y_fold_train = y_train.iloc[train_idx]
            y_fold_val = y_train.iloc[val_idx]
            if condition == "With SMOTE":
                sampler = SMOTE(random_state=42,k_neighbors=5)
            else:
                sampler = "passthrough"
            experiment_pipeline = ImbPipeline([
                ("scaler", StandardScaler()),
                ("sampler", sampler),
                ("classifier", clone(classifier))])

           
            grid = GridSearchCV(
                estimator=experiment_pipeline,
                param_grid=param_grid,
                scoring="recall",
                cv=inner_smote_cv,
                n_jobs=1,
                refit=True)

            grid.fit(X_fold_train, y_fold_train)
            best_model = grid.best_estimator_
            y_pred = best_model.predict(X_fold_val)

            smote_results.append({
                "Model": model_name,
                "Condition": condition,
                "Fold": fold,
                "Precision": precision_score(
                    y_fold_val, y_pred, zero_division=0),
                "Recall": recall_score(
                    y_fold_val, y_pred, zero_division=0),
                "F1-score": f1_score(
                    y_fold_val, y_pred, zero_division=0),
                "Balanced Accuracy": balanced_accuracy_score(
                    y_fold_val, y_pred)})

df_smote_raw = pd.DataFrame(smote_results)
df_smote_summary = (df_smote_raw.groupby(["Model", "Condition"]).agg(
        Precision_Mean=("Precision", "mean"),
        Precision_Std=("Precision", "std"),
        Recall_Mean=("Recall", "mean"),
        Recall_Std=("Recall", "std"),
        F1_Mean=("F1-score", "mean"),
        F1_Std=("F1-score", "std"),
        Balanced_Accuracy_Mean=("Balanced Accuracy", "mean")).reset_index())

display(df_smote_summary.round(4))




