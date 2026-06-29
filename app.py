import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy.stats import chi2_contingency

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, roc_curve, auc)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

st.set_page_config(page_title="Hospitality Tech — Survey Insights", layout="wide", page_icon="🏨")
sns.set_style("whitegrid")

# ============================================================
# SIDEBAR — DATA UPLOAD
# ============================================================
st.sidebar.title("🏨 Hospitality Survey Dashboard")
uploaded_file = st.sidebar.file_uploader("Upload hospitality_survey_cleaned.csv", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.caption(
    "This dashboard validates demand for a unified hospitality-tech platform "
    "across the Indian hotel market using descriptive, diagnostic, predictive, "
    "and clustering analysis."
)

if uploaded_file is None:
    st.title("🏨 Hospitality Tech Platform — Market Validation Dashboard")
    st.info("👈 Upload `hospitality_survey_cleaned.csv` in the sidebar to begin.")
    st.stop()

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

df = load_data(uploaded_file)

numeric_cols = ["Num_Rooms", "ADR_INR", "Occupancy_Rate_Pct", "Current_Monthly_Spend_INR",
                "Willing_Monthly_Budget_INR", "Budget_vs_Spend_Ratio", "Num_Vendors",
                "Total_Challenges_Reported", "Total_Features_Wanted", "Challenge_Severity_1to5"]
challenge_cols = [c for c in df.columns if c.startswith("Challenge_") and c not in ["Challenge_Severity_1to5", "Challenge_None"]]
feature_flag_cols = [c for c in df.columns if c.startswith("Feature_")]

# ============================================================
# SIDEBAR — GLOBAL FILTERS
# ============================================================
st.sidebar.markdown("### Filters")
prop_types = st.sidebar.multiselect("Property Type", sorted(df["Property_Type"].unique()),
                                     default=sorted(df["Property_Type"].unique()))
locations = st.sidebar.multiselect("Location Type", sorted(df["Location_Type"].unique()),
                                    default=sorted(df["Location_Type"].unique()))

df_f = df[df["Property_Type"].isin(prop_types) & df["Location_Type"].isin(locations)].copy()

if len(df_f) < 20:
    st.sidebar.warning("Fewer than 20 rows match your filters — some charts/models may be unstable.")

st.title("🏨 Hospitality Tech Platform — Market Validation Dashboard")
st.caption(f"Showing {len(df_f)} of {len(df)} respondents based on current filters.")

tabs = st.tabs([
    "📊 Descriptive Analysis",
    "🔍 Cross-Tab & Diagnostic",
    "🤖 Classification Models",
    "🧩 K-Means Clustering",
    "📋 Executive Summary",
])

# ============================================================
# TAB 1 — DESCRIPTIVE ANALYSIS
# ============================================================
with tabs[0]:
    st.header("Descriptive Analysis")
    st.markdown(
        "Summary statistics and distributions of the core numeric and categorical "
        "variables — the foundation for every insight that follows."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Respondents", len(df_f))
    col2.metric("Avg Rooms", f"{df_f['Num_Rooms'].mean():.0f}")
    col3.metric("Avg ADR (₹)", f"{df_f['ADR_INR'].mean():,.0f}")
    col4.metric("Avg Willing Budget (₹/mo)", f"{df_f['Willing_Monthly_Budget_INR'].mean():,.0f}")

    st.subheader("Summary Statistics")
    st.dataframe(df_f[numeric_cols].describe().T.round(2), use_container_width=True)

    st.subheader("Distributions")
    sel_cols = st.multiselect("Choose variables to plot", numeric_cols, default=numeric_cols[:4])
    if sel_cols:
        n = len(sel_cols)
        ncols = 2
        nrows = (n + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
        axes = np.array(axes).reshape(-1)
        for ax, col in zip(axes, sel_cols):
            sns.histplot(df_f[col], kde=True, ax=ax, color="#4C72B0")
            ax.set_title(col)
        for ax in axes[len(sel_cols):]:
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("Categorical Composition")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(df_f["Property_Type"].value_counts().reset_index(),
                     x="Property_Type", y="count", title="Property Type Distribution",
                     color="Property_Type")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        order = ["Yes", "Maybe", "No"]
        vc = df_f["Interest_Level"].value_counts().reindex(order).reset_index()
        fig = px.bar(vc, x="Interest_Level", y="count", title="Interest Level Distribution",
                     color="Interest_Level", color_discrete_map={"Yes": "#55A868", "Maybe": "#DD8452", "No": "#C44E52"})
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 2 — CROSS-TAB & DIAGNOSTIC ANALYSIS
# ============================================================
with tabs[1]:
    st.header("Cross-Tabulation & Diagnostic Analysis")
    st.markdown(
        "Choose any two categorical variables to cross-tabulate, with an automatic "
        "Chi-Square significance test to confirm whether the relationship is real "
        "or could be due to chance."
    )

    cat_options = ["Property_Type", "Location_Type", "Decision_Maker", "Contract_Lockin",
                    "Switching_Barrier", "Payment_Preference", "Single_Module_Priority",
                    "Num_Properties_Owned", "OTA_Inventory_Method"]

    c1, c2 = st.columns(2)
    with c1:
        var1 = st.selectbox("Row variable", cat_options, index=0)
    with c2:
        var2 = st.selectbox("Column variable", ["Interest_Level"] + cat_options, index=0)

    if var1 == var2:
        st.warning("Pick two different variables.")
    else:
        ct_counts = pd.crosstab(df_f[var1], df_f[var2])
        ct_pct = pd.crosstab(df_f[var1], df_f[var2], normalize="index") * 100

        chi2, p_value, dof, _ = chi2_contingency(ct_counts)
        sig_color = "🟢" if p_value < 0.05 else "🟡"
        st.markdown(f"**Chi-Square = {chi2:.2f} | p-value = {p_value:.4f} {sig_color}**")
        if p_value < 0.05:
            st.success(f"Statistically significant relationship (p < 0.05) between {var1} and {var2}.")
        else:
            st.warning(f"No statistically significant relationship detected (p ≥ 0.05).")

        cc1, cc2 = st.columns(2)
        with cc1:
            st.write("Raw counts")
            st.dataframe(ct_counts, use_container_width=True)
        with cc2:
            st.write("Row-wise %")
            st.dataframe(ct_pct.round(1), use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 4 + 0.3 * len(ct_pct)))
        sns.heatmap(ct_pct.round(1), annot=True, fmt=".1f", cmap="YlGnBu", ax=ax)
        ax.set_title(f"{var2} (%) within each {var1}")
        st.pyplot(fig)

    st.subheader("Correlation — Drivers of Interest")
    diag_cols = numeric_cols + ["Interest_Level_Ordinal"]
    corr_matrix = df_f[diag_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)

    st.subheader("Challenge ↔ Feature Co-occurrence")
    assoc_corr = df_f[challenge_cols + feature_flag_cols].corr().loc[challenge_cols, feature_flag_cols]
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(assoc_corr.round(2), annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                xticklabels=[c.replace("Feature_", "") for c in feature_flag_cols],
                yticklabels=[c.replace("Challenge_", "") for c in challenge_cols], ax=ax)
    ax.set_xlabel("Desired Feature")
    ax.set_ylabel("Reported Challenge")
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)

# ============================================================
# TAB 3 — CLASSIFICATION MODELS
# ============================================================
with tabs[2]:
    st.header("Classification Models — Predicting Interest Level")
    st.markdown(
        "Train KNN, Decision Tree, Random Forest, and Gradient Boosting to predict "
        "`Interest_Level` (Yes/Maybe/No), then compare accuracy, precision, recall, "
        "F1, confusion matrices, and ROC curves."
    )

    if len(df_f) < 30:
        st.error("Need at least 30 rows after filtering to train classification models reliably.")
    else:
        feature_cols_model = (
            ["Num_Rooms", "ADR_INR", "Occupancy_Rate_Pct", "Num_Vendors", "Property_Age_Years",
             "Num_Properties_Owned_Ordinal", "Challenge_Severity_1to5", "Total_Challenges_Reported",
             "Total_Features_Wanted", "Current_Monthly_Spend_INR", "Willing_Monthly_Budget_INR",
             "Budget_vs_Spend_Ratio", "Contract_Lockin_Ordinal"]
            + challenge_cols + feature_flag_cols
            + [c for c in df_f.columns if c.startswith("Property_Type_")]
            + [c for c in df_f.columns if c.startswith("Decision_Maker_")]
        )
        feature_cols_model = [c for c in feature_cols_model if c in df_f.columns]

        X = df_f[feature_cols_model].copy()
        le = LabelEncoder()
        y = le.fit_transform(df_f["Interest_Level"])
        class_labels = le.classes_

        test_size = st.slider("Test set size (%)", 15, 40, 25, step=5) / 100

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
        except ValueError:
            st.error("Not enough samples in one class to stratify-split after filtering. Widen your filters.")
            st.stop()

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        models = {
            "KNN": KNeighborsClassifier(n_neighbors=7),
            "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=42),
        }

        results, preds = {}, {}
        with st.spinner("Training models..."):
            for name, model in models.items():
                model.fit(X_train_s, y_train)
                train_pred = model.predict(X_train_s)
                test_pred = model.predict(X_test_s)
                test_proba = model.predict_proba(X_test_s)
                preds[name] = {"test_pred": test_pred, "test_proba": test_proba}
                results[name] = {
                    "Train Accuracy": accuracy_score(y_train, train_pred),
                    "Test Accuracy": accuracy_score(y_test, test_pred),
                    "Precision": precision_score(y_test, test_pred, average="weighted", zero_division=0),
                    "Recall": recall_score(y_test, test_pred, average="weighted", zero_division=0),
                    "F1 Score": f1_score(y_test, test_pred, average="weighted", zero_division=0),
                }

        metrics_df = pd.DataFrame(results).T.round(3)
        metrics_df["Overfit Gap"] = (metrics_df["Train Accuracy"] - metrics_df["Test Accuracy"]).round(3)

        st.subheader("Model Comparison")
        st.dataframe(metrics_df, use_container_width=True)

        best_model_name = metrics_df["F1 Score"].idxmax()
        st.success(f"🏆 Best model by Test F1 Score: **{best_model_name}**")

        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(metrics_df.reset_index(), x="index", y=["Train Accuracy", "Test Accuracy"],
                         barmode="group", title="Train vs Test Accuracy")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.bar(metrics_df.reset_index(), x="index", y=["Precision", "Recall", "F1 Score"],
                         barmode="group", title="Precision / Recall / F1 (Test Set)")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Confusion Matrices")
        cm_cols = st.columns(4)
        for col, (name, model) in zip(cm_cols, models.items()):
            with col:
                cm = confusion_matrix(y_test, preds[name]["test_pred"])
                fig, ax = plt.subplots(figsize=(4, 3.5))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=class_labels, yticklabels=class_labels)
                ax.set_title(name, fontsize=10)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)

        st.subheader("ROC Curves (One-vs-Rest)")
        y_test_bin = label_binarize(y_test, classes=list(range(len(class_labels))))
        roc_cols = st.columns(4)
        colors = ["#C44E52", "#DD8452", "#55A868"]
        for col, (name, model) in zip(roc_cols, models.items()):
            with col:
                fig, ax = plt.subplots(figsize=(4, 3.5))
                proba = preds[name]["test_proba"]
                for i, color in zip(range(len(class_labels)), colors):
                    fpr, tpr, _ = roc_curve(y_test_bin[:, i], proba[:, i])
                    roc_auc = auc(fpr, tpr)
                    ax.plot(fpr, tpr, color=color, lw=1.5, label=f"{class_labels[i]} ({roc_auc:.2f})")
                ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
                ax.set_title(name, fontsize=10)
                ax.legend(fontsize=6, loc="lower right")
                st.pyplot(fig)

        if best_model_name in ["Random Forest", "Gradient Boosting"]:
            st.subheader(f"Feature Importance ({best_model_name})")
            importances = pd.Series(models[best_model_name].feature_importances_, index=feature_cols_model)
            top_feat = importances.sort_values(ascending=False).head(12)
            fig = px.bar(top_feat.sort_values().reset_index(), x=0, y="index", orientation="h",
                         title=f"Top 12 Drivers of Interest — {best_model_name}",
                         labels={"0": "Importance", "index": "Feature"})
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 4 — K-MEANS CLUSTERING
# ============================================================
with tabs[3]:
    st.header("K-Means Clustering — Hotel Segments")
    st.markdown(
        "Discover natural hotel segments based on size, pricing, fragmentation, "
        "pain severity, and feature appetite — independent of the survey's interest question."
    )

    cluster_features = ["Num_Rooms", "ADR_INR", "Occupancy_Rate_Pct", "Num_Vendors",
                         "Willing_Monthly_Budget_INR", "Challenge_Severity_1to5", "Total_Features_Wanted"]

    if len(df_f) < 20:
        st.error("Need at least 20 rows after filtering to cluster reliably.")
    else:
        X_cluster = df_f[cluster_features].copy()
        X_cluster_scaled = StandardScaler().fit_transform(X_cluster)

        st.subheader("Elbow Method & Silhouette Score")
        max_k = min(9, len(df_f) - 1)
        k_range = range(2, max_k)
        inertias, sil_scores = [], []
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_cluster_scaled)
            inertias.append(km.inertia_)
            sil_scores.append(silhouette_score(X_cluster_scaled, labels))

        c1, c2 = st.columns(2)
        with c1:
            fig = px.line(x=list(k_range), y=inertias, markers=True,
                          labels={"x": "Number of Clusters (k)", "y": "Inertia"}, title="Elbow Method")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.line(x=list(k_range), y=sil_scores, markers=True,
                          labels={"x": "Number of Clusters (k)", "y": "Silhouette Score"}, title="Silhouette Score by k")
            st.plotly_chart(fig, use_container_width=True)

        suggested_k = list(k_range)[int(np.argmax(sil_scores))]
        st.info(f"Suggested k by highest silhouette score: **{suggested_k}**")

        chosen_k = st.slider("Choose number of clusters (k)", 2, max_k - 1, min(5, max_k - 1))

        kmeans_final = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
        df_f["Cluster"] = kmeans_final.fit_predict(X_cluster_scaled)

        st.subheader("Cluster Profiles")
        cluster_profile = df_f.groupby("Cluster")[cluster_features].mean().round(1)
        cluster_profile["Count"] = df_f["Cluster"].value_counts().sort_index()
        cluster_profile["Dominant_Property_Type"] = df_f.groupby("Cluster")["Property_Type"].agg(lambda x: x.mode()[0])
        cluster_profile["Pct_Interested_Yes"] = (df_f.groupby("Cluster")["Interest_Level"]
                                                  .apply(lambda x: (x == "Yes").mean() * 100).round(1))
        cluster_profile["Value_Score"] = (cluster_profile["Pct_Interested_Yes"] / 100) * cluster_profile["Willing_Monthly_Budget_INR"]
        st.dataframe(cluster_profile.sort_values("Value_Score", ascending=False), use_container_width=True)

        best_cluster_id = cluster_profile["Value_Score"].idxmax()
        st.success(
            f"🏆 Highest-value cluster: **Cluster {best_cluster_id}** "
            f"({cluster_profile.loc[best_cluster_id, 'Dominant_Property_Type']}) — "
            f"{cluster_profile.loc[best_cluster_id, 'Pct_Interested_Yes']}% interested, "
            f"avg willing budget ₹{cluster_profile.loc[best_cluster_id, 'Willing_Monthly_Budget_INR']:,.0f}/month"
        )

        st.subheader("3D Cluster Visualization (PCA-Reduced)")
        pca = PCA(n_components=3)
        pca_components = pca.fit_transform(X_cluster_scaled)
        df_f["PCA1"], df_f["PCA2"], df_f["PCA3"] = pca_components[:, 0], pca_components[:, 1], pca_components[:, 2]

        fig = px.scatter_3d(
            df_f, x="PCA1", y="PCA2", z="PCA3", color=df_f["Cluster"].astype(str),
            hover_data=["Property_Type", "Num_Rooms", "ADR_INR", "Willing_Monthly_Budget_INR", "Interest_Level"],
            title="3D Cluster Visualization", opacity=0.75,
        )
        fig.update_traces(marker=dict(size=5))
        fig.update_layout(height=650)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Variance explained by 3 PCA components: {pca.explained_variance_ratio_.sum():.1%}")

# ============================================================
# TAB 5 — EXECUTIVE SUMMARY
# ============================================================
with tabs[4]:
    st.header("Executive Summary")

    interest_pct = df_f["Interest_Level"].value_counts(normalize=True) * 100
    yes_pct = interest_pct.get("Yes", 0)
    maybe_pct = interest_pct.get("Maybe", 0)
    no_pct = interest_pct.get("No", 0)

    c1, c2, c3 = st.columns(3)
    c1.metric("Yes — Interested", f"{yes_pct:.1f}%")
    c2.metric("Maybe", f"{maybe_pct:.1f}%")
    c3.metric("No", f"{no_pct:.1f}%")

    st.markdown(f"""
**Combined demand (Yes + Maybe): {yes_pct + maybe_pct:.1f}%**

- **Average willingness to pay:** ₹{df_f['Willing_Monthly_Budget_INR'].mean():,.0f}/month, vs current average spend of ₹{df_f['Current_Monthly_Spend_INR'].mean():,.0f}/month
- **Average Budget-to-Spend ratio:** {df_f['Budget_vs_Spend_Ratio'].mean():.2f}x — respondents are willing to pay {(df_f['Budget_vs_Spend_Ratio'].mean()-1)*100:.0f}% more than they currently spend for a unified platform
- **Average vendor fragmentation:** {df_f['Num_Vendors'].mean():.1f} separate vendors per property
- **Most common reported challenge:** {df_f[challenge_cols].sum().idxmax().replace('Challenge_', '')}
- **Most desired feature:** {df_f[feature_flag_cols].sum().idxmax().replace('Feature_', '')}

Use the **Classification Models** tab to identify your ideal-customer-profile signals, and the
**K-Means Clustering** tab to confirm which hotel segment to target first for go-to-market.
""")

    st.subheader("Filtered Data Preview")
    st.dataframe(df_f.head(20), use_container_width=True)
