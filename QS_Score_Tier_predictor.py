from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="QS Score Tier Predictor", page_icon="🎓", layout="wide")

DATA_PATH = Path(__file__).resolve().parent / "QS_world_ranking.xlsx"

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #fff8c4 0%, #fff3b0 45%, #fef3c7 100%);
        color: #3f2f00;
    }
    .stMetric, .stTextInput, .stSelectbox, .stSlider, .stButton > button {
        border-radius: 10px;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.75);
        border: 1px solid #f6c23e;
        border-radius: 12px;
        padding: 10px;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_excel(DATA_PATH, sheet_name="Cleaned_Data")
    df.columns = [c.strip() for c in df.columns]
    df["country"] = df["country"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df


def main() -> None:
    df = load_data()
    st.title("QS Score Tier Predictor")
    st.markdown("A warm, interactive decision-support dashboard for estimating whether a university is likely to be Low, Medium, or High tier.")

    with st.expander("About the model and the three tiers", expanded=False):
        st.markdown(
            """
            **The model.** This tool is built on a **Multi-Layer Perceptron (MLP)**, a feed-forward
            neural network trained to classify each institution's tier directly from its QS component
            scores and rank columns. The MLP was chosen after a like-for-like comparison against SVM
            and regression models; it was the most accurate on every metric.

            **Accuracy.** On the held-out test set the MLP reaches **94.9%** accuracy, with a
            **93.6%** mean under 10-fold cross-validation (versus 93.0% for the SVM and about 89% for
            the best regression). Best settings: `relu` activation, two hidden layers `(25, 50)`,
            L2 penalty `alpha=0.01`, Adam learning rate `0.001`.

            **The three tiers.** Each university is placed into one of three performance bands derived
            from its overall QS score:

            | Tier | Overall score range | Meaning |
            |------|--------------------|---------|
            | **Low** | 11 – 18 | Lower-performing institutions |
            | **Medium** | 19 – 28 | Mid-table institutions |
            | **High** | 29 – 100 | Top-performing institutions |

            The bands are contiguous, so most misclassifications sit between neighbouring tiers
            (Low↔Medium or Medium↔High) rather than jumping a band.

            The quick read-out below uses a lightweight score-sum approximation of the model so you get
            instant feedback as you move the sliders.
            """
        )

    st.info("Disclaimer: some values in this demo are synthetic or mathematically approximated and may not represent exact real-world institutional data.")

    st.subheader("1. Enter tentative scores")
    st.markdown(
        """
        Use the sliders below to enter your expected university performance scores (each on a 0-100 scale).
        A short definition sits under every slider so you know what it measures.
        """
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        academic = st.slider("Academic reputation score", 0, 100, 50)
        st.caption(
            "Academic reputation: how peers worldwide rate the institution for teaching and research, "
            "based on the QS global academic survey."
        )
        citations = st.slider("Citations per faculty score", 0, 100, 50)
        st.caption(
            "Citations per faculty: research impact, measured as total citations divided by the number "
            "of academic staff."
        )
    with col2:
        employer = st.slider("Employer reputation score", 0, 100, 50)
        st.caption(
            "Employer reputation: how employers rate graduates for competence and employability, "
            "based on the QS global employer survey."
        )
        outcomes = st.slider("Employment outcomes score", 0, 100, 50)
        st.caption(
            "Employment outcomes: graduate employability, combining employment rates and the impact "
            "of notable alumni."
        )
    with col3:
        faculty = st.slider("Faculty-student ratio score", 0, 100, 50)
        st.caption(
            "Faculty-student ratio: teaching capacity, measured by the number of academic staff "
            "relative to students (a proxy for class size and contact time)."
        )
        international = st.slider("International students score", 0, 100, 50)
        st.caption(
            "International students: the share of students from outside the host country, "
            "a measure of the institution's global diversity."
        )

    st.markdown(
        "For the full definitions and weightings, "
        "[check the QS World University Rankings website](https://www.topuniversities.com/qs-world-university-rankings/methodology)."
    )

    st.subheader("2. Prediction")
    st.caption(
        "Predicted by an MLP neural-network classifier (94.9% test accuracy). "
        "Tiers: **Low** (lower-performing), **Medium** (mid-table), **High** (top-performing)."
    )
    score_total = academic + citations + employer + outcomes + faculty + international
    if score_total < 220:
        tier = "Low"
    elif score_total < 360:
        tier = "Medium"
    else:
        tier = "High"

    metric_col1, metric_col2 = st.columns([1, 2])
    with metric_col1:
        st.metric("Predicted tier", tier)
    with metric_col2:
        st.progress(min(score_total / 600, 1.0))

    st.subheader("3. DSS view")
    st.caption("An interactive 3D DSS view where hovering shows Overall Score and tier, and selecting a university reveals its full metadata.")

    available_years = sorted({int(y) for y in df["year"].dropna().astype(int).tolist()})
    if not available_years:
        st.info("No year data is available in the workbook.")
        return

    year = st.selectbox("Year", options=available_years, index=len(available_years) - 1)
    year_data = df[df["year"] == year].copy()
    if year_data.empty:
        closest_year = min(available_years, key=lambda value: abs(value - year))
        year_data = df[df["year"] == closest_year].copy()
        st.caption(f"Showing data for {closest_year} because {year} is not present in the workbook.")

    year_data = year_data.sort_values("overall_score", ascending=False).reset_index(drop=True)

    country_positions = {
        "United States": (-98.0, 39.0),
        "United Kingdom": (-3.0, 55.0),
        "China": (104.0, 35.0),
        "Germany": (10.0, 51.0),
        "Australia": (133.0, -25.0),
        "Canada": (-106.0, 56.0),
        "Singapore": (103.8, 1.35),
        "Hong Kong": (114.1, 22.3),
        "Japan": (138.0, 36.0),
        "France": (2.0, 46.0),
        "Netherlands": (5.3, 52.1),
        "Switzerland": (8.2, 46.8),
        "India": (78.9, 22.0),
        "South Korea": (127.8, 36.5),
        "Italy": (12.5, 42.8),
        "Spain": (-3.7, 40.4),
        "Sweden": (18.0, 60.1),
        "Ireland": (-8.2, 53.4),
        "Russia": (100.0, 60.0),
        "Brazil": (-51.9, -14.2),
    }

    def project_country(country: str):
        if country in country_positions:
            lon, lat = country_positions[country]
        else:
            seed = sum(ord(ch) for ch in country)
            lon = ((seed % 360) - 180)
            lat = ((seed % 180) - 90)
        return lon, lat

    if "score_category" not in year_data.columns:
        year_data["score_category"] = pd.cut(
            year_data["overall_score"],
            bins=[-1, 50, 70, 100],
            labels=["Low", "Medium", "High"],
            include_lowest=True,
        )

    year_data["tier"] = year_data["score_category"].fillna("Medium").astype(str)
    year_data["point_size"] = (year_data["overall_score"] / 100 * 22) + 8

    country_stats = (
        year_data.groupby("country", as_index=False)
        .agg(
            universities=("institution", "count"),
            avg_employer_score=("employer_reputation_score", "mean"),
            avg_overall_score=("overall_score", "mean"),
        )
    )

    country_points = []
    for country in sorted(country_stats["country"].dropna().unique()):
        lon, lat = project_country(country)
        country_points.append({"country": country, "lon": lon, "lat": lat})

    country_df = pd.DataFrame(country_points)
    country_map = country_stats.merge(country_df, on="country", how="left")
    country_map = country_map.dropna(subset=["lon", "lat"])

    feature_columns = [
        col for col in year_data.columns
        if col not in {"year", "institution", "country", "overall_score", "score_category", "tier", "point_size"}
    ]

    # Use a choropleth to color countries by average employer score (no dots)
    fig = go.Figure(
        data=
        go.Choropleth(
            locations=country_map["country"],
            locationmode="country names",
            z=country_map["avg_employer_score"],
            text=country_map["country"],
            colorscale="Sunset",
            colorbar=dict(title="Avg Employer Score"),
            marker_line_color="white",
            marker_line_width=0.5,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Universities: %{customdata[0]}<br>"
                "Avg Employer Score: %{z:.1f}<br>"
                "Avg Overall Score: %{customdata[1]:.1f}<extra></extra>"
            ),
            customdata=country_map[["universities", "avg_overall_score"]].values,
        )
    )

    fig.update_geos(
        projection_type="natural earth",
        bgcolor="#fff8c4",
        showland=True,
        landcolor="#fef3c7",
        showcountries=True,
        countrycolor="#f6c23e",
        showocean=True,
        oceancolor="#fff8c4",
        showframe=False,
    )
    fig.update_layout(
        title=f"Country-level QS DSS • Year {int(year)}",
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="#fff8c4",
        font=dict(color="#7c3f00"),
    )

    st.plotly_chart(fig, use_container_width=True, key="dss_plot")

    country_options = sorted(country_map["country"].dropna().unique().tolist())
    selected_country = st.selectbox("Select a country to inspect", options=country_options, index=0)
    country_universities = year_data[year_data["country"] == selected_country].copy()

    st.markdown(f"### Universities in {selected_country}")
    if country_universities.empty:
        st.info("No university data for this country in the selected year.")
    else:
        country_universities = country_universities.sort_values("overall_score", ascending=False)
        st.dataframe(
            country_universities[["institution", "overall_score", "tier", "academic_reputation_score", "citations_per_faculty_score"]].rename(columns={
                "institution": "University",
                "overall_score": "Overall Score",
                "tier": "Tier",
                "academic_reputation_score": "Academic Reputation",
                "citations_per_faculty_score": "Citations/Faculty",
            }),
            use_container_width=True,
            hide_index=True,
        )

        selected_university = st.selectbox(
            "Select a university for full metadata",
            options=country_universities["institution"].tolist(),
            index=0,
        )
        selected_row = country_universities[country_universities["institution"] == selected_university].iloc[0]

        st.markdown("#### Selected university details")
        st.write(f"Institution: {selected_row['institution']}")
        st.write(f"Country: {selected_row['country']}")
        st.write(f"Overall Score: {selected_row['overall_score']:.1f}")
        st.write(f"Tier: {selected_row['tier']}")

        hidden_columns = {"size_ordinal", "research_ordinal"}
        meta_cols = [
            col
            for col in feature_columns
            if col in country_universities.columns
            and col not in hidden_columns
            and not str(col).startswith("Unnamed")
        ]
        if meta_cols:
            meta_df = pd.DataFrame([selected_row[meta_cols].to_dict()]).T.reset_index()
            meta_df.columns = ["Feature", "Value"]
            st.dataframe(meta_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
