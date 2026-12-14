
import streamlit as st
import pandas as pd
import difflib
import json
import os
from itertools import combinations
from groq import Groq
from dotenv import load_dotenv

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="AI Bug Report Analyzer",
    page_icon="🐞",
    layout="wide"
)

REQUIRED_COLUMNS = [
    "bug_id",
    "module",
    "reported_on",
    "title",
    "steps",
    "reporter_severity"
]

SEVERITY_ORDER = {
    "Critical": 1,
    "High": 2,
    "Medium": 3,
    "Low": 4
}

MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

# --------------------------------------------------
# GROQ CLIENT
# --------------------------------------------------

def get_groq_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            pass

    if not api_key:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY "
            "to your .env file."
        )

    return Groq(api_key=api_key)


# --------------------------------------------------
# AI JSON RESPONSE
# --------------------------------------------------

def ask_groq(prompt):

    client = get_groq_client()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert software QA engineer. "
                    "Analyze bug reports accurately. "
                    "Return only valid JSON."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        response_format={"type": "json_object"}
    )

    result = response.choices[0].message.content

    return json.loads(result)


# --------------------------------------------------
# CSV VALIDATION
# --------------------------------------------------

def validate_csv(df):

    if df.empty:
        return False, "The uploaded CSV is empty."

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        return False, (
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    df = df.dropna(how="all")

    if df.empty:
        return False, "The CSV contains no usable records."

    return True, "CSV validation successful."


# --------------------------------------------------
# DUPLICATE CANDIDATE DETECTION
# --------------------------------------------------

def find_duplicate_candidates(df, threshold):

    candidates = []

    # Compare bugs only within the same module
    for module, group in df.groupby(
        df["module"].astype(str).str.strip().str.lower()
    ):

        indexes = list(group.index)

        for i, j in combinations(indexes, 2):

            title1 = str(df.at[i, "title"]).strip().lower()
            title2 = str(df.at[j, "title"]).strip().lower()

            if not title1 or not title2:
                continue

            similarity = difflib.SequenceMatcher(
                None,
                title1,
                title2
            ).ratio()

            if similarity >= threshold:

                candidates.append({
                    "bug_id_1": str(df.at[i, "bug_id"]),
                    "bug_id_2": str(df.at[j, "bug_id"]),
                    "module": str(df.at[i, "module"]),
                    "title_1": str(df.at[i, "title"]),
                    "title_2": str(df.at[j, "title"]),
                    "similarity": round(similarity * 100, 2),
                    "index_1": i,
                    "index_2": j
                })

    return candidates


# --------------------------------------------------
# AI DUPLICATE CONFIRMATION
# --------------------------------------------------

def confirm_duplicate(bug1, bug2):

    prompt = f"""
    Compare these two software bug reports.

    Bug 1:
    Module: {bug1['module']}
    Title: {bug1['title']}
    Steps: {bug1['steps']}

    Bug 2:
    Module: {bug2['module']}
    Title: {bug2['title']}
    Steps: {bug2['steps']}

    Decide whether they describe the same underlying bug.

    Similar titles alone do not prove duplication.
    Consider the actual behavior and reproduction steps.

    Return JSON in this format:

    {{
        "is_duplicate": true,
        "reason": "Explain why they are or are not duplicates."
    }}

    is_duplicate must be a boolean.
    """

    result = ask_groq(prompt)

    if not isinstance(result.get("is_duplicate"), bool):
        raise ValueError("Invalid duplicate response from AI.")

    return {
        "is_duplicate": result["is_duplicate"],
        "reason": str(result.get("reason", "No reason provided."))
    }


# --------------------------------------------------
# AI SEVERITY AND DEVELOPER SUMMARY
# --------------------------------------------------

def analyze_bug(bug):

    prompt = f"""
    Analyze this software bug report as an expert QA engineer.

    Bug ID: {bug['bug_id']}
    Module: {bug['module']}
    Title: {bug['title']}
    Steps: {bug['steps']}
    Reporter Severity: {bug['reporter_severity']}

    Assign an AI severity based on the actual impact.

    Severity levels:
    Critical: System failure, security risk, or major business impact.
    High: Major functionality is broken.
    Medium: Functionality is affected but a workaround may exist.
    Low: Minor issue with limited impact.

    Do not blindly copy reporter severity.
    Use the reporter severity as supporting information.

    Write a concise developer-ready summary containing:
    - Problem description
    - Affected functionality
    - Expected behavior
    - Recommended investigation

    Return ONLY JSON:

    {{
        "ai_severity": "High",
        "justification": "Reason for assigning this severity.",
        "developer_summary": "Clear technical summary for developers."
    }}
    """

    result = ask_groq(prompt)

    severity = str(
        result.get("ai_severity", "")
    ).strip().capitalize()

    if severity not in SEVERITY_ORDER:
        raise ValueError("AI returned an invalid severity.")

    return {
        "ai_severity": severity,
        "justification": str(
            result.get("justification", "")
        ),
        "developer_summary": str(
            result.get("developer_summary", "")
        )
    }


# --------------------------------------------------
# UNION FIND FOR DUPLICATE GROUPS
# --------------------------------------------------

def build_duplicate_groups(df, pair_results):

    parent = {i: i for i in df.index}

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):

        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    # Merge only AI-confirmed duplicates
    for result in pair_results:

        if result["is_duplicate"]:
            union(
                result["index_1"],
                result["index_2"]
            )

    groups = {}

    for index in df.index:

        root = find(index)

        groups.setdefault(root, []).append(index)

    return [
        indexes
        for indexes in groups.values()
        if len(indexes) > 1
    ]


# --------------------------------------------------
# MAIN AI ANALYSIS
# --------------------------------------------------

def run_analysis(df, threshold):

    candidates = find_duplicate_candidates(
        df,
        threshold
    )

    pair_results = []

    progress = st.progress(0)
    status = st.empty()

    total = len(candidates)

    # Step 1: Confirm candidate duplicates
    for count, candidate in enumerate(candidates):

        status.write(
            f"Checking duplicate pair {count + 1}/{total}"
        )

        bug1 = df.loc[candidate["index_1"]].to_dict()
        bug2 = df.loc[candidate["index_2"]].to_dict()

        try:

            ai_result = confirm_duplicate(
                bug1,
                bug2
            )

        except Exception as error:

            ai_result = {
                "is_duplicate": False,
                "reason": f"AI confirmation failed: {error}"
            }

        pair_results.append({
            **candidate,
            **ai_result
        })

        progress.progress(
            (count + 1) / max(total, 1) * 0.5
        )

    # Step 2: Build confirmed duplicate groups
    duplicate_groups = build_duplicate_groups(
        df,
        pair_results
    )

    # Step 3: Create unique bug records
    grouped_indexes = {
        index
        for group in duplicate_groups
        for index in group
    }

    unique_records = []

    processed = set()

    for group in duplicate_groups:

        # Choose the first record as representative
        representative = df.loc[group[0]].to_dict()

        representative["merged_bug_ids"] = ", ".join(
            df.loc[group]["bug_id"].astype(str).tolist()
        )

        representative["duplicate_count"] = len(group)

        unique_records.append(representative)

        processed.update(group)

    for index in df.index:

        if index not in processed:

            record = df.loc[index].to_dict()

            record["merged_bug_ids"] = str(
                record["bug_id"]
            )

            record["duplicate_count"] = 1

            unique_records.append(record)

    # Step 4: AI severity and summaries
    final_records = []

    total_unique = len(unique_records)

    for count, bug in enumerate(unique_records):

        status.write(
            f"Analyzing unique bug {count + 1}/{total_unique}"
        )

        try:

            ai_result = analyze_bug(bug)

        except Exception as error:

            ai_result = {
                "ai_severity": "Unclassified",
                "justification": f"AI analysis failed: {error}",
                "developer_summary": "AI analysis could not be completed."
            }

        final_records.append({
            **bug,
            **ai_result
        })

        progress.progress(
            0.5 + (
                (count + 1) / max(total_unique, 1)
            ) * 0.5
        )

    status.success("AI analysis completed!")
    progress.empty()

    return (
        pair_results,
        duplicate_groups,
        pd.DataFrame(final_records)
    )


# --------------------------------------------------
# STREAMLIT USER INTERFACE
# --------------------------------------------------

st.title("🐞 AI Bug Report Analyzer")

st.write(
    "Upload bug reports, identify duplicate issues, "
    "classify severity, and generate developer-ready summaries."
)

st.divider()

# CSV Upload
st.subheader("1. Upload Bug Reports")

uploaded_file = st.file_uploader(
    "Upload your bug_reports.csv file",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        valid, message = validate_csv(df)

        if not valid:

            st.error(message)
            st.stop()

        # Remove completely empty rows
        df = df.dropna(how="all").copy()

        # Ensure text fields can be processed safely
        for column in REQUIRED_COLUMNS:
            df[column] = df[column].fillna("").astype(str).str.strip()

        st.success(message)

        if (df["bug_id"] == "").any():
            st.error("Some records have an empty bug_id.")
            st.stop()

        if (df["module"] == "").any():
            st.error("Some records have an empty module.")
            st.stop()

        if (df["title"] == "").any():
            st.error("Some records have an empty title.")
            st.stop()

        st.subheader("2. Dataset Preview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Bug Reports", len(df))
        col2.metric("Modules", df["module"].nunique())
        col3.metric("Unique Bug IDs", df["bug_id"].nunique())

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        # Duplicate threshold
        st.divider()

        st.subheader("3. Duplicate Detection Settings")

        threshold = st.slider(
            "Title similarity threshold (%)",
            min_value=50,
            max_value=100,
            value=75,
            step=5
        )

        st.caption(
            "Higher threshold means only more similar titles "
            "are selected for AI confirmation."
        )

        if st.button(
            "🚀 Run AI Bug Analysis",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner("Analyzing bug reports..."):

                    (
                        pair_results,
                        duplicate_groups,
                        final_df
                    ) = run_analysis(df, threshold / 100)

                st.session_state["pair_results"] = pair_results
                st.session_state["duplicate_groups"] = duplicate_groups
                st.session_state["final_df"] = final_df

                st.session_state["analysis_complete"] = True

            except Exception as error:

                st.error(f"Analysis failed: {error}")

        # --------------------------------------------------
        # RESULTS
        # --------------------------------------------------

        if st.session_state.get("analysis_complete", False):

            final_df = st.session_state["final_df"]

            pair_results = st.session_state["pair_results"]

            duplicate_groups = st.session_state["duplicate_groups"]

            st.divider()

            st.subheader("4. Analysis Overview")

            duplicate_count = sum(
                1 for pair in pair_results
                if pair["is_duplicate"]
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Candidate Pairs",
                len(pair_results)
            )

            col2.metric(
                "Confirmed Duplicate Pairs",
                duplicate_count
            )

            col3.metric(
                "Unique Bugs",
                len(final_df)
            )

            # --------------------------------------------------
            # DUPLICATE GROUPS
            # --------------------------------------------------

            st.subheader("5. Duplicate Groups")

            if duplicate_groups:

                for number, group in enumerate(
                    duplicate_groups,
                    start=1
                ):

                    with st.expander(
                        f"Duplicate Group {number} - {len(group)} reports"
                    ):

                        group_df = df.loc[group]

                        st.dataframe(
                            group_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        group_ids = set(
                            group_df["bug_id"].astype(str)
                        )

                        reasons = [
                            pair["reason"]
                            for pair in pair_results
                            if pair["is_duplicate"]
                            and pair["bug_id_1"] in group_ids
                            and pair["bug_id_2"] in group_ids
                        ]

                        for reason in reasons:
                            st.write("**AI Reason:**", reason)

            else:

                st.info("No confirmed duplicate groups found.")

            # --------------------------------------------------
            # ALL CANDIDATE PAIRS
            # --------------------------------------------------

            st.subheader("6. AI Duplicate Verification")

            if pair_results:

                pair_df = pd.DataFrame(pair_results)

                display_pairs = pair_df[[
                    "bug_id_1",
                    "bug_id_2",
                    "module",
                    "similarity",
                    "is_duplicate",
                    "reason"
                ]].copy()

                display_pairs["AI Result"] = (
                    display_pairs["is_duplicate"].map({
                        True: "Duplicate",
                        False: "Not Duplicate"
                    })
                )

                st.dataframe(
                    display_pairs.drop(
                        columns=["is_duplicate"]
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No candidate duplicate pairs were found."
                )

            # --------------------------------------------------
            # SEVERITY CLASSIFICATION
            # --------------------------------------------------

            st.subheader("7. AI Severity Classification")

            severity_counts = (
                final_df["ai_severity"]
                .value_counts()
            )

            severity_cols = st.columns(4)

            for col, severity in zip(
                severity_cols,
                ["Critical", "High", "Medium", "Low"]
            ):

                col.metric(
                    severity,
                    int(severity_counts.get(severity, 0))
                )

            # --------------------------------------------------
            # PRIORITISED UNIQUE BUG TABLE
            # --------------------------------------------------

            st.subheader("8. Prioritised Unique Bug List")

            final_df["_priority"] = (
                final_df["ai_severity"]
                .map(SEVERITY_ORDER)
                .fillna(99)
            )

            final_df = final_df.sort_values(
                by=["_priority", "reported_on"],
                ascending=[True, True]
            ).drop(columns=["_priority"])

            st.dataframe(
                final_df[[
                    "bug_id",
                    "module",
                    "title",
                    "reporter_severity",
                    "ai_severity",
                    "justification",
                    "duplicate_count"
                ]],
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------------------
            # DEVELOPER-READY SUMMARIES
            # --------------------------------------------------

            st.subheader("9. Developer-Ready Bug Summaries")

            for _, bug in final_df.iterrows():

                with st.expander(
                    f"{bug['bug_id']} - {bug['title']} "
                    f"({bug['ai_severity']})"
                ):

                    st.write("**Module:**", bug["module"])

                    st.write(
                        "**AI Severity:**",
                        bug["ai_severity"]
                    )

                    st.write(
                        "**Severity Justification:**",
                        bug["justification"]
                    )

                    st.write(
                        "**Developer Summary:**",
                        bug["developer_summary"]
                    )

                    st.write(
                        "**Merged Bug IDs:**",
                        bug["merged_bug_ids"]
                    )

            # --------------------------------------------------
            # DOWNLOAD CLEANED CSV
            # --------------------------------------------------

            st.divider()

            st.subheader("10. Download Cleaned Bug List")

            download_df = final_df.copy()

            csv_data = download_df.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="⬇ Download Cleaned Bug List",
                data=csv_data,
                file_name="cleaned_bug_reports.csv",
                mime="text/csv",
                use_container_width=True
            )

    except pd.errors.EmptyDataError:

        st.error("The uploaded CSV file is empty.")

    except Exception as error:

        st.error(f"Unable to read CSV file: {error}")

else:

    st.info(
        "Please upload a CSV file to start bug report analysis."
    )
