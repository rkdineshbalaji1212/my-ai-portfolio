import json
import os
from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq


load_dotenv()

REQUIRED_COLUMNS = {"role", "description"}
SKILL_ALIASES = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "machine-learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "react.js": "React",
    "reactjs": "React",
    "amazon web services": "AWS",
    "google cloud platform": "Google Cloud Platform",
}


def normalize_skill(name: str) -> str:
    cleaned = " ".join(name.strip().split())
    return SKILL_ALIASES.get(cleaned.casefold(), cleaned)


def extract_skills(client: Groq, model: str, description: str) -> list[dict[str, str]]:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract skills explicitly requested or described in the job description. "
                    'Return a JSON object with a "skills" property containing a JSON array. '
                    'Each array item must have "name" and "category" fields. '
                    'Category must be exactly "Technical" or "Soft". '
                    "Do not include duties, tools not stated as skills, or inferred requirements. "
                    "Return an empty skills array if none are present."
                ),
            },
            {"role": "user", "content": description},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Groq returned an empty response.")

    payload = json.loads(content)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("skills"), list):
        raise ValueError('Groq response must contain a "skills" array.')

    skills = []
    seen = set()
    for item in payload["skills"]:
        if not isinstance(item, Mapping):
            raise ValueError("A skill entry was not a JSON object.")
        name = item.get("name")
        category = item.get("category")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A skill entry has a missing or invalid name.")
        if category not in {"Technical", "Soft"}:
            raise ValueError(f'Invalid category for skill "{name}": {category!r}.')

        normalized_name = normalize_skill(name)
        key = (normalized_name.casefold(), category)
        if key not in seen:
            skills.append({"name": normalized_name, "category": category})
            seen.add(key)
    return skills


def create_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add your key to a .env file based on .env.example."
        )
    return Groq(api_key=api_key)


def prepare_upload(uploaded_file) -> pd.DataFrame | None:
    try:
        dataframe = pd.read_csv(BytesIO(uploaded_file.getvalue()))
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV is empty or has no header row.")
        return None
    except pd.errors.ParserError as error:
        st.error(f"Could not read this CSV. Check its rows and delimiters. Details: {error}")
        return None
    except UnicodeDecodeError:
        st.error("Could not read this file as UTF-8 CSV. Please save it as a UTF-8 encoded CSV.")
        return None

    dataframe.columns = [str(column).strip() for column in dataframe.columns]
    if dataframe.columns.duplicated().any():
        st.error("This CSV has duplicate column names. Please provide one column per field.")
        return None
    if dataframe.empty:
        st.error("The CSV has headers but no data rows.")
        return None

    missing_columns = sorted(REQUIRED_COLUMNS - set(dataframe.columns))
    if missing_columns:
        st.error(
            "This CSV is missing required column(s): "
            f"{', '.join(missing_columns)}. Required columns are `role` and `description`."
        )
        return None
    return dataframe


def call_role_summary(client: Groq, model: str, role: str, counts: pd.DataFrame) -> str:
    demand = counts[["skill", "category", "posting_count"]].to_dict(orient="records")
    response = client.chat.completions.create(
        model=model,
        temperature=0.3,
        messages=[
            {
                "role": "system",
                "content": (
                    "Write a concise skill-demand summary for a job seeker. "
                    "Use only the supplied role skill counts, distinguish technical and soft skills, "
                    "and explain that counts refer to uploaded postings."
                ),
            },
            {
                "role": "user",
                "content": f"Role: {role}\nSkill demand data: {json.dumps(demand)}",
            },
        ],
    )
    summary = response.choices[0].message.content
    if not summary or not summary.strip():
        raise ValueError("Groq returned an empty summary.")
    return summary.strip()


st.set_page_config(page_title="Job Skill Demand Explorer", page_icon="📊", layout="wide")
st.title("Job Skill Demand Explorer")
st.write(
    "Upload job postings to extract technical and soft skills, compare demand by role, "
    "and download the results."
)

uploaded_file = st.file_uploader("Upload job postings CSV", type=["csv"])
if uploaded_file is None:
    st.info("Upload a CSV with at least `role` and `description` columns to get started.")
    st.stop()

data = prepare_upload(uploaded_file)
if data is None:
    st.stop()

st.subheader("CSV preview")
st.dataframe(data.head(20), use_container_width=True)
st.caption(f"{len(data):,} posting(s) loaded.")
upload_id = sha256(uploaded_file.getvalue()).hexdigest()

valid_rows = data["role"].notna() & data["description"].notna()
valid_rows &= data["role"].astype(str).str.strip().ne("")
valid_rows &= data["description"].astype(str).str.strip().ne("")
invalid_count = int((~valid_rows).sum())
if invalid_count:
    st.warning(
        f"{invalid_count} row(s) have a blank role or description and will be skipped."
    )

if not valid_rows.any():
    st.error("No rows have both a role and a description. Please upload a completed CSV.")
    st.stop()

api_key_configured = bool(os.getenv("GROQ_API_KEY", "").strip())
if not api_key_configured:
    st.info("Set `GROQ_API_KEY` in your `.env` file to enable AI skill extraction and summaries.")

model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
if st.button("Extract skills with Groq", type="primary", disabled=not api_key_configured):
    try:
        client = create_client()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    results = []
    errors = []
    description_cache = {}
    progress = st.progress(0, text="Extracting skills...")
    rows_to_process = data.loc[valid_rows]
    total = len(rows_to_process)

    for completed, (index, row) in enumerate(rows_to_process.iterrows(), start=1):
        description = str(row["description"]).strip()
        try:
            if description not in description_cache:
                description_cache[description] = extract_skills(client, model, description)
            skills = description_cache[description]
            results.append(
                {
                    **row.to_dict(),
                    "extracted_skills": json.dumps(skills, ensure_ascii=False),
                    "extraction_status": "success",
                    "extraction_error": "",
                }
            )
        except (ValueError, json.JSONDecodeError) as error:
            errors.append(f"Row {index + 1}: {error}")
            results.append(
                {
                    **row.to_dict(),
                    "extracted_skills": None,
                    "extraction_status": "failed",
                    "extraction_error": str(error),
                }
            )
        except APIError as error:
            errors.append(f"Row {index + 1}: Groq request failed ({error}).")
            results.append(
                {
                    **row.to_dict(),
                    "extracted_skills": None,
                    "extraction_status": "failed",
                    "extraction_error": str(error),
                }
            )
        progress.progress(completed / total, text=f"Processed {completed} of {total} postings")

    st.session_state["skill_results"] = pd.DataFrame(results)
    st.session_state["skill_results_upload_id"] = upload_id
    st.session_state["skill_errors"] = errors
    st.session_state.pop("role_summary", None)
    st.session_state.pop("role_summary_role", None)

results = st.session_state.get("skill_results")
if results is None or st.session_state.get("skill_results_upload_id") != upload_id:
    st.stop()

errors = st.session_state.get("skill_errors", [])
if errors:
    st.warning(
        f"Skill extraction failed for {len(errors)} posting(s). Failed rows are marked in the table."
    )
    with st.expander("View extraction errors"):
        for error in errors:
            st.write(error)

successful = results[results["extraction_status"] == "success"].copy()
if successful.empty:
    st.error("No postings were successfully processed. Review the errors and try again.")
    st.stop()

skill_rows = []
for _, row in successful.iterrows():
    for skill in json.loads(row["extracted_skills"]):
        skill_rows.append(
            {
                "role": row["role"],
                "skill": skill["name"],
                "category": skill["category"],
                "posting": row.name,
            }
        )
skills_table = pd.DataFrame(
    skill_rows, columns=["role", "skill", "category", "posting"]
)

if skills_table.empty:
    st.subheader("Extracted-skills table")
    st.dataframe(skills_table, use_container_width=True)
    st.info("No skills were found in the successfully processed descriptions.")
else:
    st.subheader("Extracted-skills table")
    st.dataframe(skills_table, use_container_width=True)
    role_counts = (
        skills_table.drop_duplicates(["role", "skill", "posting"])
        .groupby(["role", "skill", "category"], as_index=False)
        .agg(posting_count=("posting", "count"))
    )
    roles = sorted(role_counts["role"].astype(str).unique())
    selected_role = st.selectbox("Select a role", roles)
    selected_counts = role_counts[role_counts["role"].astype(str) == selected_role]
    top_skills = selected_counts.sort_values(
        ["posting_count", "skill"], ascending=[False, True]
    ).head(10)

    st.subheader(f"Top skills for {selected_role}")
    chart_data = top_skills.set_index("skill")[["posting_count"]]
    st.bar_chart(chart_data, x_label="Skill", y_label="Number of postings")

    st.subheader("Skill-demand summary")
    if st.button("Write summary for this role"):
        st.session_state.pop("role_summary", None)
        st.session_state.pop("role_summary_role", None)
        try:
            st.session_state["role_summary"] = call_role_summary(
                create_client(), model, selected_role, selected_counts
            )
            st.session_state["role_summary_role"] = selected_role
        except (APIError, ValueError) as error:
            st.error(f"Could not generate the role summary: {error}")
    if st.session_state.get("role_summary_role") == selected_role:
        st.write(st.session_state["role_summary"])

st.subheader("Extraction results by posting")
st.dataframe(results, use_container_width=True)

st.subheader("Download")
st.download_button(
    "Download extracted skills as CSV",
    data=results.to_csv(index=False).encode("utf-8-sig"),
    file_name="extracted_job_skills.csv",
    mime="text/csv",
)
