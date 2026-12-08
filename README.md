# Airline Data Engineering & Analytics Platform

An end-to-end airline data engineering and business intelligence platform designed to automate data pipelines, transform operational data, maintain data quality, and generate actionable business insights.

---

## Project Overview

The Airline Data Engineering & Analytics Platform demonstrates how raw airline operational data can be transformed into structured, analytics-ready datasets using automated ETL/ELT pipelines, data warehousing, SQL transformations, and interactive dashboards.

The project focuses on analyzing airline operations, flight performance, airport activity, and flight delays to support data-driven business decisions.

## Project Objectives

- Build automated ETL/ELT data pipelines.
- Implement data ingestion and transformation workflows.
- Design structured data warehouse models.
- Perform data quality validation and reconciliation.
- Analyze airline operational performance.
- Develop interactive business intelligence dashboards.
- Explore predictive analytics for flight delays.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Database | DuckDB, Snowflake |
| Data Engineering | Apache Airflow |
| Data Transformation | dbt, SQL |
| Visualization | Streamlit, Power BI |
| Machine Learning | Scikit-learn |
| Containerization | Docker |
| Version Control | Git, GitHub |

## Project Architecture

The platform follows a modular data engineering architecture:

1. **Data Ingestion:** Collects and loads airline operational datasets.
2. **Data Processing:** Cleans and prepares raw data for analysis.
3. **Data Warehousing:** Stores structured data for analytical workloads.
4. **Data Transformation:** Uses SQL and dbt to create analytical models.
5. **Data Quality:** Performs validation and reconciliation checks.
6. **Orchestration:** Automates pipeline execution using Apache Airflow.
7. **Visualization:** Presents business insights through interactive dashboards.

## Key Modules

### 1. Data Engineering
- Automated data ingestion.
- ETL/ELT pipeline development.
- Data transformation and modelling.
- Pipeline orchestration.

### 2. Data Quality
- Missing value validation.
- Duplicate record detection.
- Data consistency checks.
- Source-to-target reconciliation.

### 3. Business Analytics
- Flight performance analysis.
- Airline-wise operational analysis.
- Airport activity analysis.
- Flight delay analysis.
- Route performance analysis.

### 4. Predictive Analytics
- Flight delay prediction.
- Exploratory data analysis.
- Model evaluation and performance analysis.

*Note: Features are implemented progressively. Only completed and tested functionality is considered part of the working project.*

## Project Structure

```text
airline-data-engineering-analytics/
│
├── airflow/
├── config/
├── dashboards/
├── data/
├── dbt/
├── docs/
├── ingestion/
├── ml/
├── orchestration/
├── quality/
├── scripts/
├── tests/
│
├── .gitignore
├── .env.example
├── docker-compose.yml
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10
- Git
- Visual Studio Code
- Docker Desktop (optional)

### Step 1: Clone the Repository

```bash
git clone https://github.com/swanandpande05/airline-data-engineering-analytics.git
```

### Step 2: Navigate to the Project Directory

```bash
cd airline-data-engineering-analytics
```

### Step 3: Create a Virtual Environment

```bash
py -3.10 -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
python -m pip install -r requirements.txt
```

### Step 6: Execute the Data Pipeline

```bash
python -m orchestration.run_pipeline
```

### Step 7: Launch the Streamlit Dashboard

```bash
python -m streamlit run dashboards/streamlit_app.py
```

Open the following URL in your browser:

http://localhost:8501

Refer to the project configuration and documentation for additional setup requirements.

## Future Enhancements

- Advanced airline revenue and profitability analytics.
- Real-time flight data ingestion.
- Enhanced Airflow pipeline monitoring.
- Automated data quality reporting.
- Flight delay forecasting using machine learning.
- AI-powered natural-language-to-SQL assistant.
- Automated business insight generation.
- Cloud data warehouse integration.

## Development and Attribution

This project builds upon the original MIT-licensed [Airline Data Platform](https://github.com/battina1999/airline-data-platform), originally developed by **Dhanush Battina**.

The original project is used as a foundation for learning, experimentation, and further development. Additional modifications, features, and implementations will be documented as development progresses.

## License

This project retains the original MIT License and copyright notice.

See the [LICENSE](LICENSE) file for details.

---

**Project Domain:** Data Engineering | Business Intelligence | Data Analytics | Machine Learning
