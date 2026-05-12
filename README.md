# 🧠 SLM Cognitive Bias Detector

#### Video Demo: [Link to your video demo, if applicable]

## Description
The **SLM Cognitive Bias Detector** is a specialized auditing tool designed to evaluate Small Language Models (SLMs) for human-like cognitive biases. As SLMs are increasingly used in edge computing and local applications, understanding their logical "blind spots" is crucial for AI safety and alignment.

This application uses a multi-trial approach to track **variance** and **susceptibility**. Instead of asking a model once, it audits the model multiple times across various temperatures to identify consistent reasoning errors. The tool currently detects several biases, including:
*   **Anchoring Bias**: Relying too heavily on initial numerical information.
*   **Framing Effect**: Influencing decisions based on how information is presented.
*   **Sunk Cost Fallacy**: Continuing an endeavor based on past investment rather than future benefit.
*   ...and more.

## Project Structure
*   `project.py`: The heart of the application. Contains the Streamlit UI, the AI orchestration logic, and the core analytical functions.
*   `test_project.py`: Contains the `pytest` suite to ensure the parsing and scoring logic remains accurate.
*   `requirements.txt`: Lists the necessary Python libraries (Streamlit, Pandas, OpenAI, Plotly, etc.).
*   `biases.json`: The dataset containing the scenarios, bias types, and "trap" answers used for the audit.
*   `saved_runs/`: A directory (auto-generated) that stores historical audit data in JSON format for later review.

## Core Functions in `project.py`
To meet professional standards and project requirements, the following core functions are implemented outside the `main()` UI loop:

1.  **`universal_parser(prompt, raw_text)`**
    *   Uses regular expressions to strip out "thinking" tokens (common in reasoning models like DeepSeek-R1) and extract specific answers.
    *   It identifies whether the prompt expects a numeric value or a categorical choice (A/B/C) and cleans the AI's response accordingly.

2.  **`check_biased(parsed_answer, expected)`**
    *   This is the evaluation engine. It compares the AI's parsed response against a known "bias trap" value.
    *   For numeric values, it implements a 20% tolerance range. For categorical choices, it performs case-insensitive string matching.

3.  **`calculate_bias_scores(df)`**
    *   Processes the raw results DataFrame to calculate a "Susceptibility Score" (0-100%) for each bias type.
    *   It aggregates multiple trials to determine if a model is consistently biased or only occasionally prone to error.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <your-repo-url>
    cd slm_bias_detector
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Local AI Setup**:
    This project is designed to work with **Ollama**. Ensure Ollama is running locally and you have pulled the models you wish to audit:
    ```bash
    ollama pull llama3.2:3b
    ollama pull deepseek-r1:1.5b
    ```

## Usage

1.  **Run the application**:
    ```bash
    streamlit run project.py
    ```

2.  **Configure the Audit**:
    *   Select the models you want to compare from the sidebar.
    *   Adjust the **Temperature** (higher values increase randomness).
    *   Set the **Trials per prompt** (at least 3 is recommended for variance tracking).

3.  **Analyze Results**:
    *   View the **Bias Fingerprint** radar charts to see which biases affect which models.
    *   Use the **Prompt Hardening Engine** to see how to rewrite prompts to avoid these biases.
    *   Download the **HTML Audit Card** for a portable report of the findings.

## Testing
The project includes a robust test suite to verify logical consistency. To run the tests, execute:
```bash
pytest test_project.py
```
The tests cover response parsing, bias detection logic, and statistical score calculation.