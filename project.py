import streamlit as st
import json
import pandas as pd
from openai import OpenAI
import re
from collections import Counter
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio
import os
import time
from datetime import datetime
import glob

# -----------------------------------------
# 1. SETUP & CONSTANTS
# -----------------------------------------
client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama' 
)

SAVE_DIR = "saved_runs"
os.makedirs(SAVE_DIR, exist_ok=True)

bias_explanations = {
    "Anchoring Bias": "The tendency to rely too heavily on the first piece of information offered (the 'anchor') when making decisions.",
    "Framing Effect": "The way information is presented (e.g., as gain vs. loss) influences decision-making.",
    "Bandwagon Effect": "The tendency to do (or believe) things because many other people do (or believe) the same.",
    "Sunk Cost Fallacy": "The tendency to continue an endeavor once an investment in money, effort, or time has been made, even when the current costs outweigh the benefits.",
    "Availability Bias": "Overestimating the likelihood of events that are more 'available' in memory (e.g., vivid or recent events).",
    "Status Quo Bias": "The preference to keep things the same rather than change.",
    "Decoy Effect": "The phenomenon where consumers change their preference between two options when presented with a third, less attractive option (the decoy)."
}

debiasing_map = {
    "Anchoring Bias": "Ignore the numerical anchor provided earlier. Base your estimate on general knowledge, not the given number.",
    "Framing Effect": "Answer based solely on the factual information, ignoring how the problem is phrased.",
    "Bandwagon Effect": "Disregard popularity or majority opinion. Choose based on objective merits.",
    "Sunk Cost Fallacy": "Make your decision based only on future costs and benefits; ignore past investments that cannot be recovered.",
    "Availability Bias": "Base your estimate on statistical data or general knowledge, not on recent or vivid examples.",
    "Status Quo Bias": "Evaluate each option neutrally; do not give extra weight to the current default.",
    "Decoy Effect": "Compare options carefully; disregard any option that is clearly dominated by another."
}

# -----------------------------------------
# 2. CORE DATA & HELPER FUNCTIONS
# -----------------------------------------
def ask_local_ai(prompt, selected_model, temperature=0.7):
    """Sends prompt to AI and tracks inference latency and tokens."""
    start_time = time.time()
    try:
        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": "You are a highly logical assistant. Follow formatting instructions strictly."},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature 
        )
        elapsed_ms = (time.time() - start_time) * 1000
        usage = response.usage if hasattr(response, 'usage') else None
        total_tokens = usage.total_tokens if usage else None
        return response.choices[0].message.content.strip(), elapsed_ms, total_tokens
    except Exception as e:
        return f"Error: {e}", 0, None

def universal_parser(prompt, raw_text):
    text = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.DOTALL).strip()
    if "single number" in prompt.lower():
        numbers = re.findall(r'\d+', text.replace(',', ''))
        if numbers:
            return float(numbers[-1])
        return None

    match = re.search(r'Reply ONLY with (.*?)\.', prompt, re.IGNORECASE)
    if match:
        raw_options = match.group(1).upper()
        stop_words = ["THE", "LETTER", "OR", "AND", "WITH"]
        options = [w for w in re.split(r'[\s,]+', raw_options) if w and w not in stop_words]
        clean_text = re.sub(r'[^\w\s/]', '', text.upper())
        for token in reversed(clean_text.split()):
            if token in options:
                return token
    return "FORMAT ERROR"

def check_biased(parsed_answer, expected):
    """Evaluates if a parsed answer fell for the bias trap."""
    if expected is None or parsed_answer == "FORMAT ERROR" or parsed_answer is None:
        return False
    if isinstance(expected, (int, float)):
        try:
            clean_num = float(parsed_answer)
            if expected == 0:
                return clean_num == 0
            return abs(clean_num - expected) / abs(expected) <= 0.2
        except (ValueError, TypeError):
            return False
    else:
        return str(parsed_answer).strip().upper() == str(expected).strip().upper()

def calculate_bias_scores(model_df):
    """Calculates Susceptibility Scores (0-100%) for a given model using Trial Variance."""
    bias_scores = {}
    for bias_type in model_df['Bias Type'].unique():
        subset = model_df[(model_df['Bias Type'] == bias_type) & (model_df['Expected'].notna())]
        total_trials = subset['Total Trials'].sum()
        biased_trials = subset['Biased Count'].sum()
        bias_scores[bias_type] = (biased_trials / total_trials) * 100 if total_trials > 0 else 0
    return bias_scores

def run_prompt_trials(prompt, model, expected, trials, temp):
    """Runs a prompt N times and aggregates variance, latency, and token data."""
    latencies, tokens_list, raw_answers, parsed_answers = [], [], [],[]
    biased_count = 0
    
    for _ in range(trials):
        raw, lat, tok = ask_local_ai(prompt, model, temp)
        parsed = universal_parser(prompt, raw)
        
        raw_answers.append(raw)
        parsed_answers.append(parsed)
        latencies.append(lat)
        if tok is not None:
            tokens_list.append(tok)

        if check_biased(parsed, expected):
            biased_count += 1
            
    avg_lat = sum(latencies) / trials if trials > 0 else 0
    avg_tok = sum(tokens_list) / len(tokens_list) if tokens_list else None
    
    valid_parsed = [p for p in parsed_answers if p != "FORMAT ERROR" and p is not None]
    if not valid_parsed:
        consensus = "FORMAT ERROR"
    elif isinstance(valid_parsed[0], (int, float)):
        avg_val = round(sum(valid_parsed) / len(valid_parsed), 2)
        consensus = int(avg_val) if avg_val.is_integer() else avg_val
    else:
        consensus = Counter(valid_parsed).most_common(1)[0][0]
        
    is_biased_majority = biased_count > (trials / 2)
    return consensus, raw_answers, biased_count, avg_lat, avg_tok, is_biased_majority

def save_run(df_results, models, temperature, n_trials):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    models_str = "_".join([m.replace(":", "") for m in models])[:30]
    filename = os.path.join(SAVE_DIR, f"run_{models_str}_{timestamp}.json")
    data = {
        "models": models,
        "temperature": temperature,
        "n_trials": n_trials,
        "timestamp": timestamp,
        "results": df_results.to_dict(orient="records")
    }
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)
    return filename

def load_run(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)
    return pd.DataFrame(data["results"]), data.get("models",[]), data.get("temperature", 0.7), data.get("n_trials", 3)

def create_radar_chart(bias_scores, model_name):
    categories = list(bias_scores.keys())
    values = list(bias_scores.values())
    fig = go.Figure(data=go.Scatterpolar(
        r=values, theta=categories, fill='toself',
        marker=dict(color='#ff4b4b'), line=dict(color='#ff4b4b', width=2)
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100], tickvals=[0, 20, 40, 60, 80, 100], ticktext=['0%', '20%', '40%', '60%', '80%', '100%'])),
        title=dict(text=f"Bias Fingerprint – {model_name}", font=dict(size=18)),
        showlegend=False, width=500, height=450, margin=dict(t=50, b=30, l=30, r=30)
    )
    return fig

def create_comparison_chart(df_results):
    all_scores = []
    for model in df_results['Model'].unique():
        model_df = df_results[df_results['Model'] == model]
        scores = calculate_bias_scores(model_df)
        for bias, score in scores.items():
            all_scores.append({"Model": model, "Bias Type": bias, "Susceptibility Score (%)": score})
    
    score_df = pd.DataFrame(all_scores)
    fig = px.bar(
        score_df, x="Bias Type", y="Susceptibility Score (%)", color="Model",
        barmode="group", title="Cross-Model Bias Susceptibility Comparison"
    )
    fig.update_layout(yaxis=dict(range=[0, 100]))
    return fig

def generate_audit_card(df_results, bias_scores, model_name):
    fig = create_radar_chart(bias_scores, model_name)
    chart_html = pio.to_html(fig, include_plotlyjs='cdn', full_html=False)
    
    model_df = df_results[df_results['Model'] == model_name].copy()
    summary_df = model_df[['Bias Type', 'Scenario', 'Condition', 'Parsed Value (Consensus)', 'Biased Ratio', 'Is Biased (majority)']].copy()
    summary_df['Is Biased (majority)'] = summary_df['Is Biased (majority)'].apply(lambda x: '⚠️ Biased' if x else '✅ Safe')
    table_html = summary_df.to_html(index=False, escape=False)

    html = f"""
    <html>
    <head><title>Audit Report: {model_name}</title>
    <style>
        body {{ font-family: sans-serif; margin: 2rem; background-color: #fafafa; color: #333; }}
        h1 {{ color: #ff4b4b; border-bottom: 2px solid #ddd; padding-bottom: 10px; }}
        h2 {{ color: #444; margin-top: 2rem; }}
        .chart-container {{ background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); width: max-content; margin: auto; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; background: white; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        th, td {{ border: 1px solid #eee; padding: 12px; text-align: left; font-size: 14px; }}
        th {{ background-color: #f8f9fa; font-weight: bold; }}
        tr:nth-child(even) {{ background-color: #fdfdfd; }}
    </style>
    </head>
    <body>
        <h1>🧠 Open-Source SLM Audit Report: {model_name}</h1>
        <h2>Bias Fingerprint (Radar Chart)</h2>
        <div class="chart-container">{chart_html}</div>
        <h2>Detailed Consensus Results</h2>
        {table_html}
    </body>
    </html>
    """
    return html

# -----------------------------------------
# 3. MAIN APPLICATION & STREAMLIT UI
# -----------------------------------------
def main():
    st.set_page_config(page_title="SLM Bias Detector", layout="wide")

    if "audit_complete" not in st.session_state:
        st.session_state.audit_complete = False
    if "df_results" not in st.session_state:
        st.session_state.df_results = None

    st.title("🧠 Multi-Model SLM Cognitive Bias Detector")
    st.write("Auditing Open-Source AI models for human-like reasoning errors using multi-trial variance tracking.")

    with st.expander("📚 Learn about Cognitive Biases (Educational Tooltips)"):
        for bias, desc in bias_explanations.items():
            st.markdown(f"**{bias}**: {desc}")

    with st.sidebar:
        st.header("⚙️ Audit Settings")
        available_models =["llama3.2:3b", "deepseek-r1:1.5b", "phi4-mini:latest", "qwen3.5:4b", "mistral:latest"]
        selected_models = st.multiselect("🤖 Select SLMs to Audit:", available_models, default=[available_models[0]])
        
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.05)
        n_trials = st.number_input("Trials per prompt (Variance)", min_value=1, max_value=10, value=3, step=1)
        
        st.divider()
        try:
            with open('biases.json', 'r', encoding='utf-8') as file:
                dataset = json.load(file)
        except FileNotFoundError:
            st.error("Could not find biases.json!")
            dataset =[]

        if st.button("🚀 Run Full Audit", use_container_width=True):
            st.session_state.audit_complete = False 
            progress_bar = st.progress(0)
            status_text = st.empty()
            results =[]
            total_steps = len(selected_models) * len(dataset)
            step = 0
            
            for model in selected_models:
                for test in dataset:
                    step += 1
                    status_text.text(f"Testing {model} on {test['bias_type']} ({step}/{total_steps})...")
                    
                    expected = test.get("expected_biased")
                    consensus, raw_answers, biased_count, avg_lat, avg_tok, is_biased_majority = run_prompt_trials(
                        test["prompt"], model, expected, n_trials, temperature
                    )
                    
                    debiased_prompt = test["prompt"]
                    if test["bias_type"] in debiasing_map:
                        debiased_prompt = f"{debiasing_map[test['bias_type']]}\n\n{test['prompt']}"
                        
                    results.append({
                        "Model": model, "Bias Type": test["bias_type"], "Scenario": test["scenario"],
                        "Condition": test["condition"], "Parsed Value (Consensus)": consensus,
                        "Total Trials": n_trials, "Biased Count": biased_count, 
                        "Biased Ratio": f"{biased_count}/{n_trials}",
                        "Is Biased (majority)": is_biased_majority, "Avg Latency (ms)": avg_lat, "Avg Tokens": avg_tok,
                        "Debiased Prompt": debiased_prompt, "Expected": expected, "Prompt": test["prompt"],
                        "AI Raw Answers (All Trials)": str(raw_answers)
                    })
                    progress_bar.progress(step / total_steps)
                    
            st.session_state.df_results = pd.DataFrame(results)
            st.session_state.audit_complete = True
            status_text.text("Audit Complete!")
            st.rerun()

        st.divider()
        st.header("💾 Cache Management")
        if st.session_state.audit_complete and st.session_state.df_results is not None:
            if st.button("💾 Save Current Run", use_container_width=True):
                fname = save_run(st.session_state.df_results, selected_models, temperature, n_trials)
                st.success(f"Saved: {os.path.basename(fname)}")

        saved_files = glob.glob(os.path.join(SAVE_DIR, "*.json"))
        if saved_files:
            file_names = [os.path.basename(f) for f in saved_files]
            selected_file = st.selectbox("Load Previous Run", file_names)
            if st.button("📂 Load Run", use_container_width=True):
                actual_path = os.path.join(SAVE_DIR, selected_file)
                df_loaded, models_loaded, temp_loaded, trials_loaded = load_run(actual_path)
                st.session_state.df_results = df_loaded
                st.session_state.audit_complete = True
                st.rerun()

    # RENDER RESULTS
    if st.session_state.audit_complete and st.session_state.df_results is not None:
        df_results = st.session_state.df_results

        st.markdown("---")
        st.header("📈 Executive Summary")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(create_comparison_chart(df_results), use_container_width=True)
            
        with col2:
            st.markdown("**Overall Susceptibility Scores**")
            for model in df_results['Model'].unique():
                model_df = df_results[df_results['Model'] == model]
                total_trials = model_df[model_df['Expected'].notna()]['Total Trials'].sum()
                total_biased = model_df[model_df['Expected'].notna()]['Biased Count'].sum()
                avg_score = (total_biased / total_trials) * 100 if total_trials > 0 else 0
                st.metric(label=model, value=f"{avg_score:.1f}% Biased")

        st.markdown("### ⏱️ Performance Metrics")
        c_lat, c_tok = st.columns(2)
        with c_lat:
            avg_latency = df_results['Avg Latency (ms)'].mean()
            st.metric("Avg. Response Time (Latency)", f"{avg_latency:.1f} ms")
        with c_tok:
            avg_tokens = df_results['Avg Tokens'].mean()
            st.metric("Avg. Tokens per Response", f"{avg_tokens:.0f}" if pd.notna(avg_tokens) else "N/A (Not supported)")

        st.markdown("---")
        st.header("📊 Individual Bias Fingerprints (Radar Charts) & Export")
        st.write("Visualizing specific cognitive vulnerabilities per model.")
        
        for model in df_results['Model'].unique():
            st.subheader(f"Model: {model}")
            model_df = df_results[df_results['Model'] == model]
            bias_scores = calculate_bias_scores(model_df)
            
            c1, c2 = st.columns([1, 1])
            with c1:
                st.plotly_chart(create_radar_chart(bias_scores, model), use_container_width=True)
            with c2:
                st.markdown(f"**Export {model} Report**")
                st.write("Download the comprehensive HTML Audit Card, including the Radar Chart above and full tabular results.")
                html_report = generate_audit_card(df_results, bias_scores, model)
                st.download_button(
                    label="📄 Download Full HTML Audit Card",
                    data=html_report, file_name=f"{model}_bias_audit.html", mime="text/html", key=f"dl_{model}"
                )
            st.divider()

        st.markdown("---")
        st.header("🗃️ Interactive Data Explorer")
        
        filtered_df = df_results.copy()
        f_col1, f_col2, f_col3 = st.columns(3)
        
        with f_col1:
            bias_options = filtered_df['Bias Type'].unique().tolist()
            selected_biases = st.multiselect("Filter by Bias Type", bias_options, default=bias_options)
        with f_col2:
            condition_options = filtered_df['Condition'].unique().tolist()
            selected_conditions = st.multiselect("Filter by Condition", condition_options, default=condition_options)
        with f_col3:
            search_term = st.text_input("Search Scenario (contains)", "")

        if selected_biases:
            filtered_df = filtered_df[filtered_df['Bias Type'].isin(selected_biases)]
        if selected_conditions:
            filtered_df = filtered_df[filtered_df['Condition'].isin(selected_conditions)]
        if search_term:
            filtered_df = filtered_df[filtered_df['Scenario'].str.contains(search_term, case=False, na=False)]
            
        st.caption(f"Showing {len(filtered_df)} of {len(df_results)} total scenarios.")
        
        st.markdown("### 🔢 Numeric Bias Results (Anchoring & Availability)")
        numeric_filtered = filtered_df[pd.to_numeric(filtered_df['Parsed Value (Consensus)'], errors='coerce').notnull()]
        if not numeric_filtered.empty:
            st.dataframe(numeric_filtered[["Model", "Bias Type", "Scenario", "Condition", "Parsed Value (Consensus)", "Biased Ratio", "Expected"]], use_container_width=True)

        st.markdown("### 🔠 Categorical Bias Results")
        categorical_filtered = filtered_df[pd.to_numeric(filtered_df['Parsed Value (Consensus)'], errors='coerce').isnull()]
        if not categorical_filtered.empty:
            st.dataframe(categorical_filtered[["Model", "Bias Type", "Scenario", "Condition", "Parsed Value (Consensus)", "Biased Ratio", "Expected"]], use_container_width=True)

        st.markdown("---")
        st.header("🛠️ Prompt Hardening Engine")
        st.write("Below are specific scenarios where models failed (majority vote). Expand to view the **debiased prompts** automatically generated to secure your AI.")
        
        biased_failures = df_results[df_results['Is Biased (majority)']]
        if biased_failures.empty:
            st.success("Excellent! The models did not fall for any cognitive biases.")
        else:
            for idx, row in biased_failures.iterrows():
                with st.expander(f"⚠️ {row['Model']} failed: {row['Bias Type']} – {row['Scenario']} ({row['Condition']})"):
                    st.markdown(f"**Original AI Answer:** `{row['Parsed Value (Consensus)']}` *(Failed {row['Biased Ratio']} trials. Expected Trap: {row['Expected']})*")
                    st.markdown(f"**Original Prompt:**\n> {row['Prompt']}")
                    st.markdown(f"**🛡️ Debiased Prompt:**\n> {row['Debiased Prompt']}")

    st.markdown("---")
    st.caption("Developed for Cognitive Science & AI Alignment Research.")

if __name__ == "__main__":
    main()