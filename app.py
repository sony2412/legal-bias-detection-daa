"""
app.py -- Streamlit UI for Legal Bias & Reasoning Flaw Detection.
Wraps the NLI pipeline (main.py) and the hand-written DAA toolkit (daa/, daa_analysis.py).

Demo-safe features:
  * results are cached per (file, top_k): re-uploading the same file costs nothing
  * every live analysis is also saved to samples/, so "Saved sample" mode can show it instantly
    (no model, no waiting) -- use this in the viva
"""
import hashlib
import html
import os
import pickle
import time
from tempfile import NamedTemporaryFile

import altair as alt
import pandas as pd
import streamlit as st

from main import run_pipeline, CLAIM_LABELS

SAMPLE_DIR = "samples"

st.set_page_config(
    page_title="Legal Reasoning & Bias Detector",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# theme-neutral: text inherits from the active Streamlit theme, surfaces are translucent grey
INK, RULE, ACCENT = "inherit", "rgba(128,128,128,0.35)", "#2D6A8E"
SURFACE = "rgba(128,128,128,0.10)"
# verdict -> colour, in the order they appear in the verdict bar (most serious first)
VERDICTS = [
    ("Potentially Biased / Flawed",       "#B03A48"),
    ("Weakly Supported (Overconfident)",  "#D4662A"),
    ("Weakly Supported",                  "#C9820A"),
    ("Inconclusive",                      "#6A5C9A"),
    ("Well-Reasoned",                     "#2F7D5B"),
    ("Background / Evidence",             "#8796A8"),
]
LABEL_COLORS = dict(VERDICTS)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:wght@500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stCaption, button {{ font-family: 'IBM Plex Sans', system-ui, sans-serif; }}
h1, h2, h3, .serif {{ font-family: 'Source Serif 4', Georgia, serif !important; color: {INK}; letter-spacing: -0.01em; }}
.block-container {{ max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {RULE}; }}
[data-testid="stSidebar"] h1 {{ font-size: 1.35rem; }}

.hero h1 {{ font-size: 2.35rem; margin: 0 0 .25rem 0; line-height: 1.15; }}
.hero p  {{ opacity: .8; font-size: 1.02rem; margin: 0 0 1rem 0; max-width: 62ch; }}
.note    {{ border-left: 3px solid {ACCENT}; background: {SURFACE}; padding: .65rem .9rem;
            font-size: .9rem; border-radius: 0 6px 6px 0; max-width: 90ch; }}

.vbar {{ display: flex; height: 16px; border-radius: 8px; overflow: hidden; background: {SURFACE}; margin: .4rem 0 .9rem 0; }}
.vbar > div {{ height: 100%; }}
.legend {{ display: flex; flex-wrap: wrap; gap: .35rem 1.4rem; font-size: .88rem; }}
.legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: .4rem; }}
.legend b {{ font-weight: 600; }}

.stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; margin: 1.4rem 0 .6rem 0;
          border-top: 1px solid {RULE}; border-bottom: 1px solid {RULE}; }}
.stat  {{ padding: .9rem 1rem; border-right: 1px solid {RULE}; }}
.stat:last-child {{ border-right: none; }}
.stat .n {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 1.9rem; font-weight: 600; color: {INK}; line-height: 1.1; }}
.stat .l {{ font-size: .82rem; opacity: .75; margin-top: .15rem; }}

.flag {{ background: {SURFACE}; border: 1px solid {RULE}; border-left: 4px solid var(--c); border-radius: 6px;
         padding: .7rem .95rem; margin-bottom: .2rem; }}
.flag .top {{ display: flex; justify-content: space-between; gap: 1rem; font-size: .8rem; opacity: .85; margin-bottom: .25rem; }}
.flag .tag {{ color: var(--c); font-weight: 600; }}
.flag .txt {{ color: {INK}; font-size: .95rem; line-height: 1.5; }}

.algo {{ font-size: .86rem; background: {SURFACE}; border-radius: 6px; padding: .45rem .7rem; margin-bottom: .6rem; }}
.sect {{ margin: 1.6rem 0 .3rem 0; }}
button[data-baseweb="tab"] {{ font-size: 1rem; }}
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Legal Bias Detector")
    st.markdown("NLI claim verification plus a hand-written DAA toolkit, for finding reasoning risks in judgments "
                "and forensic reports.")
    st.divider()
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    saved = sorted(f for f in os.listdir(SAMPLE_DIR) if f.endswith(".pkl"))
    mode = st.radio("Source", ["Upload a document", "Saved sample (instant)"],
                    help="Saved samples are earlier analyses stored in the samples/ folder. No model is run.")
    top_k = st.slider("Evidence sentences per claim", min_value=1, max_value=8, value=3, step=1)
    st.divider()
    st.caption("Pipeline: pdf_parser → SentenceTransformer → zero-shot classifier → evidence retriever → "
               "NLI verifier → DAA analysis")

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>Legal Reasoning &amp; Bias Detector</h1>
  <p>Checks whether the claims in a judgment are backed by the evidence around them, and shows what the graph,
     flow and dynamic-programming analysis finds.</p>
</div>
<div class="note"><b>A prototype risk indicator, not a bias verdict.</b> Scores use untuned default weights, and on
our small AI-labelled test set the ranking is only modestly better than chance (ROC-AUC about 0.62).</div>
""", unsafe_allow_html=True)
st.write("")


def esc(x) -> str:
    return html.escape(str(x))


def algo_note(text):
    st.markdown(f"<div class='algo'><b>How it is computed.</b> {esc(text)}</div>", unsafe_allow_html=True)


def style_df(df: pd.DataFrame):
    tint = {k: v + "1A" for k, v in VERDICTS}                 # 10% alpha hex
    def highlight(row):
        return [f"background-color: {tint.get(row['Final_Label'], '')}"] * len(row)
    return df.style.apply(highlight, axis=1)


# ─── Analysis, cached ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, max_entries=8)
def analyze(file_bytes: bytes, suffix: str, top_k: int):
    """Run the whole pipeline once per (file content, top_k). Returns (df, daa_report, seconds)."""
    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        path = tmp.name
    t0 = time.perf_counter()
    try:
        df = run_pipeline(file_path=path, top_k=top_k, output_csv=None, verbose=False)
    finally:
        os.unlink(path)
    return df, df.attrs.get("daa"), round(time.perf_counter() - t0, 1)


def save_sample(name: str, df: pd.DataFrame, daa):
    stem = os.path.splitext(os.path.basename(name))[0]
    with open(os.path.join(SAMPLE_DIR, stem + ".pkl"), "wb") as fh:
        pickle.dump((df, daa), fh)


def load_sample(fname: str):
    with open(os.path.join(SAMPLE_DIR, fname), "rb") as fh:
        df, daa = pickle.load(fh)
    return df, daa


# ─── Min-cut picture ──────────────────────────────────────────────────────────
def blinding_graph(daa, max_edges=40):
    """Graphviz DOT: red = sentences in the blinding set, blue = conclusions they were retrieved as evidence for."""
    b = daa["blinding"]
    cut = set(b["sentences"])
    edges = [(u, v) for u, v in daa.get("influence_edges", []) if u in cut][:max_edges]
    if not edges:
        return None
    sents = daa.get("sentences") or []

    def label(i):
        txt = " ".join(sents[i].split())[:40] if sents else str(i)
        return f"[{i}] {txt}".replace('"', "'")

    lines = ["digraph G { rankdir=LR; node [shape=box, style=filled, fontsize=10];"]
    seen = set()
    for u, v in edges:
        for i in (u, v):
            if i not in seen:
                seen.add(i)
                lines.append(f'n{i} [label="{label(i)}", fillcolor="{"#f5b7b1" if i in cut else "#aed6f1"}"];')
        lines.append(f"n{u} -> n{v};")
    lines.append("}")
    return "\n".join(lines)


# ─── Rendering ────────────────────────────────────────────────────────────────
def risk_col(df):
    return "Combined_Risk" if "Combined_Risk" in df.columns else "Bias_Risk_Score"


def verdict_bar(df):
    counts = df["Final_Label"].value_counts()
    total = max(int(counts.sum()), 1)
    segs, legend = [], []
    for name, colour in VERDICTS:
        n = int(counts.get(name, 0))
        if n:
            segs.append(f"<div style='width:{100 * n / total:.2f}%;background:{colour}' title='{esc(name)}: {n}'></div>")
            legend.append(f"<span><i style='background:{colour}'></i>{esc(name)} <b>{n}</b></span>")
    st.markdown(f"<div class='vbar'>{''.join(segs)}</div><div class='legend'>{''.join(legend)}</div>",
                unsafe_allow_html=True)


def risk_profile(df, daa):
    """Risk along the document (rolling mean) with the divide-and-conquer 'riskiest passage' shaded."""
    col = risk_col(df)
    prof = pd.DataFrame({"sentence": range(len(df)), "risk": df[col].astype(float).values})
    prof["smoothed"] = prof["risk"].rolling(15, center=True, min_periods=1).mean()
    line = alt.Chart(prof).mark_area(line={"color": ACCENT}, color=ACCENT, opacity=0.18).encode(
        x=alt.X("sentence:Q", title="Position in document (sentence number)"),
        y=alt.Y("smoothed:Q", title="Average risk (15-sentence window)", scale=alt.Scale(domain=[0, max(0.1, prof.smoothed.max() * 1.15)])),
    )
    layers = [line]
    if daa and daa.get("riskiest_passage"):
        rp = daa["riskiest_passage"]
        band = pd.DataFrame({"a": [rp["start"]], "b": [max(rp["end"], rp["start"] + 1)]})
        layers.append(alt.Chart(band).mark_rect(color="#B03A48", opacity=0.28).encode(x="a:Q", x2="b:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=210), use_container_width=True)
    if daa and daa.get("riskiest_passage"):
        st.caption("Red band: the riskiest passage found by the divide-and-conquer max-window algorithm.")


def flag_card(row, col, colour_label):
    colour = LABEL_COLORS.get(colour_label, "#8796A8")
    score = float(row[col])
    st.markdown(
        f"<div class='flag' style='--c:{colour}'>"
        f"<div class='top'><span class='tag'>{esc(colour_label)}</span><span>risk {score:.2f}</span></div>"
        f"<div class='txt'>{esc(' '.join(str(row['Sentence']).split()))}</div></div>",
        unsafe_allow_html=True,
    )
    with st.expander("Why it was flagged"):
        st.markdown(f"**NLI verdict:** {row['NLI_Verdict']} (score {row['NLI_Score']})")
        st.markdown(f"**Explanation:** {row['Explanation']}")
        ev = row.get("Retrieved_Evidence")
        if ev and ev != "N/A":
            st.markdown("**Evidence considered**")
            for chunk in str(ev).split(" | "):
                if chunk.strip():
                    st.caption(chunk.strip())


def render(df: pd.DataFrame, daa, source_name: str, seconds=None):
    col = risk_col(df)
    claims_df = df[df["Sentence_Type"].isin(CLAIM_LABELS)]
    flagged = df[df["Final_Label"].str.contains("Biased|Overconfident", na=False)]
    if "DAA_Note" in df.columns:                              # drop headers/addresses/denials, as the DAA stage does
        flagged = flagged[flagged["DAA_Note"].astype(str).str.startswith("-")]
    flagged = flagged.sort_values(col, ascending=False)
    daa_ms = sum((daa or {}).get("timings_ms", {}).values())
    took = f"{seconds:.0f} s" if seconds is not None else "-"

    tab_over, tab_flag, tab_sent, tab_algo = st.tabs(["Overview", "Flagged claims", "All sentences", "Algorithms"])

    with tab_over:
        st.markdown("### How the document reads")
        verdict_bar(df)
        st.markdown(
            f"<div class='stats'>"
            f"<div class='stat'><div class='n'>{len(df):,}</div><div class='l'>sentences analysed</div></div>"
            f"<div class='stat'><div class='n'>{len(claims_df):,}</div><div class='l'>claims checked against evidence</div></div>"
            f"<div class='stat'><div class='n'>{len(flagged):,}</div><div class='l'>flagged for review</div></div>"
            f"<div class='stat'><div class='n'>{daa_ms:,.0f} ms</div><div class='l'>DAA stages (whole run: {took})</div></div>"
            f"</div>", unsafe_allow_html=True)
        st.markdown("<div class='sect'></div>", unsafe_allow_html=True)
        st.markdown("### Where the risk sits")
        risk_profile(df, daa)

    with tab_flag:
        if flagged.empty:
            st.success("Nothing was flagged in this document.")
        else:
            st.markdown(f"### {len(flagged)} claims flagged, highest risk first")
            st.caption("Headers, addresses and witness denials are left out, as in the DAA analysis.")
            show = st.radio("Show", [10, 25, "All"], horizontal=True, index=0)
            for _, row in (flagged if show == "All" else flagged.head(int(show))).iterrows():
                flag_card(row, col, row["Final_Label"])

    with tab_sent:
        st.markdown("### Every sentence")
        options = [n for n, _ in VERDICTS]
        chosen = st.multiselect("Verdicts to show", options, default=[o for o in options if o != "Background / Evidence"])
        view = df[df["Final_Label"].isin(chosen)].copy()
        view["Retrieved_Evidence"] = view["Retrieved_Evidence"].str[:250]
        st.dataframe(
            style_df(view), use_container_width=True, height=520,
            column_config={
                "Sentence":              st.column_config.TextColumn("Sentence", width="large"),
                "Sentence_Type":         st.column_config.TextColumn("Type", width="medium"),
                "NLI_Verdict":           st.column_config.TextColumn("NLI verdict", width="medium"),
                "NLI_Score":             st.column_config.NumberColumn("NLI score", format="%.3f"),
                "Bias_Risk_Score":       st.column_config.NumberColumn("Bias risk", format="%.2f"),
                "Final_Label":           st.column_config.TextColumn("Verdict", width="medium"),
                "Explanation":           st.column_config.TextColumn("Explanation", width="large"),
                "Classifier_Confidence": st.column_config.NumberColumn("Classifier conf.", format="%.3f"),
                "Retrieved_Evidence":    st.column_config.TextColumn("Evidence used", width="large"),
            },
        )
        st.download_button(
            "Download CSV report",
            data=df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
            file_name=f"{source_name}_bias_report.csv", mime="text/csv",
        )

    with tab_algo:
        if daa:
            render_daa(daa)
        else:
            st.info("No DAA results are stored with this analysis.")


def render_daa(daa):
    st.markdown("### What the algorithms found")
    st.caption("Every algorithm below is implemented from scratch in daa/ and checked against brute force or networkx in tests/.")
    g, f, p = daa["graph"], daa["flow"], daa["review_plan"]
    sents = daa.get("sentences")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Support edges (graph)", g["support_edges"])
    m2.metric("Circular clusters (SCC)", len(g["circular_clusters"]))
    m3.metric("Contested claims (max-flow)", len(f["contested_claims"]))
    m4.metric("Review plan sentences (knapsack)", len(p["selected"]))

    b, rs = daa["blinding"], daa["reasoning"]
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Blinding set size (min-cut)", len(b["sentences"]))
    n2.metric("Contextual sentences", b["contextual"])
    n3.metric("Longest reasoning chain (DP)", rs["longest_chain_length"])
    n4.metric("Claims with no support", len(rs["unsupported_claims"]))

    with st.expander("Minimum blinding set — max-flow / min-cut", expanded=True):
        algo_note("node-splitting reduction, then Edmonds–Karp max-flow, O(V·E²). Max-flow = min-cut gives the "
                  "cheapest set of sentences whose removal separates emotive context from every conclusion.")
        st.write(f"Hide these **{len(b['sentences'])}** sentences from the examiner until conclusions are drafted: "
                 f"no emotive or over-certain context can then reach any of the {b['conclusions']} conclusions "
                 f"through the support graph.")
        dot = blinding_graph(daa)
        if dot:
            st.caption("Red = sentences in the blinding set. Blue = claims they were retrieved as evidence for.")
            st.graphviz_chart(dot, use_container_width=True)
        for i in b["sentences"][:10]:
            st.caption(f"• [{i}] {sents[i]}" if sents else f"• sentence {i}")

    with st.expander("Reasoning depth — SCC + topological order + DP on a DAG"):
        algo_note("Tarjan SCC collapses circular reasoning, Kahn topological order, then "
                  "depth[v] = 1 + max depth[u] over support edges u→v. All O(V+E).")
        st.write("Number of support steps behind each claim. Depth 0 means no supporting evidence.")
        if rs["depth_distribution"]:
            st.bar_chart(pd.Series(rs["depth_distribution"], name="claims").rename_axis("depth"))
        st.write(f"Longest chain: {' → '.join(map(str, rs['longest_chain'])) or 'none'}")
        if rs["circular_clusters"]:
            st.warning(f"Circular reasoning clusters (sentence ids): {rs['circular_clusters'][:5]}")

    with st.expander("Claim–evidence matching — network flow"):
        algo_note("bipartite matching as max-flow with capacity on evidence nodes. A claim left unmatched is "
                  "'contested': its evidence is already used by other claims.")
        st.write(f"{f['matched']} of {f['claims_with_support']} supported claims got their own evidence "
                 f"(each sentence may serve up to {f['evidence_capacity']} claims). "
                 f"Contested: {len(f['contested_claims'])}.")

    with st.expander("Riskiest passage — divide & conquer max-window"):
        algo_note("maximum-sum contiguous window over (risk − baseline) by divide and conquer, "
                  "T(n) = 2T(n/2) + O(n) = O(n log n).")
        rp = daa["riskiest_passage"]
        st.write(f"Sentences {rp['start']}–{rp['end']} (excess risk {rp['score']})")
        for s in rp["sentences"]:
            st.caption(f"• {s}")

    with st.expander("Reviewer plan — 0/1 knapsack within a word budget"):
        algo_note("0/1 knapsack by dynamic programming, O(n·W), compared with the fractional greedy upper bound.")
        st.write(f"Budget {p['budget_words']} words · used {p['words_used']} · "
                 f"value {p['dp_value']} (fractional upper bound {p['fractional_upper_bound']})")
        for txt in p["selected_text"]:
            st.caption(f"• {txt}")

    with st.expander("Bias types and suggested mitigations — greedy set cover"):
        algo_note("greedy set cover (pick the mitigation covering most uncovered bias types), "
                  "ln n-approximation; exact set cover is NP-hard.")
        st.write("**Detected:** " + (", ".join(daa["bias_types_detected"]) or "none"))
        for i, mit in enumerate(daa["mitigations"], 1):
            st.write(f"{i}. {mit}")

    with st.expander("Stage timings (ms) — for complexity discussion"):
        algo_note("the DAA stages take milliseconds; the NLI model takes minutes and dominates the running time.")
        st.json(daa["timings_ms"])


# ─── Main flow ────────────────────────────────────────────────────────────────
if mode.startswith("Saved"):
    if not saved:
        st.warning("No saved samples yet. Analyse a document once in Upload mode; it is saved to the samples/ folder.")
    else:
        pick = st.selectbox("Saved analysis", saved, format_func=lambda s: s[:-4])
        df, daa = load_sample(pick)
        render(df, daa, pick[:-4])
else:
    uploaded = st.file_uploader("📄 Upload a court judgment, order, or forensic report",
                                type=["pdf", "docx", "txt"])
    if uploaded:
        data = uploaded.getvalue()
        key = hashlib.md5(data).hexdigest() + str(top_k)
        suffix = "." + uploaded.name.rsplit(".", 1)[-1]
        try:
            with st.status("Analysing… the NLI model is the slow part", expanded=True) as status:
                st.write("A judgment of about 1,200 sentences usually takes 8–15 minutes on a laptop CPU "
                         "(about 2 minutes for 300 sentences). Repeat uploads of the same file are instant. "
                         "Progress bars are printed in the terminal.")
                df, daa, secs = analyze(data, suffix, top_k)
                status.update(label=f"Done in {secs:.0f} s", state="complete", expanded=False)
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            df = pd.DataFrame()
        if df.empty:
            st.error("No sentences could be extracted. Please check the document format.")
        else:
            if st.session_state.get("saved_key") != key:
                try:
                    save_sample(uploaded.name, df, daa)
                    st.session_state["saved_key"] = key
                except Exception:
                    pass
            render(df, daa, uploaded.name, secs)
    else:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#888;'>
            <div style='font-size:64px;'>⚖️</div>
            <h3>Upload a legal document to begin analysis</h3>
            <p>Supports PDF, DOCX, and TXT.<br/>
            For an instant demo, switch the sidebar to <b>Saved sample</b>.</p>
        </div>
        """, unsafe_allow_html=True)
