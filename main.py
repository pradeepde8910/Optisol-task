import os
import gradio as gr
import requests
from typing import List, Tuple
from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings
from groq import Groq
import json
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet


# --- Configuration ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- Initialize Groq Client ---
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY environment variable is not set. Set it before running this application.")

client = Groq(api_key=GROQ_API_KEY)


# --- Qdrant Setup ---
class CombinedSearchRetriever:
    def __init__(self, collection_name="research_texts"):
        self.collection_name = collection_name
        # Use environment variables for credentials and endpoint so secrets are not checked in.
        self.qdrant_client = QdrantClient(
            url=os.getenv("QDRANT_URL", "https://13d222e5-2e5f-4866-aa63-c2143b7c38e7.europe-west3-0.gcp.cloud.qdrant.io:6333"),
            api_key=os.getenv("QDRANT_API_KEY")
        )
        self.text_embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def search_local(self, query_text, top_k=5):
        """Retrieve relevant documents from Qdrant."""
        query_vector = self.text_embedder.embed_query(query_text)
        results = self.qdrant_client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True
        )
        hits = [{
            "text": res.payload.get("text"),
            "source": res.payload.get("source"),
            "page": res.payload.get("page"),
            "score": res.score
        } for res in results]
        return hits

    def search_combined(self, query_text, top_k=5):
        """Currently returns only local results (web disabled)."""
        local_results = self.search_local(query_text, top_k)
        return {"local_results": local_results, "web_results": []}


retriever = CombinedSearchRetriever()


# --- LLaMA (Groq) Integration ---
def chat_with_llama(user_message: str, local_results: List[dict], history: List[Tuple[str, str]] = []) -> str:
    """Generate a professional report using Groq LLaMA-3.1-8B-Instant model, grounded on local Qdrant data."""
    local_text = "\n\n".join([f"[Local {i+1}] {r.get('text', '')}" for i, r in enumerate(local_results[:5])])

    system_prompt = (
        "You are a professional AI research assistant. Your goal is to create a clear, structured, and analytical "
        "report based solely on the provided local Qdrant documents.\n\n"
        "Guidelines:\n"
        "- Analyze the local documents deeply and extract key insights, facts, and patterns.\n"
        "- Organize your response into a well-structured professional report.\n"
        "- Maintain a formal and concise tone suitable for business or academic contexts.\n"
        "- Avoid speculation or repetition.\n"
        "- If data is insufficient, respond with 'Not available'.\n\n"
        "Expected Output Format:\n"
        "==============================\n"
        "📘 Executive Summary:\n"
        "Concise overview of findings.\n\n"
        "📂 Key Insights:\n"
        "Main ideas and data points.\n\n"
        "🧩 Analysis & Interpretation:\n"
        "Structured interpretation of the content.\n"
        "==============================\n\n"
        f"--- Local Qdrant Documents ---\n{local_text or 'No local data.'}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
    messages.append({"role": "user", "content": user_message})

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.3,
            max_tokens=1500
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error calling Groq LLM: {str(e)}"


# --- PDF Report Generator ---
def generate_pdf(report_text: str, query: str) -> str:
    """Generate a downloadable PDF report from LLaMA output."""
    filename = f"report_{query.replace(' ', '_')}.pdf"
    filepath = os.path.join(os.getcwd(), filename)
    doc = SimpleDocTemplate(filepath, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [Paragraph(f"<b>Generated Report for Query:</b> {query}", styles["Title"]), Spacer(1, 12)]

    for line in report_text.split("\n"):
        story.append(Paragraph(line, styles["Normal"]))
        story.append(Spacer(1, 6))

    doc.build(story)
    return filepath


# --- Chart Generator ---
def generate_score_chart(local_results):
    """Generate and save a bar chart of embedding similarity scores."""
    if not local_results:
        return None
    labels = [f"Doc {i+1}" for i in range(len(local_results))]
    scores = [res["score"] for res in local_results]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, scores)
    plt.title("Embedding Similarity Scores")
    plt.xlabel("Documents")
    plt.ylabel("Similarity Score")
    plt.tight_layout()

    chart_path = "embedding_scores.png"
    plt.savefig(chart_path)
    plt.close()
    return chart_path


# --- Main Search + Report Logic ---
def perform_search(query, top_k):
    if not query.strip():
        return "Please enter a query to search.", "", None, None

    results = retriever.search_combined(query, top_k=int(top_k))

    # --- Local Results Display ---
    local_md = ""
    for i, res in enumerate(results.get("local_results", []), start=1):
        text_preview = res.get("text", "")
        if len(text_preview) > 400:
            text_preview = text_preview[:400] + "..."
        local_md += (
            f"**Result {i}** (Score: {res['score']:.4f})\n"
            f"- Source: {res.get('source')}\n- Page: {res.get('page')}\n\n"
            f"{text_preview}\n---\n"
        )
    if not local_md:
        local_md = "No local results found."

    # --- Generate Report ---
    chat_response = chat_with_llama(query, results["local_results"])

    # --- Generate PDF & Chart ---
    pdf_path = generate_pdf(chat_response, query)
    chart_path = generate_score_chart(results["local_results"])

    return local_md, chat_response, pdf_path, chart_path

# --- Enhanced Gradio UI ---
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="cyan")) as demo:
    gr.Markdown(
        """
        <div style="text-align:center; padding: 20px;">
            <h1>📄 Qdrant-Powered Research Report Generator</h1>
            <h3>⚡ Powered by <b>Groq LLaMA 3.1</b> + <b>Qdrant Semantic Search</b></h3>
            <p style="color:gray; font-size: 15px;">
                Enter your research topic, retrieve contextually similar documents from Qdrant, 
                and generate a professional, structured report.
            </p>
        </div>
        """,
    )

    with gr.Row(equal_height=True):
        with gr.Column(scale=3):
            query_input = gr.Textbox(
                label="🔍 Research Query",
                placeholder="e.g. Impact of AI on healthcare industry...",
                lines=2,
                show_copy_button=True,
            )
            top_k_slider = gr.Slider(
                minimum=1, maximum=10, value=5, step=1,
                label="Number of Local Results (Top-K)",
                interactive=True,
            )
            submit_btn = gr.Button("🚀 Generate Report", variant="primary", scale=1)

            gr.Markdown(
                """
                <hr style="margin-top:15px;margin-bottom:10px">
                <p style="color:gray;font-size:13px;text-align:center;">
                Results include document insights, a detailed report, and similarity chart.
                </p>
                """
            )

        with gr.Column(scale=5):
            with gr.Tab("📚 Local Qdrant Search Results"):
                local_output = gr.Markdown(
                    value="No results yet.",
                    elem_id="local-results",
                    show_copy_button=True,
                )

            with gr.Tab("🧠 Generated Professional Report"):
                chat_output = gr.Markdown(
                    value="Report will appear here after generation.",
                    elem_id="llama-report",
                    show_copy_button=True,
                )

            with gr.Tab("📊 Charts & Downloads"):
                with gr.Row():
                    pdf_output = gr.File(label="📄 Download Report (PDF)", file_types=[".pdf"])
                    chart_output = gr.Image(label="📈 Embedding Similarity Chart", height=250)

    # --- Status & Interaction ---
    with gr.Row():
        status_text = gr.Markdown("💡 Ready to generate reports.", elem_id="status")

    # --- Event Handlers ---
    submit_btn.click(
        fn=perform_search,
        inputs=[query_input, top_k_slider],
        outputs=[local_output, chat_output, pdf_output, chart_output],
        show_progress=True,
    )

    # --- Footer ---
    gr.Markdown(
        """
        <div style="text-align:center; margin-top:25px; color:gray; font-size:13px;">
            Made with ❤️ using <b>Groq</b> + <b>Qdrant</b> + <b>Gradio</b>
        </div>
        """
    )

if __name__ == "__main__":
    demo.launch()
