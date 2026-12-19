"""Gradio interface: ask a question in English or Arabic, get a cited answer and its sources."""
import gradio as gr
from rag import answer


def ask(question):
    r = answer(question)
    if r["refused"]:
        return r["answer"], "No sufficiently relevant source found."
    rows = "\n".join(
        f"[{i+1}] {s['title']} ({s['lang']}), similarity {s['score']} - {s['url']}"
        for i, s in enumerate(r["sources"])
    )
    flag = "" if r["citations_valid"] else "\n\nWarning: citations could not be verified."
    return r["answer"] + flag, rows


demo = gr.Interface(
    fn=ask,
    inputs=gr.Textbox(label="Question (English or Arabic)"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Sources and provenance")],
    title="Heritage Explorer: multilingual, source-grounded RAG",
    description="Answers come only from retrieved, cited sources. Out-of-scope questions are refused.",
    examples=[["Who led the first European sea voyage to India?"],
              ["من هو المستكشف الذي وصل إلى الهند عن طريق البحر؟"],
              ["What is the capital of Australia?"]],
)

if __name__ == "__main__":
    demo.launch()
