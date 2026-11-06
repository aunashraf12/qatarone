"""QatarOne prototype: Gradio UI for verified Qatar service navigation."""
import gradio as gr
from agent import process_message
from workflows import new_state

CUSTOM_CSS = """
.gradio-container {max-width: 1260px !important;}
#hero {padding: 18px 22px; border-radius: 18px; background: linear-gradient(110deg,#13233b,#284875); color: white;}
#hero h1 {color:white !important; margin-bottom: 0px;}
#hero p {color:#e1e8f2 !important;}
"""


def respond(message, history, state, checked):
    history = history or []
    state = state or new_state()
    checked = checked or []
    if not message or not message.strip():
        return history, state, gr.update(), gr.update(), "", ""
    answer, plan, titles, next_state, status = process_message(message, state)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    current_checks = [value for value in checked if value in titles]
    if status == "live":
        mode = "🟢 Live Hugging Face inference connected. Procedures are checked against curated agency records."
    elif status == "error":
        mode = "🟠 HF inference unavailable — showing rule-based preview. Check model availability and Space secrets."
    else:
        mode = "⚪ Development preview — set HF_TOKEN to enable Hugging Face AI inference."
    return history, next_state, gr.update(value=plan), gr.update(choices=titles, value=current_checks), "", mode


def reset():
    return [], new_state(), "### Your action plan\n\nDescribe your situation to begin.", gr.update(choices=[], value=[]), "", ""


with gr.Blocks(title="QatarOne | Qatar Government Services Copilot") as demo:
    gr.HTML('<div id="hero"><h1>🇶🇦 QatarOne</h1><p>Your unofficial AI guide to navigating Qatar government services — one life event at a time.</p></div>')
    gr.Markdown("**Prototype scope:** Moving home · PHCC health cards · PHCC health-center changes. No government login or transaction submission.")
    state = gr.State(new_state())
    with gr.Row():
        with gr.Column(scale=6):
            gr.Markdown("### Describe what you want to accomplish")
            chatbot = gr.Chatbot(label="Conversation", height=440)
            message = gr.Textbox(placeholder="Example: I'm moving to Lusail and renting a new apartment. What should I do?", show_label=False, lines=2)
            with gr.Row():
                send = gr.Button("Build my plan", variant="primary")
                clear = gr.Button("Start a new journey")
            mode = gr.Markdown("⚪ Development preview — set HF_TOKEN to enable Hugging Face AI inference.")
            gr.Examples(
                examples=[
                    "I'm moving into a rented apartment in Lusail. What services should I update?",
                    "I want to apply for a new PHCC health card.",
                    "I moved to another part of Doha and want to change my PHCC health center.",
                ],
                inputs=message,
            )
        with gr.Column(scale=5):
            plan = gr.Markdown("### Your action plan\n\nDescribe your situation to begin.")
            gr.Markdown("### Track progress")
            checkboxes = gr.CheckboxGroup(label="Mark steps you have completed", choices=[], value=[])
            gr.Markdown("*This tool is not affiliated with MOI, Kahramaa, PHCC or Hukoomi. It does not ask for identity numbers, passwords or OTPs. Do not upload sensitive documents.*")
    outputs = [chatbot, state, plan, checkboxes, message, mode]
    send.click(respond, inputs=[message, chatbot, state, checkboxes], outputs=outputs)
    message.submit(respond, inputs=[message, chatbot, state, checkboxes], outputs=outputs)
    clear.click(reset, outputs=outputs)

if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS)
