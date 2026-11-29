import argparse

from src.inference import MAX_UPLOAD, make_summarizer


def create_interface(label, summarize):
    import gradio as gr

    return gr.Interface(
        fn=summarize,
        inputs=[
            gr.Textbox(label="Article", lines=10),
            gr.File(label="Optional UTF-8 upload", file_types=[".txt", ".md"], type="filepath"),
            gr.Radio(["Short", "Medium", "Long"], value="Medium", label="Summary length"),
        ],
        outputs=gr.Textbox(label="Summary"),
        title="Experimental Text Summarizer",
        description=label,
        flagging_mode='never',
        analytics_enabled=False,
    )


def main():
    parser = argparse.ArgumentParser(description="Launch the text summarizer")
    parser.add_argument("--checkpoint", help="Path to a locally trained experimental checkpoint")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    args = parser.parse_args()
    label, summarize = make_summarizer(args.checkpoint)
    create_interface(label, summarize).launch(server_name="127.0.0.1", share=args.share, max_file_size=MAX_UPLOAD)


if __name__ == "__main__":
    main()
