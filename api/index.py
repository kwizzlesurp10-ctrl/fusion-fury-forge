# Vercel serverless: thin landing only. Full app (Gradio) exceeds Lambda 500MB.
# Run locally: python main.py → http://localhost:7860

async def app(scope, receive, send):
    if scope.get("type") != "http":
        return
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Fusion Fury Forge</title></head><body style='font-family:sans-serif;max-width:42rem;margin:3rem auto;padding:1rem;'>"
        "<h1>⚡ Fusion Fury Forge</h1>"
        "<p>This is a thin deployment. The full Gradio app is too large for serverless (500MB limit).</p>"
        "<p><strong>Run locally:</strong> <code>python main.py</code> → <a href='http://localhost:7860'>http://localhost:7860</a></p>"
        "<p>Or deploy the full app to <a href='https://huggingface.co/spaces'>Hugging Face Spaces</a>, Railway, or Modal.</p>"
        "</body></html>"
    )
    body = html.encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [[b"content-type", b"text/html; charset=utf-8"]],
        }
    )
    await send({"type": "http.response.body", "body": body})
