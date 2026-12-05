# Audio Notes

A Streamlit app that records voice notes, transcribes them with OpenAI
(`whisper-1`), and stores them in Qdrant for semantic search.

## Settings

The app reads three settings from environment variables:

| Name | Purpose |
|---|---|
| `OPENAI_API_KEY` | transcription and embeddings; when it is not set, the app asks for a key |
| `QDRANT_URL` | URL of the Qdrant cluster |
| `QDRANT_API_KEY` | API key of the Qdrant cluster |

Locally, put them in a `.env` file at the repository root. Git ignores it.

```
OPENAI_API_KEY="..."
QDRANT_URL="..."
QDRANT_API_KEY="..."
```

On Streamlit Community Cloud, add the same three lines under Settings,
Secrets, at the top level (not under a `[section]` header). Streamlit copies
top-level secrets into environment variables when the app starts, so reboot
the app after changing them.

## Run locally

Requires Python 3.11 or later, and `ffmpeg` on the `PATH` for the MP3 export.

```
pip install -r requirements.txt
streamlit run app.py
```

## Dependencies

`requirements.txt` pins each package to an exact version. To upgrade, change
a version, run the app, and record, transcribe, save and search a note before
merging.

## Qdrant keepalive

`.github/workflows/qdrant-keepalive.yml` asks the Qdrant cluster for its
collection list once a day, to keep the free tier cluster from being
suspended for inactivity. Qdrant does not define what counts as activity.
GitHub disables scheduled workflows in public repositories after 60 days
without repository activity; re-enable it from the Actions tab if that
happens.
