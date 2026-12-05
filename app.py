import os
from io import BytesIO
from uuid import NAMESPACE_OID, uuid5
import streamlit as st
from audiorecorder import audiorecorder  # type: ignore
from dotenv import load_dotenv
from hashlib import md5
from openai import AuthenticationError, OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams

# Locally the settings come from .env. On Streamlit Cloud, root-level secrets
# are exposed as environment variables, so one code path serves both.
load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIM = 3072
AUDIO_TRANSCRIBE_MODEL = "whisper-1"
QDRANT_COLLECTION_NAME = "notes"


def get_openai_client():
    return OpenAI(api_key=st.session_state["openai_api_key"])


def show_rejected_key_error():
    if os.getenv("OPENAI_API_KEY"):
        st.error("OpenAI rejected OPENAI_API_KEY. Update it in .env or in the app's Secrets.")
    else:
        st.error("OpenAI rejected the API key. Use 'Change API key' in the sidebar to enter another one.")


def transcribe_audio(audio_bytes):
    openai_client = get_openai_client()
    audio_file = BytesIO(audio_bytes)
    audio_file.name = "audio.mp3"
    transcript = openai_client.audio.transcriptions.create(
        file=audio_file,
        model=AUDIO_TRANSCRIBE_MODEL,
        response_format="verbose_json",
    )
    return transcript.text


@st.cache_resource
def get_qdrant_client():
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")

    if not url or not api_key:
        st.error("Missing Qdrant configuration! Set QDRANT_URL and QDRANT_API_KEY in .env or in the app's Secrets.")
        st.stop()

    return QdrantClient(url=url, api_key=api_key)


def assure_db_collection_exists():
    qdrant_client = get_qdrant_client()
    existing_collections = [c.name for c in qdrant_client.get_collections().collections]
    if QDRANT_COLLECTION_NAME not in existing_collections:
        qdrant_client.create_collection(
            collection_name=QDRANT_COLLECTION_NAME,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE,
            ),
        )


def get_embedding(text):
    openai_client = get_openai_client()
    result = openai_client.embeddings.create(
        input=[text],
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIM,
    )
    return result.data[0].embedding


def add_note_to_db(note_id, note_text):
    qdrant_client = get_qdrant_client()
    qdrant_client.upsert(
        collection_name=QDRANT_COLLECTION_NAME,
        points=[
            PointStruct(
                id=note_id,
                vector=get_embedding(text=note_text),
                payload={"text": note_text},
            )
        ],
    )


def has_text(point):
    return bool(point.payload and point.payload.get("text"))


def list_notes_from_db(query=None):
    qdrant_client = get_qdrant_client()
    if not query:
        notes = qdrant_client.scroll(
            collection_name=QDRANT_COLLECTION_NAME, limit=10
        )[0]
        return [
            {"text": n.payload["text"], "score": None} for n in notes if has_text(n)
        ]
    else:
        notes = qdrant_client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            query=get_embedding(text=query),
            limit=10,
        ).points
        return [
            {"text": n.payload["text"], "score": n.score} for n in notes if has_text(n)
        ]


st.set_page_config(page_title="Audio Notes", layout="centered")

if os.getenv("OPENAI_API_KEY"):
    st.session_state["openai_api_key"] = os.getenv("OPENAI_API_KEY")
else:
    if st.session_state.get("openai_api_key") and st.sidebar.button("Change API key"):
        st.session_state["openai_api_key"] = ""
    if not st.session_state.get("openai_api_key"):
        st.info("Add your OpenAI API key to use this application")
        st.session_state["openai_api_key"] = st.text_input("API Key", type="password")
        if st.session_state["openai_api_key"]:
            st.rerun()
        st.stop()

for key in ["note_audio_bytes_md5", "note_audio_bytes", "note_text", "note_audio_text"]:
    if key not in st.session_state:
        st.session_state[key] = None if "bytes" in key else ""
if "saved_note" not in st.session_state:
    st.session_state["saved_note"] = None

st.title("Audio Notes")
assure_db_collection_exists()

add_tab, search_tab = st.tabs(["Add note", "Search notes"])

with add_tab:
    note_audio = audiorecorder(
        start_prompt="Record note",
        stop_prompt="Stop recording",
    )
    if note_audio:
        audio = BytesIO()
        note_audio.export(audio, format="mp3")
        st.session_state["note_audio_bytes"] = audio.getvalue()
        current_md5 = md5(st.session_state["note_audio_bytes"]).hexdigest()
        if st.session_state["note_audio_bytes_md5"] != current_md5:
            st.session_state["note_audio_text"] = ""
            st.session_state["note_text"] = ""
            st.session_state["note_audio_bytes_md5"] = current_md5

        st.audio(st.session_state["note_audio_bytes"], format="audio/mp3")

        if st.button("Transcribe audio"):
            try:
                st.session_state["note_audio_text"] = transcribe_audio(
                    st.session_state["note_audio_bytes"]
                )
            except AuthenticationError:
                show_rejected_key_error()

        if st.session_state["note_audio_text"]:
            st.session_state["note_text"] = st.text_area(
                "Edit note", value=st.session_state["note_audio_text"]
            )

        if st.session_state["note_text"]:
            note_state = (current_md5, st.session_state["note_text"])
            if st.session_state["saved_note"] == note_state:
                st.caption("Note saved. Edit the text to update it.")
            elif st.button("Save note"):
                try:
                    # The ID comes from the recording, so saving it again, also
                    # after editing the text, updates the note instead of
                    # adding a duplicate or overwriting another note.
                    add_note_to_db(
                        note_id=str(uuid5(NAMESPACE_OID, current_md5)),
                        note_text=st.session_state["note_text"],
                    )
                except AuthenticationError:
                    show_rejected_key_error()
                else:
                    st.session_state["saved_note"] = note_state
                    st.toast("Note saved", icon=":material/check_circle:")

with search_tab:
    query = st.text_input("Search notes")
    if st.button("Search"):
        try:
            notes = list_notes_from_db(query)
        except AuthenticationError:
            show_rejected_key_error()
            notes = []
        for note in notes:
            with st.container(border=True):
                st.markdown(note["text"])
                if note["score"] is not None:
                    st.markdown(f':violet[{note["score"]:.3f}]')
