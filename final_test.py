"""Final test of AI Reader with the real models. Start uvicorn first, then run: python final_test.py"""
import re
import sys
import time
from pathlib import Path

import httpx
import pymupdf

API = "http://127.0.0.1:8000"
WAIT = 65                                                # seconds to wait when Gemini is busy or limited
TEXT = (b"Zentrix employees get 17 paid leaves per year.\n\n"
        b"Zentrix interns get 2 paid leaves per month.")
FIRST = "How many paid leaves do Zentrix employees get per year?"
FOLLOW_UP = "and for interns?"

results, created = [], []


def check(name, passed, detail=""):
    # Print one result line and remember it for the summary
    results.append(passed)
    print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  ->  {detail}" if detail else ""), flush=True)
    return passed


def wait():
    print(f"      Gemini is busy or its limit is reached, waiting {WAIT} seconds...", flush=True)
    time.sleep(WAIT)


def upload(name, data):
    response = api.post("/upload/", files={"file": (name, data)})
    response.raise_for_status()
    doc = response.json()
    created.append(doc)
    return doc


def ask(question, history=(), **params):
    # Ask the chat route; return the answer as text, the found photos and any error
    for attempt in range(3):
        response = api.post("/chat/", params={"question": question, **params}, json=list(history))
        if response.status_code != 503 or attempt == 2:
            break
        wait()
    if response.is_error:
        return "", [], f"{response.status_code} {response.text[:200]}"
    data = response.json()
    answer = data["answer"]
    return " ".join(answer) if isinstance(answer, list) else answer, data.get("photos", []), ""


def has(number, word, text):
    return bool(re.search(rf"\b({number}|{word})\b", text, re.I))


def test_text_and_follow_up():
    print("\n1. Follow-up questions")
    doc = upload("final_test.txt", TEXT)
    answer, _, error = ask(FIRST, file_name=doc["filename"])
    check("first question (expect 17)", has(17, "seventeen", answer), error or answer)
    answer, _, error = ask(FOLLOW_UP, [f"user: {FIRST}", "assistant: 17 paid leaves"], file_name=doc["filename"])
    check("follow-up question (expect 2)", has(2, "two", answer), error or answer)


def test_photos():
    print("\n2. Photo answers")
    saved = sorted(Path("photos").glob("insect*.jpg"))
    if not saved:
        check("sample photo", False, "no insect photo in the photos folder; upload insect.pdf first")
        return
    pdf = pymupdf.open()
    pdf.new_page().insert_image(pymupdf.Rect(72, 72, 500, 500), stream=saved[0].read_bytes())
    doc = upload("final_test_photo.pdf", pdf.tobytes())
    check("photo is saved on upload", doc.get("photos") == 1, f"photos: {doc.get('photos')}")

    answer, photos, error = ask("tell me about the photo", file_name=doc["filename"])
    check("photo is found in its own file", len(photos) == 1, error)
    check("photo is described", bool(answer) and "could not find" not in answer.lower(), error or answer)

    answer, photos, error = ask("show me an insect")
    check("photo is found by words in all files", any("insect" in p["file"] or p["file"] == doc["filename"] for p in photos),
          error or f"scores: {[p['score'] for p in photos]}")


def test_chat_page():
    print("\n3. Chat page")
    from streamlit.testing.v1 import AppTest
    page = AppTest.from_file("ui.py", default_timeout=300).run()
    for question, number, word in ((FIRST, 17, "seventeen"), (FOLLOW_UP, 2, "two")):
        for attempt in range(3):
            page.chat_input[0].set_value(question).run()
            if attempt == 2 or "503" not in page.chat_message[-1].markdown[0].value:
                break
            wait()
        shown = page.chat_message[-1].markdown[0].value if len(page.chat_message) else ""
        error = page.exception[0].value if len(page.exception) else ""
        answer_only = shown.split("*Source")[0]
        check(f"page answers: {question}", not error and has(number, word, answer_only), error or answer_only.strip())


def test_list_and_delete():
    print("\n4. List and delete files")
    response = api.get("/files/")
    if not check("files are listed", response.is_success, f"{len(response.json())} files" if response.is_success else response.text[:200]):
        return
    ids = {f["id"] for f in response.json()}
    check("test files are in the list", all(d["id"] in ids for d in created))
    for doc in list(created):
        name = doc["filename"]
        check(f"delete {name}", api.delete(f"/files/{doc['id']}").is_success)
        left = api.get("/query/", params={"query": "leaves", "file_name": name}).json()["count"]
        check("  its chunks, photos and file are gone",
              left == 0 and not list(Path("photos").glob(f"{name}_*")) and not (Path("uploads") / name).exists())
        check("  deleting it again gives 404", api.delete(f"/files/{doc['id']}").status_code == 404)
        created.remove(doc)


api = httpx.Client(base_url=API, timeout=300)
try:
    paths = api.get("/openapi.json").json()["paths"]
except httpx.HTTPError:
    sys.exit("uvicorn is not running. Start it with: uvicorn app:app --reload")

for old in api.get("/files/").json():                    # remove files left by an earlier, stopped test
    if re.fullmatch(r"final_test(_photo)?(_\d+)?\.(txt|pdf)", old["filename"]):
        api.delete(f"/files/{old['id']}")
        print("removed old test file:", old["filename"], flush=True)

print("0. Code check", flush=True)
check("chat accepts history", "requestBody" in paths.get("/chat/", {}).get("post", {}), "apis/chat.py")
check("everything runs locally", "genai" not in Path("llm.py").read_text(), "llm.py")
check("page sends history", "json=history" in Path("ui.py").read_text(), "ui.py")
check("files route exists", "/files/{doc_id}" in paths, "apis/files.py")

for test in (test_text_and_follow_up, test_photos, test_chat_page, test_list_and_delete):
    try:
        test()
    except Exception as e:
        check(test.__name__, False, f"{type(e).__name__}: {e}")

for doc in created:                                      # clean up if a test stopped early
    api.delete(f"/files/{doc['id']}")
print(f"\n{sum(results)} of {len(results)} checks passed")