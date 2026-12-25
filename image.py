import io
from pathlib import Path

import pymupdf
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from model import Chunk, Photo
from rag import embedder

PHOTO_DIR = Path("photos")
PHOTO_DIR.mkdir(exist_ok=True)


def get_photos(data):
    # Take every photo out of the PDF, with its page number
    photos, seen = [], set()
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, start=1):
            for image in page.get_image_info(hashes=True):
                area = pymupdf.Rect(image["bbox"]) & page.rect
                if area.width < 80 or area.height < 80 or image["digest"] in seen:
                    continue                            # skip icons and repeated photos
                seen.add(image["digest"])
                picture = page.get_pixmap(dpi=150, clip=area).tobytes("png")
                photos.append((number, Image.open(io.BytesIO(picture)).convert("RGB")))
    return photos


def delete_photos(db, file_name):
    # Remove the saved photos of one file, and their rows
    rows = db.query(Photo).filter(Photo.file_name == file_name)
    for row in rows:
        Path(row.path).unlink(missing_ok=True)
    rows.delete()


def describe_photos(photos):
    # Write a short caption for each photo with BLIP; it leaves the memory when this function ends
    name = "Salesforce/blip-image-captioning-base"
    processor = BlipProcessor.from_pretrained(name)
    model = BlipForConditionalGeneration.from_pretrained(name)
    captions = []
    for photo in photos:
        output = model.generate(**processor(images=photo, return_tensors="pt"), max_new_tokens=30)
        captions.append(processor.decode(output[0], skip_special_tokens=True))
    return captions


def set_up_photos(db, data, file_name):
    # Save each photo in the photos folder, and its caption as a normal text chunk
    delete_photos(db, file_name)
    photos = get_photos(data) if file_name.lower().endswith(".pdf") else []
    if not photos:
        return 0
    captions = describe_photos([photo for _, photo in photos])
    texts = [f"Photo on page {page}: {caption}" for (page, _), caption in zip(photos, captions)]
    vectors = embedder.encode(texts)                    # 384 numbers, the same as all other text
    for n, ((page, photo), text, vector) in enumerate(zip(photos, texts, vectors), start=1):
        path = PHOTO_DIR / f"{file_name}_{n}.jpg"
        photo.save(path)
        db.add(Photo(file_name=file_name, page=page, path=str(path)))
        db.add(Chunk(file_name=file_name, chunk_index=999 + n, text=text, embedding=vector))
    return len(photos)


def find_photos(db, chunks, min_score=0.2):
    # When a search result is a caption, return the photo it describes; weak matches are skipped
    photos = []
    for c in chunks:
        if c["text"].startswith("Photo on page") and c["score"] >= min_score:
            row = db.query(Chunk).filter(Chunk.file_name == c["file"], Chunk.text == c["text"]).first()
            path = str(PHOTO_DIR / f"{c['file']}_{row.chunk_index - 999}.jpg")      # caption 1000 is photo 1
            photo = db.query(Photo).filter(Photo.path == path).first()
            if photo:
                photos.append({"file": c["file"], "page": photo.page, "path": path, "score": c["score"]})
    return photos