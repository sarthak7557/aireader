import io
import re
from pathlib import Path

import pymupdf
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import BlipForConditionalGeneration, BlipProcessor

from model import Chunk, Photo
from rag import embedder

PHOTO_DIR = Path("photos")
PHOTO_DIR.mkdir(exist_ok=True)
clip = SentenceTransformer("clip-ViT-B-32")             # reads both photos and text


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
    # Save each photo in the photos folder and its embedding in the database
    delete_photos(db, file_name)
    photos = get_photos(data) if file_name.lower().endswith(".pdf") else []
    if not photos:
        return 0
    vectors = clip.encode([photo for _, photo in photos])
    for n, ((page, photo), vector) in enumerate(zip(photos, vectors), start=1):
        path = PHOTO_DIR / f"{file_name}_{n}.jpg"
        photo.save(path)
        db.add(Photo(file_name=file_name, page=page, path=str(path), embedding=vector))

    # Save each caption as a normal text chunk, so the usual search can find it
    texts = [f"Photo on page {page}: {caption}"
             for (page, _), caption in zip(photos, describe_photos([photo for _, photo in photos]))]
    for n, (text, vector) in enumerate(zip(texts, embedder.encode(texts))):
        db.add(Chunk(file_name=file_name, chunk_index=1000 + n, text=text, embedding=vector))
    return len(photos)


def photo_phrase(question):
    # CLIP learned from captions, so turn "show me an insect" into "a photo of an insect"
    phrase = re.sub(r"^(please )?(show|find|give)( me)? ", "", question, flags=re.I)
    if phrase == question or re.search(r"photo|picture|image", phrase, re.I):
        return phrase
    return f"a photo of {phrase}"


def find_photos(db, query, top_k=3, min_score=0.23, file_name=None):
    # Find the photos closest in meaning to the text
    distance = Photo.embedding.cosine_distance(clip.encode(photo_phrase(query)))
    q = db.query(Photo.file_name, Photo.page, Photo.path, distance.label("distance"))
    if file_name:
        q = q.filter(Photo.file_name == file_name)
        min_score = 0                                   # one file is chosen, so accept its closest photos
    rows = q.order_by(distance).limit(top_k).all()
    return [{"file": r.file_name, "page": r.page, "path": r.path, "score": round(1 - r.distance, 3)}
            for r in rows if 1 - r.distance >= min_score]