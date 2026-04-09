"""
REST API Practice — FastAPI CRUD Example
Resource: Books

Endpoints:
  GET    /books          → list all books
  GET    /books/{id}     → get a single book
  POST   /books          → create a new book
  PUT    /books/{id}     → replace a book
  PATCH  /books/{id}     → partially update a book
  DELETE /books/{id}     → delete a book

Run with:
  uvicorn main:app --reload

Then open:
  http://127.0.0.1:8000/docs   ← interactive Swagger UI
  http://127.0.0.1:8000/redoc  ← ReDoc UI
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Books API", version="1.0.0")

# ── In-memory "database" ────────────────────────────────────────────────────
books: dict[int, dict] = {
    1: {"id": 1, "title": "The Pragmatic Programmer", "author": "Hunt & Thomas", "year": 1999},
    2: {"id": 2, "title": "Clean Code",               "author": "Robert C. Martin", "year": 2008},
    3: {"id": 3, "title": "Design Patterns",           "author": "Gang of Four",     "year": 1994},
}
next_id = 4


# ── Pydantic schemas ────────────────────────────────────────────────────────
class BookCreate(BaseModel):
    title: str
    author: str
    year: int


class BookUpdate(BaseModel):
    title: Optional[str] = None
    author: Optional[str] = None
    year: Optional[int] = None


class Book(BookCreate):
    id: int


# ── Routes ──────────────────────────────────────────────────────────────────

@app.get("/books", response_model=list[Book], tags=["Books"])
def list_books():
    """Return all books."""
    return list(books.values())


@app.get("/books/{book_id}", response_model=Book, tags=["Books"])
def get_book(book_id: int):
    """Return a single book by ID."""
    if book_id not in books:
        raise HTTPException(status_code=404, detail="Book not found")
    return books[book_id]


@app.post("/books", response_model=Book, status_code=201, tags=["Books"])
def create_book(payload: BookCreate):
    """Create a new book."""
    global next_id
    book = {"id": next_id, **payload.model_dump()}
    books[next_id] = book
    next_id += 1
    return book


@app.put("/books/{book_id}", response_model=Book, tags=["Books"])
def replace_book(book_id: int, payload: BookCreate):
    """Replace an existing book entirely (all fields required)."""
    if book_id not in books:
        raise HTTPException(status_code=404, detail="Book not found")
    books[book_id] = {"id": book_id, **payload.model_dump()}
    return books[book_id]


@app.patch("/books/{book_id}", response_model=Book, tags=["Books"])
def update_book(book_id: int, payload: BookUpdate):
    """Partially update a book (only send the fields you want to change)."""
    if book_id not in books:
        raise HTTPException(status_code=404, detail="Book not found")
    for field, value in payload.model_dump(exclude_unset=True).items():
        books[book_id][field] = value
    return books[book_id]


@app.delete("/books/{book_id}", status_code=204, tags=["Books"])
def delete_book(book_id: int):
    """Delete a book by ID."""
    if book_id not in books:
        raise HTTPException(status_code=404, detail="Book not found")
    del books[book_id]
