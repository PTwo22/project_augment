import os
from fastapi import FastAPI
from pydantic import BaseModel
from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://devuser:devpassword@localhost:5432/ar_nav",
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
app = FastAPI(title="AR Nav API")


class AnchorOut(BaseModel):
    id: int
    anchor_code: str
    floor_level: int
    longitude: float
    latitude: float

@app.get("/anchors", response_model=list[AnchorOut])
def get_anchors():
    query = text("""
        SELECT
            id,
            anchor_code,
            floor_level,
            ST_X(geom::geometry) AS longitude,
            ST_Y(geom::geometry) AS latitude
        FROM ar_anchors
        ORDER BY id;
    """)

    with engine.connect() as conn:
        rows = conn.execute(query).mappings().all()

    return [dict(row) for row in rows]