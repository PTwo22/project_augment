import os
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://devuser:devpassword@localhost:5432/ar_nav",
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
app = FastAPI(title="AR Nav API")


class AnchorCreate(BaseModel):
    """base anchor class"""
    # id: int
    anchor_code: str = Field(..., min_length=1, max_length=120)
    floor_level: int = 0
    longitude: float = Field(..., ge=-180.0, le=180.0)
    latitude: float = Field(..., ge=-90.0, le=90.0)

class AnchorOut(AnchorCreate):
    id: int

class NearbyAnchorOut(AnchorCreate):
    distance_m: float

@app.get("/health")
def health():
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))

    return {"status": "OK"}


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


@app.post("/anchors", response_model=AnchorOut, status_code=201) # successful request and new resource is created
def create_anchor(payload: AnchorCreate):
    query = text("""
        INSERT INTO ar_anchors (anchor_code, floor_level, geom)
        VALUES (
            :anchor_code,
            :floor_level,
            ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography
        )
        RETURNING
            id,
            anchor_code,
            floor_level,
            ST_X(geom::geometry) AS longitude,
            ST_Y(geom::geometry) AS latitude;
    """)

    try:
        with engine.begin() as conn:
            row = (
                conn.execute(
                    query,
                    {
                        "anchor_code": payload.anchor_code,
                        "floor_level": payload.floor_level,
                        "lon": payload.longitude,
                        "lat": payload.latitude,
                    },
                ).mappings().one()
            )
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"'{payload.anchor_code}' already exists"
        )
    return dict(row)


@app.get("/anchors/nearby", response_model=list[NearbyAnchorOut])
def get_nearby_anchors(
    longitude: float = Query(..., ge=-180.0, le=180.0),
    latitude: float = Query(..., ge=-90.0, le=90.0),
    radius_m: float = Query(50.0, gt=0.0, le=10000.0),
):
    query = text("""
        WITH origin AS (
            SELECT ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography AS pt
        )
        SELECT
            a.id,
            a.anchor_code,
            a.floor_level,
            ST_X(a.geom::geometry) AS longitude,
            ST_Y(a.geom::geometry) AS latitude,
            ST_Distance(a.geom, origin.pt) AS distance_m
        FROM ar_anchors a
        CROSS JOIN origin
        WHERE ST_DWithin(a.geom, origin.pt, :radius_m)
        ORDER BY distance_m ASC;
    """)
    with engine.connect() as conn:
        rows = (
            conn.execute(
                query,
                {
                    "lon": longitude,
                    "lat": latitude, 
                    "radius_m": radius_m
                },
            ).mappings().all()
        )
    return [dict(row) for row in rows]